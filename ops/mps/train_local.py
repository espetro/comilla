"""Local Apple-Silicon (MPS) training path for the pinned auto_avsr recipe.

Mirrors ``ops/kaggle/vsr-train/kernel.py``: same clone pin, same data contract,
same SPM ``install_shipped`` tokenizer path, but patches ``train.py`` for a
single MPS device instead of a T4 + DDP. Proof-scale only: the Kaggle kernel
remains the venue path for real runs.

Usage:

    uv venv /Volumes/Sandisk/agents/tmp/comilla-mps/.venv --python 3.13
    uv pip install --python /Volumes/Sandisk/agents/tmp/comilla-mps/.venv/bin/python \
        torch torchvision torchaudio pytorch-lightning sentencepiece av huggingface_hub
    python ops/mps/train_local.py --dry-run
    python ops/mps/train_local.py --max-epochs 1 --max-frames 400 --train-num-buckets 8 --lr 0.0002

``PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0`` is set for the child process: the
default MPS allocator cap misreads unified memory on Apple Silicon.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KERNEL_PATH = REPO / "ops" / "kaggle" / "vsr-train" / "kernel.py"
_spec = importlib.util.spec_from_file_location("vsr_kaggle_kernel", KERNEL_PATH)
kernel = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kernel)

AUTO_AVSR_PIN = kernel.AUTO_AVSR_PIN
DEFAULT_AUTO_AVSR = Path("/Volumes/Sandisk/agents/tmp/comilla-onnx/auto_avsr")
DEFAULT_DATA_ROOT = Path("/Volumes/Sandisk/agents/tmp/comilla-vsr-autoavsr")
DEFAULT_EXP_DIR = Path("/Volumes/Sandisk/agents/tmp/comilla-mps/exp")
DEFAULT_WORK = Path("/Volumes/Sandisk/agents/tmp/comilla-mps/work")

# Applied to the writable clone after checkout, same contract as VENUE_PATCHES
# in ops/kaggle/vsr-train/kernel.py but for one Apple-Silicon GPU: no DDP, no
# sync_batchnorm, no Wandb (CSVLogger instead so metrics land on disk), bf16
# autocast (opt-in via --precision; fp32 fallback drops the precision line),
# per-step MPS memory metrics for the measurement deliverable.
MPS_PATCHES = (
    (
        "train.py",
        "from pytorch_lightning.loggers import WandbLogger\n",
        "from pytorch_lightning.loggers import CSVLogger\n",
        "WandbLogger -> CSVLogger import",
    ),
    (
        "train.py",
        "        num_nodes=args.num_nodes,\n",
        "        num_nodes=1,\n",
        "single node",
    ),
    (
        "train.py",
        '        devices=args.gpus,\n        accelerator="gpu",\n        strategy=DDPStrategy(find_unused_parameters=False),\n',
        '        devices=1,\n        accelerator="mps",\n        strategy="auto",\n        log_every_n_steps=1,\n',
        "single MPS device, no DDP, per-step metrics for measurement runs",
    ),
    (
        "train.py",
        "        sync_batchnorm=True,\n",
        "        sync_batchnorm=False,\n",
        "no sync_batchnorm outside DDP",
    ),
    (
        "train.py",
        '        logger=WandbLogger(name=args.exp_name, project="auto_avsr_lipreader", group=args.group_name),\n',
        '        logger=CSVLogger(save_dir=args.exp_dir, name=args.exp_name),\n{precision_line}',
        "CSV logger on disk; precision line filled by --precision",
    ),
    (
        "train.py",
        '    args.slurm_job_id = os.environ["SLURM_JOB_ID"]\n',
        '    args.slurm_job_id = os.environ.get("SLURM_JOB_ID", "0")\n',
        "SLURM_JOB_ID optional",
    ),
    (
        "train.py",
        "    trainer.fit(model=modelmodule, datamodule=datamodule, ckpt_path=args.ckpt_path)\n    ensemble(args)\n",
        "    trainer.fit(model=modelmodule, datamodule=datamodule, ckpt_path=args.ckpt_path)\n"
        "    try:\n"
        "        ensemble(args)\n"
        "    except Exception as exc:\n"
        '        print("ensemble skipped:", exc)\n',
        "ensemble optional under 10 epochs",
    ),
    (
        "lightning.py",
        "    def on_test_epoch_start(self):\n",
        "    def on_train_batch_end(self, outputs, batch, batch_idx):\n"
        "        if torch.backends.mps.is_available():\n"
        "            self.log(\n"
        '                "mps_allocated_gb",\n'
        "                torch.mps.current_allocated_memory() / 2**30,\n"
        "                on_step=True,\n"
        "                on_epoch=False,\n"
        "                prog_bar=False,\n"
        "            )\n"
        "            self.log(\n"
        '                "mps_driver_gb",\n'
        "                torch.mps.driver_allocated_memory() / 2**30,\n"
        "                on_step=True,\n"
        "                on_epoch=False,\n"
        "                prog_bar=False,\n"
        "            )\n\n"
        "    def on_test_epoch_start(self):\n",
        "per-step MPS memory metrics",
    ),
    (
        "cosine.py",
        "        super().__init__(optimizer, last_epoch=last_epoch, verbose=verbose)\n",
        "        super().__init__(optimizer, last_epoch=last_epoch)\n",
        "verbose kwarg removed in modern torch",
    ),
    (
        "lightning.py",
        "        batch_sizes = self.all_gather(batch_size)\n        loss *= batch_sizes.size(0) / batch_sizes.sum()  # world size / batch size\n",
        "        batch_sizes = self.all_gather(batch_size)\n"
        "        loss *= (batch_sizes.size(0) / batch_sizes.sum()) if batch_sizes.dim() > 0 else 1.0  # world size / batch size\n",
        "all_gather is 0-dim on a single device",
    ),
    (
        "datamodule/av_dataset.py",
        '    vid = torchvision.io.read_video(path, pts_unit="sec", output_format="THWC")[0]\n    vid = vid.permute((0, 3, 1, 2))\n    return vid\n',
        "    from torchcodec.decoders import VideoDecoder\n\n"
        "    # torchvision >= 0.29 removed io.read_video; torchcodec returns T x C x H x W uint8.\n"
        "    return VideoDecoder(path)[:]\n",
        "torchvision read_video removed; decode via torchcodec",
    ),
    (
        "datamodule/data_module.py",
        "        num_workers=10,\n",
        "        num_workers={workers},\n",
        "dataloader workers for local decode",
    ),
    (
        "train.py",
        "        save_top_k=10,\n",
        "        save_top_k={top_k},\n",
        "checkpoint top-k for local disk budget",
    ),
)


def verify_pin(fork: Path) -> str:
    head = subprocess.run(
        ["git", "-C", str(fork), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != AUTO_AVSR_PIN:
        raise SystemExit(f"auto_avsr pin mismatch: {head} != {AUTO_AVSR_PIN}")
    return head


def apply_mps_patches(fork: Path, precision: str, workers: int, top_k: int) -> list[str]:
    precision_line = '        precision="bf16-mixed",\n' if precision == "bf16-mixed" else ""
    applied: list[str] = []
    for rel, old, new, name in MPS_PATCHES:
        path = fork / rel
        text = path.read_text(encoding="utf-8")
        if name == "dataloader workers for local decode":
            # num_workers is a literal default; re-running with a different
            # --workers must rewrite it rather than fail the exact-match check.
            import re

            pattern = re.compile(r"num_workers=\d+,")
            rendered = f"num_workers={workers},"
            if pattern.search(text):
                text = pattern.sub(rendered, text, count=1)
                path.write_text(text, encoding="utf-8")
                applied.append(name)
            continue
        if name == "checkpoint top-k for local disk budget":
            # save_top_k is a literal default; rewrite it like num_workers so
            # repeated runs with different --save-top-k stay idempotent.
            import re

            pattern = re.compile(r"save_top_k=\d+,")
            rendered = f"save_top_k={top_k},"
            if pattern.search(text):
                text = pattern.sub(rendered, text, count=1)
                path.write_text(text, encoding="utf-8")
                applied.append(name)
            continue
        rendered_new = new.replace("{precision_line}", precision_line).replace("{workers}", str(workers))
        if rendered_new in text:
            continue  # already applied (idempotent re-runs)
        if old not in text:
            raise SystemExit(f"mps patch {name!r} did not match {rel} at pin {AUTO_AVSR_PIN}")
        path.write_text(text.replace(old, rendered_new, 1), encoding="utf-8")
        applied.append(name)
    return applied


def train_argv(
    python: str,
    data_root: Path,
    exp_dir: Path,
    labels: dict[str, str | None],
    max_frames: int,
    args: argparse.Namespace,
) -> list[str]:
    train_file = labels.get("train") or "youtube-commons_train_transcript_lengths_seg16s.csv"
    val_file = labels.get("val") or train_file
    test_file = labels.get("test") or val_file
    return [
        python,
        "train.py",
        "--exp-dir",
        str(exp_dir),
        "--exp-name",
        args.exp_name,
        "--modality",
        "video",
        "--root-dir",
        str(data_root),
        "--train-file",
        train_file,
        "--val-file",
        val_file,
        "--test-file",
        test_file,
        "--num-nodes",
        "1",
        "--gpus",
        "1",
        "--max-epochs",
        str(args.max_epochs),
        "--warmup-epochs",
        str(args.warmup_epochs),
        "--max-frames",
        str(max_frames),
        "--train-num-buckets",
        str(args.train_num_buckets),
        "--lr",
        str(args.lr),
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Comilla auto_avsr local MPS training")
    parser.add_argument("--auto-avsr", type=Path, default=DEFAULT_AUTO_AVSR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--exp-dir", type=Path, default=DEFAULT_EXP_DIR)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--exp-name", default="vsr-mps-pilot")
    parser.add_argument("--max-epochs", type=int, default=1)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=400)
    parser.add_argument("--train-num-buckets", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument(
        "--precision",
        choices=["bf16-mixed", "fp32"],
        default="bf16-mixed",
        help="bf16-mixed maps to Lightning bf16 autocast on MPS; fp32 omits the precision line",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="dataloader workers; 0 required on macOS (spawn cannot pickle the lambda transforms)",
    )
    parser.add_argument(
        "--save-top-k",
        type=int,
        default=10,
        help="ModelCheckpoint save_top_k; lower it on small external volumes (~2.9 GB per .ckpt)",
    )
    parser.add_argument("--python", default=None, help="interpreter with the deps installed")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def summarize(exp_dir: Path, exp_name: str, wall_s: float) -> dict:
    summary: dict = {"wall_s": round(wall_s, 1), "exp_dir": str(exp_dir)}
    metrics_files = sorted((exp_dir / exp_name).glob("version_*/metrics.csv"))
    if metrics_files:
        import csv

        rows = list(csv.DictReader(metrics_files[-1].open()))

        # prefer a per-step column (loss_step or train/loss); fall back to loss_epoch
        step_loss = next((n for n in (rows[0].keys() if rows else []) if n in ("train/loss", "loss_step")), None)
        epoch_loss = next((n for n in (rows[0].keys() if rows else []) if n == "loss_epoch"), None)
        loss_col = step_loss or epoch_loss
        driver_col = next((n for n in (rows[0].keys() if rows else []) if "mps_driver" in n), None)
        alloc_col = next((n for n in (rows[0].keys() if rows else []) if "mps_allocated" in n), None)

        def vals(name):
            return [float(r[name]) for r in rows if r.get(name) not in (None, "")] if name else []

        losses = vals(loss_col)
        alloc = vals(driver_col)
        alloc_step = vals(alloc_col)
        summary["metrics_csv"] = str(metrics_files[-1])
        summary["steps_logged"] = len(rows)
        summary["loss_col"] = loss_col
        summary["loss_first"] = losses[0] if losses else None
        summary["loss_last"] = losses[-1] if losses else None
        summary["mps_driver_gb_max"] = max(alloc) if alloc else None
        summary["mps_allocated_gb_max"] = max(alloc_step) if alloc_step else None
    ckpts = sorted((exp_dir / exp_name).glob("*.ckpt"))
    summary["checkpoints"] = [p.name for p in ckpts]
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    fork = args.auto_avsr
    data_root = args.data_root
    python = args.python or sys.executable

    plan = {
        "auto_avsr": str(fork),
        "auto_avsr_pin": AUTO_AVSR_PIN,
        "data_root": str(data_root),
        "exp_dir": str(args.exp_dir),
        "precision": args.precision,
        "workers": args.workers,
        "save_top_k": args.save_top_k,
        "max_epochs": args.max_epochs,
        "max_frames": args.max_frames,
        "train_num_buckets": args.train_num_buckets,
        "lr": args.lr,
        "env": {
            "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.0",
            "SLURM_JOB_ID": "0",
            "WANDB_MODE": "disabled",
        },
    }

    if args.dry_run:
        labels = kernel.discover_label_files(data_root) if data_root.is_dir() else {}
        plan["labels"] = labels
        plan["tokenizer"] = kernel.tokenizer_plan(data_root) if data_root.is_dir() else {"action": "missing_data_root"}
        plan["note"] = "dry run: patches, tokenizer install and argv are computed at run time"
        print(json.dumps(plan, indent=2))
        return 0

    pin = verify_pin(fork)
    plan["pin"] = pin

    applied = apply_mps_patches(fork, args.precision, args.workers, args.save_top_k)
    plan["mps_patches"] = applied
    print("MPS-PATCHES " + json.dumps(applied), flush=True)

    tok = kernel.prepare_tokenizer(data_root, fork, args.work_dir / "spm")
    plan["tokenizer"] = {k: v for k, v in tok.items() if k != "note"}
    print("TOKENIZER " + json.dumps(plan["tokenizer"]), flush=True)

    labels = kernel.discover_label_files(data_root)
    max_frames = kernel.longest_clip_frames(data_root, labels.get("train"))
    max_frames = max(max_frames, args.max_frames)
    argv_train = train_argv(python, data_root, args.exp_dir, labels, max_frames, args)
    plan["train_argv"] = argv_train
    print("TRAIN-ARGV " + json.dumps(argv_train), flush=True)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.work_dir / "train.log"
    env = os.environ.copy()
    env.update(
        {
            "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.0",
            "SLURM_JOB_ID": "0",
            "WANDB_MODE": "disabled",
            "WANDB_SILENT": "true",
        }
    )
    cmd = [argv_train[0], str(fork / "train.py"), *argv_train[2:]]
    print("TRAIN-CMD " + json.dumps(cmd), flush=True)
    t0 = time.time()
    with open(log_path, "w") as log:
        result = subprocess.run(cmd, cwd=fork, env=env, stdout=log, stderr=subprocess.STDOUT)
    wall_s = time.time() - t0
    summary = summarize(args.exp_dir, args.exp_name, wall_s)
    summary["returncode"] = result.returncode
    summary["log"] = str(log_path)
    # tqdm prints it/s (or s/it when slow); report the training-epoch rate.
    import re

    log_text = log_path.read_text(errors="replace") if log_path.is_file() else ""
    # The training-epoch tqdm line (first "Epoch N: 100%" bar) carries the true
    # step rate; the later fit-loop bar averages in val and checkpoint writes.
    epoch_rates = [float(m) for m in re.findall(r"Epoch \d+: 100%[^\n]*?([0-9.]+)it/s", log_text)]
    rates = epoch_rates or [float(m) for m in re.findall(r"([0-9.]+)it/s", log_text)]
    slow = [float(m) for m in re.findall(r"([0-9.]+)s/it", log_text)]
    if rates:
        summary["it_per_s_last"] = rates[0]
        summary["s_per_step_last"] = round(1.0 / rates[0], 3)
    if slow:
        summary["s_per_step_last"] = slow[-1]
    summary["plan"] = plan
    out = args.work_dir / "mps_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print("MPS-SUMMARY " + json.dumps({k: v for k, v in summary.items() if k != "plan"}), flush=True)
    print("summary written to", out)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
