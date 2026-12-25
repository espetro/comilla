"""Local Apple-Silicon (MPS) training path for the pinned auto_avsr recipe.

Thin wrapper over ``ops/vsr_train/driver.py``: same clone pin, same data
contract, same SPM ``install_shipped`` tokenizer path as the Kaggle kernel,
but renders an MPS ``TrainConfig`` (single device, ``strategy="auto"``,
bf16-mixed, 16-mixed or fp32, CSVLogger, torchcodec decode, per-step MPS
memory metrics) instead of the T4 one. Proof-scale only: the Kaggle kernel
remains the venue path for real runs.

Usage:

    uv venv /Volumes/Sandisk/agents/tmp/comilla-mps/.venv --python 3.13
    uv pip install --python /Volumes/Sandisk/agents/tmp/comilla-mps/.venv/bin/python \
        torch torchvision torchaudio pytorch-lightning sentencepiece av huggingface_hub torchcodec
    python ops/mps/train_local.py --dry-run
    python ops/mps/train_local.py --max-epochs 1 --max-frames 400 --train-num-buckets 8 --lr 0.0002

``PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0`` is set for the child process: the
default MPS allocator cap misreads unified memory on Apple Silicon.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KERNEL_PATH = REPO / "ops" / "kaggle" / "vsr-train" / "kernel.py"
_spec = importlib.util.spec_from_file_location("vsr_kaggle_kernel", KERNEL_PATH)
kernel = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kernel)

DRIVER_PATH = REPO / "ops" / "vsr_train" / "driver.py"
_dspec = importlib.util.spec_from_file_location("vsr_train_driver", DRIVER_PATH)
driver = importlib.util.module_from_spec(_dspec)
sys.modules[_dspec.name] = driver
_dspec.loader.exec_module(driver)

AUTO_AVSR_PIN = kernel.AUTO_AVSR_PIN
DEFAULT_AUTO_AVSR = Path("/Volumes/Sandisk/agents/tmp/comilla-onnx/auto_avsr")
DEFAULT_DATA_ROOT = Path("/Volumes/Sandisk/agents/tmp/comilla-vsr-autoavsr")
DEFAULT_EXP_DIR = Path("/Volumes/Sandisk/agents/tmp/comilla-mps/exp")
DEFAULT_WORK = Path("/Volumes/Sandisk/agents/tmp/comilla-mps/work")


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


def mps_config(args: argparse.Namespace, data_root: Path, labels: dict, max_frames: int) -> driver.TrainConfig:
    """The Apple-Silicon TrainConfig; the Kaggle kernel renders the T4 one."""
    return driver.TrainConfig(
        objective=args.objective,
        ssl_encoder_blocks=args.ssl_encoder_blocks,
        ssl_target_norm=args.ssl_target_norm,
        ssl_accumulate=args.ssl_accumulate,
        accelerator="mps",
        precision=None if args.precision == "fp32" else args.precision,
        strategy="auto",
        num_workers=args.workers,
        devices=1,
        num_nodes=1,
        max_epochs=args.max_epochs,
        warmup_epochs=args.warmup_epochs,
        max_frames=max_frames,
        save_top_k=args.save_top_k,
        save_last=args.save_last,
        lr=args.lr,
        train_num_buckets=args.train_num_buckets,
        limit_train_batches=args.limit_train_batches,
        limit_val_batches=args.limit_val_batches,
        max_time_minutes=args.max_time_minutes,
        # train.py runs with the clone as cwd, so the path must be absolute.
        pretrained_encoder_path=args.pretrained_encoder.resolve() if args.pretrained_encoder else None,
        exp_name=args.exp_name,
        exp_dir=args.exp_dir,
        root_dir=data_root,
        train_file=labels.get("train") or "youtube-commons_train_transcript_lengths_seg16s.csv",
        val_file=labels.get("val"),
        test_file=labels.get("test"),
        logger="csv",
        sync_batchnorm=False,
        log_every_n_steps=1,
        log_mps_memory=True,
        single_process=True,
        video_decoder="torchcodec",
        qat_schedule=args.qat_schedule,
        qat_fraction=args.qat_fraction,
        qat_bits=args.qat_bits,
        qat_include_decoder=args.qat_include_decoder,
        env={
            "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.0",
            "SLURM_JOB_ID": "0",
            "WANDB_MODE": "disabled",
            "WANDB_SILENT": "true",
        },
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Comilla auto_avsr local MPS training")
    parser.add_argument("--auto-avsr", type=Path, default=DEFAULT_AUTO_AVSR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--exp-dir", type=Path, default=DEFAULT_EXP_DIR)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--exp-name", default="vsr-mps-pilot")
    parser.add_argument(
        "--objective",
        choices=driver.OBJECTIVES,
        default="supervised",
        help="ssl-raven pretrains on ops/vsr_train/ssl_prepare.py output; no transcripts needed",
    )
    parser.add_argument("--ssl-encoder-blocks", type=int, default=12, help="fewer only for mechanics checks")
    parser.add_argument("--ssl-target-norm", choices=driver.SSL_TARGET_NORMS, default="instance")
    parser.add_argument("--ssl-accumulate", type=int, default=1, help="clips per optimizer step (ssl-raven)")
    parser.add_argument("--max-epochs", type=int, default=1)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=400)
    parser.add_argument("--train-num-buckets", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument(
        "--precision",
        choices=["bf16-mixed", "16-mixed", "fp32"],
        default="bf16-mixed",
        help="bf16-mixed maps to Lightning bf16 autocast on MPS; 16-mixed uses fp16 autocast plus GradScaler; fp32 omits the precision line",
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
        help="ModelCheckpoint save_top_k; 0 skips checkpoints, lower it on small external volumes (~2.9 GB per .ckpt)",
    )
    parser.add_argument(
        "--no-save-last",
        dest="save_last",
        action="store_false",
        default=True,
        help="skip the duplicate last.ckpt; the top-k copy already holds the final weights",
    )
    parser.add_argument(
        "--limit-train-batches",
        type=int,
        default=None,
        help="train on at most this many batches per epoch (bounded probes)",
    )
    parser.add_argument(
        "--limit-val-batches",
        type=int,
        default=None,
        help="validate on at most this many batches per epoch (bounded probes)",
    )
    parser.add_argument("--max-time-minutes", type=int, default=None, help="wall-clock cap on training")
    parser.add_argument(
        "--pretrained-encoder",
        type=Path,
        default=None,
        help="ssl_encoder.pth from an ssl-raven run; initialises the encoder before fine-tuning",
    )
    parser.add_argument(
        "--qat-schedule",
        choices=["none", "final-fraction"],
        default="none",
        help="weight-only fake quantization schedule; 'none' is plain training",
    )
    parser.add_argument(
        "--qat-fraction",
        type=float,
        default=0.25,
        help="fraction of the schedule that runs with fake quantization enabled",
    )
    parser.add_argument(
        "--qat-bits",
        type=int,
        choices=[4, 8],
        default=8,
        help="fake quantization bit width; 8 matches the shipping ORT dynamic int8 graph",
    )
    parser.add_argument(
        "--qat-include-decoder",
        action="store_true",
        help="also quantize the attention decoder, which ships in FP32 today",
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
        step_loss = next((n for n in (rows[0].keys() if rows else []) if n in ("train/loss", "loss_step", "loss")), None)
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

    ssl = args.objective != "supervised"
    labels = {"train": "ssl_train.csv"} if ssl else kernel.discover_label_files(data_root)
    max_frames = kernel.longest_clip_frames(data_root, labels.get("train"))
    max_frames = max(max_frames, args.max_frames)
    config = mps_config(args, data_root, labels, max_frames)

    plan = {
        "auto_avsr": str(fork),
        "auto_avsr_pin": AUTO_AVSR_PIN,
        "data_root": str(data_root),
        "exp_dir": str(args.exp_dir),
        "train_config": {
            "accelerator": config.accelerator,
            "precision": config.precision,
            "strategy": config.strategy,
            "num_workers": config.num_workers,
            "devices": config.devices,
            "max_epochs": config.max_epochs,
            "warmup_epochs": config.warmup_epochs,
            "max_frames": config.max_frames,
            "save_top_k": config.save_top_k,
            "save_last": config.save_last,
            "lr": config.lr,
            "train_num_buckets": config.train_num_buckets,
            "logger": config.logger,
            "video_decoder": config.video_decoder,
            "qat_schedule": config.qat_schedule,
            "qat_fraction": config.qat_fraction,
            "qat_bits": config.qat_bits,
            "qat_include_decoder": config.qat_include_decoder,
        },
        "labels": labels,
        "objective": config.objective,
        "tokenizer": {"action": "not_needed"} if ssl
        else kernel.tokenizer_plan(data_root) if data_root.is_dir() else {"action": "missing_data_root"},
        "train_argv": driver.build_argv(config, python),
        "env": config.env,
    }

    if args.dry_run:
        plan["note"] = "dry run: patches, tokenizer install and argv are computed at run time"
        print(json.dumps(plan, indent=2))
        return 0

    pin = verify_pin(fork)
    plan["pin"] = pin

    applied = driver.apply_patches(fork, config)
    plan["train_patches"] = applied
    print("MPS-PATCHES " + json.dumps(applied), flush=True)

    tok = {"action": "not_needed"} if ssl else kernel.prepare_tokenizer(data_root, fork, args.work_dir / "spm")
    plan["tokenizer"] = {k: v for k, v in tok.items() if k != "note"}
    print("TOKENIZER " + json.dumps(plan["tokenizer"]), flush=True)

    print("TRAIN-ARGV " + json.dumps(plan["train_argv"]), flush=True)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.work_dir / "train.log"
    t0 = time.time()
    rc = driver.run(config, fork, python=python, log_path=log_path)
    wall_s = time.time() - t0
    summary = summarize(args.exp_dir, args.exp_name, wall_s)
    summary["returncode"] = rc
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
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
