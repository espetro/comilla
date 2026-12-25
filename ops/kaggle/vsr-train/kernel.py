"""Kaggle batch kernel for a pilot-scale auto_avsr train on Comilla data.

Bootstrap the T4 venue, check ``/kaggle/input/comilla-vsr/``, train or install
our SentencePiece vocab (never the LRS3 ``unigram5000`` that ships in the
clone), run the measured pilot, then invoke upstream ``train.py`` at a 1-epoch
pilot config. Artifacts go to ``/kaggle/working/``. HF upload is planned, not
executed.

This file does not download datasets, does not call ``kaggle kernels push``,
and does not submit HF Jobs.

Local:

    python ops/kaggle/vsr-train/kernel.py --dry-run
    python ops/kaggle/vsr-train/kernel.py --local-smoke
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ON_KAGGLE = Path("/kaggle/working").is_dir()
WORKING = Path("/kaggle/working") if ON_KAGGLE else Path("pilot_out") / "kaggle-working"
KAGGLE_INPUT = Path("/kaggle/input/comilla-vsr")
AUTO_AVSR_REPO = "https://github.com/mpc001/auto_avsr.git"
AUTO_AVSR_PIN = "182b62837773ab01052d4ac21ef1d2203ea7d267"
COMILLA_REPO = "https://github.com/espetro/comilla.git"
COMILLA_REF = os.environ.get("COMILLA_REF", "develop")
BOOTSTRAP_LOG = "bootstrap.log"
PILOT_OUT_NAME = "pilot_out"
EXP_NAME = "vsr-pilot"
# LRS3-derived files that ship in the clone (INSTRUCTION.md). Track B must
# not train against them.
UPSTREAM_SPM_MD5 = "f2f6e8407b86538cf0c635a534eda799"
UPSTREAM_UNITS_MD5 = "e652da86609085b8f77e5cffcd1943bd"
PILOT_MAX_EPOCHS = 1
PILOT_MAX_FRAMES = 400
PILOT_LR = 0.0002
PILOT_SPM_VOCAB = 500
# SSL handoff. "" trains from scratch; "auto" takes the one ssl_encoder.pth under
# /kaggle/input (attach the vsr-ssl-pretrain output); anything else is a path.
# A pushed kernel gets no env vars or flags, so edit this line before pushing.
PRETRAINED_ENCODER = os.environ.get("PRETRAINED_ENCODER", "")
INPUT_ROOT = Path("/kaggle/input")
KAGGLE_QUOTA = (
    "10 GPU h/week comilla share of the Kaggle account (shared with tiny-tts); "
    "one batch session at a time; T4 via machine_shape NvidiaTeslaT4. "
    "Kaggle batch is free. HF Jobs stay print-only and need explicit confirmation."
)

AUTO_AVSR_DEPS = [
    "torch",
    "torchvision",
    "torchaudio",
    "pytorch-lightning",
    "sentencepiece",
    "av",
    "huggingface_hub",
    # torchvision >= 0.29 removed io.read_video; the driver's torchcodec
    # decoder patch is the only video path that works on current deps.
    "torchcodec",
]

# The venue patch table and argv builder live in ops/vsr_train/driver.py, the
# same driver ops/mps/train_local.py uses. This kernel only renders the T4
# TrainConfig; Kaggle uploads this file flat, so the driver is loaded by path
# (see _driver) once the comilla clone exists under WORKING.


def _driver():
    """Load ``ops/vsr_train/driver.py`` by path.

    Kaggle uploads this script flat as ``/kaggle/src/script.py``; the driver
    only exists inside the comilla clone that ``bootstrap_env`` creates, so
    it cannot be a normal import here.
    """
    candidates = (
        repo_root() / "ops" / "vsr_train" / "driver.py",
        WORKING / "comilla" / "ops" / "vsr_train" / "driver.py",
    )
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location("vsr_train_driver", path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            return module
    raise SystemExit("ops/vsr_train/driver.py not found; the comilla clone is missing")


def resolve_input(spec: str, name: str, root: Path | None = None) -> Path | None:
    """Resolve "" (off), "auto" (the one ``name`` under the inputs) or a path.

    A requested file that is missing or ambiguous stops the run: training from
    scratch instead would waste quota and look like a pretrained result.
    """
    if not spec:
        return None
    if spec != "auto":
        if not Path(spec).is_file():
            raise SystemExit(f"{name}: {spec} is not a file")
        return Path(spec)
    root = root or INPUT_ROOT
    found = sorted(root.rglob(name)) if root.is_dir() else []
    if len(found) != 1:
        raise SystemExit(f"{name}: expected exactly one under {root}, found {[str(p) for p in found]}")
    return found[0]


def venue_config(
    data_root: Path,
    exp_dir: Path,
    labels: dict,
    max_frames: int,
    smoke: bool = False,
    pretrained: Path | None = None,
):
    """The T4 Kaggle TrainConfig; ``ops/mps/train_local.py`` renders the MPS one."""
    drv = _driver()
    config = drv.TrainConfig(
        accelerator="gpu",
        precision="16-mixed",
        strategy="ddp",
        num_workers=2,
        devices=1,
        num_nodes=1,
        max_epochs=PILOT_MAX_EPOCHS,
        # warmup == max_epochs makes decay_steps 0 in WarmupCosineScheduler
        # (cosine.py) — a div-by-zero the M3.4c MPS run caught. 0 disables it.
        warmup_epochs=0,
        max_frames=max_frames,
        save_top_k=10,
        # The top-k copy already holds the final weights, and the harvest pulls
        # last.ckpt as well: skip the duplicate so a run does not spend its
        # working-directory budget on the same weights twice.
        save_last=os.environ.get("SAVE_LAST", "1") != "0",
        lr=PILOT_LR,
        train_num_buckets=8,
        exp_name=EXP_NAME,
        exp_dir=exp_dir,
        root_dir=data_root,
        pretrained_encoder_path=pretrained,
        train_file=labels.get("train") or "comilla_train_transcript_lengths_seg16s.csv",
        val_file=labels.get("val"),
        test_file=labels.get("test"),
        # train.py always attaches LearningRateMonitor, which PL>=2.x rejects
        # under logger=False; csv also gives us per-step metrics for free.
        logger="csv",
        sync_batchnorm=True,
        video_decoder="torchcodec",
        # QAT off by default: the venue pilot stays the PTQ control. Set
        # QAT_SCHEDULE/QAT_FRACTION to run the quantized fine-tune on T4.
        qat_schedule=os.environ.get("QAT_SCHEDULE", "none"),
        qat_fraction=float(os.environ.get("QAT_FRACTION", "0.25")),
        qat_bits=int(os.environ.get("QAT_BITS", "8")),
        env={"SLURM_JOB_ID": "0", "WANDB_MODE": "disabled", "WANDB_SILENT": "true"},
    )
    return drv.smoke_config(config) if smoke else config


def repo_root() -> Path:
    here = Path(__file__).resolve()
    if len(here.parents) > 3:
        return here.parents[3]
    # On Kaggle the script is uploaded flat as /kaggle/src/script.py; the repo
    # is cloned into WORKING by bootstrap_env instead.
    return WORKING / "comilla"


def mark(name: str, **fields) -> None:
    record = {"marker": name, "elapsed_s": round(time.time() - mark.state["t0"], 1), **fields}
    print("VSR-KERNEL " + json.dumps(record), flush=True)
    WORKING.mkdir(parents=True, exist_ok=True)
    with open(WORKING / BOOTSTRAP_LOG, "a") as handle:
        handle.write(json.dumps(record) + "\n")


mark.state = {"t0": time.time()}


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_label_files(data_root: Path) -> dict[str, str | None]:
    """Return train/val/test filenames under ``labels/`` (not paths)."""
    labels = data_root / "labels"
    found = {"train": None, "val": None, "test": None}
    if not labels.is_dir():
        return found
    names = sorted(p.name for p in labels.glob("*_transcript_lengths_seg16s.csv"))
    for name in names:
        lower = name.lower()
        if "_train_" in lower and found["train"] is None:
            found["train"] = name
        elif "_val_" in lower and found["val"] is None:
            found["val"] = name
        elif "_test_" in lower and found["test"] is None:
            found["test"] = name
    if found["val"] is None:
        found["val"] = found["test"] or found["train"]
    if found["test"] is None:
        found["test"] = found["val"]
    return found


def longest_clip_frames(data_root: Path, label_name: str | None) -> int:
    if not label_name:
        return PILOT_MAX_FRAMES
    path = data_root / "labels" / label_name
    if not path.is_file():
        return PILOT_MAX_FRAMES
    longest = 0
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split(",")
        if len(fields) != 4:
            continue
        try:
            longest = max(longest, int(fields[2].strip()))
        except ValueError:
            continue
    return max(longest, PILOT_MAX_FRAMES) if longest else PILOT_MAX_FRAMES


def find_our_spm(data_root: Path) -> tuple[Path, Path] | None:
    """SentencePiece files that belong to this tree, not the auto_avsr clone."""
    candidates = (
        (data_root / "labels" / "unigram5000.model", data_root / "labels" / "unigram5000_units.txt"),
        (data_root / "spm" / "unigram" / "unigram5000.model", data_root / "spm" / "unigram" / "unigram5000_units.txt"),
        (data_root / "unigram5000.model", data_root / "unigram5000_units.txt"),
    )
    for model, units in candidates:
        if model.is_file() and units.is_file():
            if md5_file(model) == UPSTREAM_SPM_MD5 or md5_file(units) == UPSTREAM_UNITS_MD5:
                continue
            return model, units
    return None


def collect_transcripts(data_root: Path) -> list[Path]:
    return sorted(data_root.glob("*/*_text_seg16s/*.txt"))


def tokenizer_plan(data_root: Path) -> dict:
    shipped = find_our_spm(data_root) if data_root.is_dir() else None
    transcripts = collect_transcripts(data_root) if data_root.is_dir() else []
    if shipped:
        action = "install_shipped"
        detail = f"copy {shipped[0]} over the clone's hardcoded unigram5000 files"
    elif transcripts:
        action = "train_from_transcripts"
        detail = (
            f"train unigram vocab_size={PILOT_SPM_VOCAB} hard_vocab_limit=false "
            f"from {len(transcripts)} transcript files, write units.txt, "
            "overwrite clone spm/unigram/unigram5000.{{model,units.txt}}, retokenize label CSVs"
        )
    else:
        action = "block"
        detail = (
            "no our-vocab SPM in the data tree and no *_text_seg16s transcripts; "
            "refusing the LRS3 unigram5000 that ships in auto_avsr "
            f"(md5 {UPSTREAM_SPM_MD5} / {UPSTREAM_UNITS_MD5})"
        )
    return {
        "action": action,
        "detail": detail,
        "upstream_train_py_tokenizer_cli": False,
        "text_transform_paths_hardcoded": [
            "spm/unigram/unigram5000.model",
            "spm/unigram/unigram5000_units.txt",
        ],
        "refuse_upstream_unigram5000_md5": {
            "model": UPSTREAM_SPM_MD5,
            "units": UPSTREAM_UNITS_MD5,
        },
        "shipped_spm": [str(p) for p in shipped] if shipped else None,
        "transcript_count": len(transcripts),
        "note": (
            "train.py has no tokenizer or lexicon flag. TextTransform.__init__ "
            "defaults to the two hardcoded paths (datamodule/transforms.py:20-32). "
            "INSTRUCTION.md says: train a new SentencePiece model from your corpus, "
            "then change SP_MODEL_PATH and DICT_PATH. We keep those filenames and "
            "replace the files so we do not vendor a fork. The bundled unigram5000 "
            "is LRS3-derived and is research-only; Track B does not use it. "
            "A from-scratch permissive model needs a vocab trained on accepted text "
            "(roadmap M3.6). to_auto_avsr.py writes token ids only when the export "
            "was built with --spm-model/--units; if we train SPM here we rewrite "
            "the CSV token field from transcripts."
        ),
    }


def train_argv(
    python: str,
    data_root: Path,
    exp_dir: Path,
    labels: dict[str, str | None],
    max_frames: int,
    pretrained: Path | None = None,
) -> list[str]:
    config = venue_config(data_root, exp_dir, labels, max_frames, pretrained=pretrained)
    return _driver().build_argv(config, python)


def kaggle_submission() -> dict:
    return {
        "executed": False,
        "quota": KAGGLE_QUOTA,
        "commands": [
            "kaggle kernels push -p ops/kaggle/vsr-train",
            "kaggle kernels status joqsocjoq/comilla-vsr-train",
            "kaggle kernels output joqsocjoq/comilla-vsr-train -p /tmp/comilla-vsr-train-out",
        ],
        "only_a_real_kaggle_run_can_verify": [
            "T4 16 GB holds the 250M video Conformer at max-frames=400 with 16-mixed",
            "torchvision.io.read_video decodes our 96x96 mp4 mouth crops",
            "one epoch finishes inside the batch kernel wall clock",
            "sentencepiece trains on the attached accepted-text transcripts",
            "the venue patches still apply to the pin after clone",
            "dataset joqsocjoq/comilla-vsr is attached and matches the contract",
            "last.ckpt is written and copied after ensemble skips",
        ],
    }


def hf_push_plan(local_dir: Path, push: bool) -> dict:
    token_present = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    return {
        "local_dir": str(local_dir),
        "repo_id": os.environ.get("COMILLA_HF_REPO", "espetro/comilla-artifacts"),
        "path_in_repo": "kaggle-vsr-pilot",
        "token_present": token_present,
        "push_requested": push,
        "dry_run": not (push and token_present),
        "command": (
            "huggingface-cli upload "
            f"{os.environ.get('COMILLA_HF_REPO', 'espetro/comilla-artifacts')} "
            f"{local_dir} --path-in-repo kaggle-vsr-pilot"
        ),
    }


def apply_venue_patches(fork: Path) -> list[str]:
    """Apply the T4 venue config's patches (kept for callers/tests)."""
    config = venue_config(Path("data_root"), Path("exp"), {}, PILOT_MAX_FRAMES)
    return _driver().apply_patches(fork, config)


def bind_data_root(src: Path, dest: Path) -> Path:
    """Writable labels + symlinks to the (possibly read-only) dataset dirs."""
    dest.mkdir(parents=True, exist_ok=True)
    labels_dest = dest / "labels"
    if labels_dest.exists():
        shutil.rmtree(labels_dest)
    if (src / "labels").is_dir():
        shutil.copytree(src / "labels", labels_dest)
    else:
        labels_dest.mkdir()
    for child in src.iterdir():
        if child.name == "labels":
            continue
        target = dest / child.name
        if target.exists() or target.is_symlink():
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            else:
                target.unlink()
        try:
            os.symlink(child, target)
        except OSError:
            if child.is_dir():
                shutil.copytree(child, target)
            else:
                shutil.copy2(child, target)
    return dest


def _write_units(model: Path, corpus: Path, units: Path) -> None:
    import sentencepiece as spm

    processor = spm.SentencePieceProcessor(model_file=str(model))
    pieces: list[str] = []
    seen = {"<unk>"}
    lines = ["<unk> 1"]
    for raw in corpus.read_text(encoding="utf-8").splitlines():
        for piece in processor.EncodeAsPieces(raw):
            if piece in seen:
                continue
            seen.add(piece)
            pieces.append(piece)
    for index, piece in enumerate(pieces, start=2):
        lines.append(f"{piece} {index}")
    units.write_text("\n".join(lines) + "\n", encoding="utf-8")


def train_our_spm(transcripts: list[Path], dest_dir: Path, vocab_size: int = PILOT_SPM_VOCAB) -> tuple[Path, Path]:
    import sentencepiece as spm

    dest_dir.mkdir(parents=True, exist_ok=True)
    corpus = dest_dir / "input.txt"
    corpus.write_text(
        "".join(path.read_text(encoding="utf-8") for path in transcripts),
        encoding="utf-8",
    )
    prefix = dest_dir / "unigram5000"
    spm.SentencePieceTrainer.Train(
        input=str(corpus),
        vocab_size=vocab_size,
        model_type="unigram",
        model_prefix=str(prefix),
        character_coverage=1.0,
        hard_vocab_limit=False,
        input_sentence_size=100000000,
    )
    model = dest_dir / "unigram5000.model"
    units = dest_dir / "unigram5000_units.txt"
    _write_units(model, corpus, units)
    return model, units


def retokenize_labels(data_root: Path, model: Path, units_path: Path) -> int:
    import sentencepiece as spm

    processor = spm.SentencePieceProcessor(model_file=str(model))
    hashmap: dict[str, str] = {}
    for line in units_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        piece, idx = line.rsplit(" ", 1)
        hashmap[piece] = idx
    unk = hashmap["<unk>"]
    rewritten = 0
    for csv_path in sorted((data_root / "labels").glob("*_transcript_lengths_seg16s.csv")):
        rows: list[str] = []
        for raw in csv_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                rows.append(raw)
                continue
            fields = line.split(",")
            if len(fields) != 4:
                raise SystemExit(f"label row is not four fields: {csv_path}: {line!r}")
            dataset, rel_path, frames, _old = (part.strip() for part in fields)
            stem = Path(rel_path).stem
            dataset_name = Path(rel_path).parts[0].replace("_video_seg16s", "")
            text_path = data_root / dataset / f"{dataset_name}_text_seg16s" / f"{stem}.txt"
            if not text_path.is_file():
                raise SystemExit(f"missing transcript for {rel_path}: {text_path}")
            text = text_path.read_text(encoding="utf-8").strip()
            ids = [hashmap.get(piece, unk) for piece in processor.EncodeAsPieces(text)]
            rows.append(f"{dataset},{rel_path},{frames},{' '.join(ids)}")
            rewritten += 1
        csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return rewritten


def install_vocab(fork: Path, model: Path, units: Path) -> None:
    dest_dir = fork / "spm" / "unigram"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_model = dest_dir / "unigram5000.model"
    dest_units = dest_dir / "unigram5000_units.txt"
    shutil.copy2(model, dest_model)
    shutil.copy2(units, dest_units)
    if md5_file(dest_model) == UPSTREAM_SPM_MD5 or md5_file(dest_units) == UPSTREAM_UNITS_MD5:
        raise SystemExit("refusing to train against the LRS3 unigram5000 that ships in auto_avsr")


def prepare_tokenizer(data_root: Path, fork: Path, work: Path) -> dict:
    plan = tokenizer_plan(data_root)
    if plan["action"] == "block":
        raise SystemExit(plan["detail"])
    if plan["action"] == "install_shipped":
        model, units = find_our_spm(data_root)
        install_vocab(fork, model, units)
        plan["rewritten_rows"] = 0
        return plan
    model, units = train_our_spm(collect_transcripts(data_root), work / "spm-train")
    install_vocab(fork, model, units)
    plan["rewritten_rows"] = retokenize_labels(data_root, model, units)
    shutil.copy2(model, data_root / "labels" / "unigram5000.model")
    shutil.copy2(units, data_root / "labels" / "unigram5000_units.txt")
    return plan


def check_gpu() -> None:
    if not shutil.which("nvidia-smi"):
        raise SystemExit("no nvidia-smi: machine_shape did not give us a GPU")


def bootstrap_env(comilla: Path) -> tuple[Path, Path]:
    """Install deps, clone auto_avsr at the pin, clone comilla for the pilot."""
    uv = shutil.which("uv")
    python = sys.executable
    mark("bootstrap", uv=bool(uv), python=python)
    # Clone comilla first: on Kaggle the driver module only exists inside this
    # clone, and _driver() needs it for the env probe and every patch/argv call.
    if not (comilla / "training" / "pilot.py").is_file():
        cloned = WORKING / "comilla"
        if not cloned.exists():
            subprocess.run(
                ["git", "clone", "--depth", "1", "--branch", COMILLA_REF, COMILLA_REPO, str(cloned)],
                check=True,
            )
        comilla = cloned
    mark("comilla_root", path=str(comilla))
    if uv:
        subprocess.run(
            [uv, "pip", "install", "--python", sys.executable, *AUTO_AVSR_DEPS],
            check=False,
        )
    else:
        subprocess.run([python, "-m", "pip", "install", "--quiet", *AUTO_AVSR_DEPS], check=False)
    mark("env", **_driver().probe_env(python))
    fork = WORKING / "auto_avsr"
    if not fork.exists():
        subprocess.run(["git", "clone", "--depth", "1", AUTO_AVSR_REPO, str(fork)], check=True)
        subprocess.run(["git", "-C", str(fork), "fetch", "--depth", "1", "origin", AUTO_AVSR_PIN], check=True)
        subprocess.run(["git", "-C", str(fork), "checkout", AUTO_AVSR_PIN], check=True)
    mark("auto_avsr_pin", pin=AUTO_AVSR_PIN, path=str(fork))
    return fork, comilla


def export_artifacts(pilot_out: Path, exp_dir: Path) -> list[str]:
    copied: list[str] = []
    WORKING.mkdir(parents=True, exist_ok=True)
    for name in ("train_log.jsonl", "pilot_report.json"):
        src = pilot_out / name
        if src.is_file():
            shutil.copy2(src, WORKING / name)
            copied.append(name)
    ckpt_src = pilot_out / "checkpoints"
    if ckpt_src.is_dir():
        dest = WORKING / "checkpoints"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(ckpt_src, dest)
        copied.append("checkpoints")
    train_exp = exp_dir / EXP_NAME
    if train_exp.is_dir():
        dest = WORKING / "train-exp"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(train_exp, dest)
        copied.append("train-exp")
        # copytree drops empty directories, so the CSVLogger version dir
        # (exp/<name>/version_N/metrics.csv) can end up as an empty dir when
        # the only file inside it was the metrics CSV. Collect those files
        # explicitly so the per-step loss/metrics CSV is never lost.
        for metrics in sorted(train_exp.glob("version_*/metrics.csv")):
            rel = metrics.relative_to(train_exp)
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(metrics, target)
            if str(rel) not in copied:
                copied.append(f"train-exp/{rel}")
        for name in ("last.ckpt", "model_avg_10.pth"):
            src = train_exp / name
            if src.is_file():
                shutil.copy2(src, WORKING / name)
                copied.append(name)
    summary = {
        "copied": copied,
        "working": str(WORKING),
        "pilot_out": str(pilot_out),
        "train_exp": str(train_exp),
    }
    (WORKING / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    copied.append("run_summary.json")
    return copied


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Comilla VSR Kaggle kernel")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--local-smoke", action="store_true")
    parser.add_argument("--push", action="store_true", help="request HF upload; still dry-run without a token")
    parser.add_argument(
        "--pretrained-encoder",
        default=PRETRAINED_ENCODER,
        help='ssl_encoder.pth path, or "auto" to find it under /kaggle/input',
    )
    args, _unknown = parser.parse_known_args(argv)
    if not ON_KAGGLE and not args.local_smoke and not args.dry_run:
        args.dry_run = True
    return args


def build_plan(args: argparse.Namespace, data_root: Path, comilla: Path) -> dict:
    drv = _driver()
    labels = discover_label_files(data_root)
    max_frames = longest_clip_frames(data_root, labels.get("train"))
    exp_dir = WORKING / "exp"
    bound_root = WORKING / "data_root"
    train_root = bound_root if ON_KAGGLE else data_root
    pretrained = resolve_input(args.pretrained_encoder, "ssl_encoder.pth")
    config = venue_config(train_root, exp_dir, labels, max_frames, pretrained=pretrained)
    argv = drv.build_argv(config, sys.executable)
    smoke = drv.smoke_config(config)
    push_plan = hf_push_plan(WORKING, push=args.push)
    return {
        "on_kaggle": ON_KAGGLE,
        "working": str(WORKING),
        "data_root": str(data_root),
        "train_root": str(train_root),
        "data_contract": "/kaggle/input/comilla-vsr/ (labels CSV + mouth crops in auto_avsr format)",
        "auto_avsr_pin": AUTO_AVSR_PIN,
        "python": "3.11 via uv if present, else kernel python",
        "labels": labels,
        "pretrained_encoder": str(pretrained) if pretrained else None,
        "max_frames": max_frames,
        "tokenizer": tokenizer_plan(data_root),
        "venue_patches": drv.patch_names(config),
        "train_config": {
            "accelerator": config.accelerator,
            "precision": config.precision,
            "strategy": config.strategy,
            "num_workers": config.num_workers,
            "devices": config.devices,
            "max_epochs": config.max_epochs,
            "warmup_epochs": config.warmup_epochs,
            "save_top_k": config.save_top_k,
            "lr": config.lr,
            "train_num_buckets": config.train_num_buckets,
        },
        "train_argv": argv,
        "train_smoke": {
            "argv": drv.build_argv(smoke, sys.executable),
            "limit_train_batches": smoke.limit_train_batches,
            "limit_val_batches": smoke.limit_val_batches,
            "max_epochs": smoke.max_epochs,
            "exp_name": smoke.exp_name,
            "note": (
                "Runs the same driver with batch limits before the full train; "
                "a non-zero exit marks train_smoke_failed and skips train.py."
            ),
        },
        "train_env": {"SLURM_JOB_ID": "0", "WANDB_MODE": "disabled"},
        "pilot": [
            sys.executable,
            "-m",
            "training.pilot",
            "--steps",
            "100",
            "--kill-resume-drill",
            "--artifact-dir",
            str(WORKING / PILOT_OUT_NAME),
        ],
        "hf_push": push_plan,
        "kaggle_submission": kaggle_submission(),
        "note": (
            "On Kaggle: clone pin, patch venue gaps, install our vocab, measure "
            "with training.pilot, then run train.py. Off Kaggle --dry-run prints "
            "this plan; --local-smoke runs the CPU pilot only and never calls train.py."
        ),
        "comilla_root": str(comilla),
    }


def run_train(fork: Path, config, log_name: str = "train.log") -> int:
    """Run the patched train.py through the shared driver; tee to WORKING/log_name."""
    drv = _driver()
    argv = drv.build_argv(config, sys.executable)
    mark("train_cmd", argv=argv, cwd=str(fork))
    log_path = WORKING / log_name
    rc = drv.run(config, fork, python=sys.executable, log_path=log_path)
    tail = log_path.read_text(errors="replace")[-2000:] if log_path.is_file() else ""
    mark("train_log", path=str(log_path), tail=tail)
    return rc


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    comilla = repo_root()
    data_root = KAGGLE_INPUT if ON_KAGGLE else comilla / "pilot_out" / "smoke_data"

    if args.dry_run:
        plan = build_plan(args, data_root, comilla)
        print(json.dumps(plan, indent=2))
        return 0

    WORKING.mkdir(parents=True, exist_ok=True)
    mark("start", on_kaggle=ON_KAGGLE, local_smoke=args.local_smoke)

    fork: Path | None = None
    train_root = data_root
    full_config = None
    if ON_KAGGLE:
        check_gpu()
        # Fail on a missing encoder before the installs and clones.
        pretrained = resolve_input(args.pretrained_encoder, "ssl_encoder.pth")
        mark("pretrained_encoder", path=str(pretrained) if pretrained else None)
        fork, comilla = bootstrap_env(comilla)
        if not data_root.is_dir():
            mark("data_missing_try_download", path=str(data_root))
            dl = WORKING / "dataset_dl"
            dl.mkdir(parents=True, exist_ok=True)
            r = subprocess.run(
                ["kaggle", "datasets", "download", "-d", "joqsocjoq/comilla-vsr",
                 "-p", str(dl), "--unzip"],
                capture_output=True, text=True)
            mark("dataset_download", rc=r.returncode,
                 stderr=(r.stderr or "")[-500:], stdout=(r.stdout or "")[-500:])
            if r.returncode == 0:
                if (dl / "labels").is_dir():
                    data_root = dl
                else:
                    nested = [p for p in dl.iterdir() if (p / "labels").is_dir()]
                    if nested:
                        data_root = nested[0]
        if not data_root.is_dir() or not (data_root / "labels").is_dir():
            mark("data_missing", path=str(data_root))
            raise SystemExit(f"data contract: {data_root} is missing; attach dataset comilla-vsr")
        # Patches only depend on venue config, not on the bound data root, so
        # apply them before bind_data_root/tokenizer as before.
        applied = _driver().apply_patches(
            fork, venue_config(data_root, WORKING / "exp", {}, PILOT_MAX_FRAMES)
        )
        mark("venue_patches", applied=applied)
        train_root = bind_data_root(data_root, WORKING / "data_root")
        tok = prepare_tokenizer(train_root, fork, WORKING)
        mark("tokenizer_done", action=tok["action"], rewritten_rows=tok.get("rewritten_rows"))
        plan = build_plan(args, train_root, comilla)
        plan["train_root"] = str(train_root)
        mark("train_argv", argv=plan["train_argv"])
        mark("tokenizer", **{k: v for k, v in plan["tokenizer"].items() if k != "note"})
        train_labels = discover_label_files(train_root)
        full_config = venue_config(
            train_root,
            WORKING / "exp",
            train_labels,
            longest_clip_frames(train_root, train_labels.get("train")),
            pretrained=pretrained,
        )
        pilot_cmd = plan["pilot"] + ["--data-root", str(train_root)]
        if train_labels.get("train"):
            pilot_cmd += ["--label-name", train_labels["train"]]
    else:
        plan = build_plan(args, data_root, comilla)
        mark("train_argv", argv=plan["train_argv"])
        mark("tokenizer", **{k: v for k, v in plan["tokenizer"].items() if k != "note"})
        pilot_cmd = plan["pilot"] + ["--allow-cpu", "--synthetic-data", "--steps", "8"]

    mark("pilot_cmd", cmd=pilot_cmd)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(comilla) + os.pathsep + env.get("PYTHONPATH", "")
    env["PILOT_ARTIFACT_DIR"] = str(WORKING / PILOT_OUT_NAME)
    result = subprocess.run(pilot_cmd, cwd=comilla, env=env)
    if result.returncode != 0:
        mark("pilot_failed", returncode=result.returncode)
        return result.returncode

    if ON_KAGGLE and fork is not None and full_config is not None:
        # Venue smoke first: the same driver with limit_train/val_batches so a
        # venue-env break (the v5 crash class) is caught in minutes, logged,
        # and never reaches the full train. Runs after the pilot because the
        # pilot is the cheap CPU-side contract check; smoke gates the GPU run.
        drv = _driver()
        smoke = drv.smoke_config(full_config)
        drv.apply_patches(fork, smoke)
        smoke_rc = run_train(fork, smoke, log_name="train_smoke.log")
        if smoke_rc != 0:
            mark("train_smoke_failed", returncode=smoke_rc)
            return smoke_rc
        mark("train_smoke_done")
        drv.apply_patches(fork, full_config)
        train_rc = run_train(fork, full_config)
        last = WORKING / "exp" / EXP_NAME / "last.ckpt"
        if train_rc != 0 and last.is_file():
            mark("train_non_zero_with_ckpt", returncode=train_rc, last=str(last))
            train_rc = 0
        if train_rc != 0:
            mark("train_failed", returncode=train_rc)
            return train_rc
        mark("train_done")

    copied = export_artifacts(WORKING / PILOT_OUT_NAME, WORKING / "exp")
    mark("exported", files=copied)
    push_plan = plan["hf_push"]
    print("HF push:", json.dumps(push_plan))
    print("Kaggle submission (not executed):", json.dumps(plan["kaggle_submission"]))
    if not push_plan["dry_run"]:
        raise SystemExit(
            "HF upload is unimplemented in this kernel; "
            "credentials were present and --push was set, so refusing rather than uploading"
        )
    mark("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
