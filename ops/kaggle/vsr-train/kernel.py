"""Kaggle batch kernel skeleton for Comilla VSR training.

Plumbing only. This kernel bootstraps the venue, checks the
``/kaggle/input/comilla-vsr/`` data-dir contract, prints the auto_avsr
``train.py`` invocation (stub: recipe lands after M3.1/M3.2), runs the
measured pilot, copies artifacts to ``/kaggle/working/``, and plans an
HF push (dry-run unless creds and ``--push``).

It does not download datasets, does not submit, and does not train a
real auto_avsr model.

Local:

    python ops/kaggle/vsr-train/kernel.py --dry-run
    python ops/kaggle/vsr-train/kernel.py --local-smoke
"""

from __future__ import annotations

import argparse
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
BOOTSTRAP_LOG = "bootstrap.log"
PILOT_OUT_NAME = "pilot_out"

# auto_avsr README setup: torch stack + lightning + sentencepiece + av.
# Installed at venue bootstrap, never vendored here.
AUTO_AVSR_DEPS = [
    "torch",
    "torchvision",
    "torchaudio",
    "pytorch-lightning",
    "sentencepiece",
    "av",
    "huggingface_hub",
]


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def mark(name: str, **fields) -> None:
    record = {"marker": name, "elapsed_s": round(time.time() - mark.state["t0"], 1), **fields}
    print("VSR-KERNEL " + json.dumps(record), flush=True)
    WORKING.mkdir(parents=True, exist_ok=True)
    with open(WORKING / BOOTSTRAP_LOG, "a") as handle:
        handle.write(json.dumps(record) + "\n")


mark.state = {"t0": time.time()}


def train_stub_argv(data_root: Path, exp_dir: Path) -> list[str]:
    """Printed, never executed. Real flags wait on accepted data."""
    return [
        sys.executable,
        "train.py",
        "--exp-dir",
        str(exp_dir),
        "--exp-name",
        "vsr-pilot",
        "--modality",
        "video",
        "--root-dir",
        str(data_root),
        "--train-file",
        "comilla_train_transcript_lengths_seg16s.csv",
        "--num-nodes",
        "1",
        "--gpus",
        "1",
    ]


def hf_push_plan(local_dir: Path, push: bool) -> dict:
    token_present = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    return {
        "local_dir": str(local_dir),
        "repo_id": os.environ.get("COMILLA_HF_REPO", "espetro/comilla-artifacts"),
        "path_in_repo": "kaggle-pilot",
        "token_present": token_present,
        "push_requested": push,
        "dry_run": not (push and token_present),
        "command": (
            "huggingface-cli upload "
            f"{os.environ.get('COMILLA_HF_REPO', 'espetro/comilla-artifacts')} "
            f"{local_dir} --path-in-repo kaggle-pilot"
        ),
    }


def check_gpu() -> None:
    if not shutil.which("nvidia-smi"):
        raise SystemExit("no nvidia-smi: machine_shape did not give us a GPU")


def bootstrap_env(comilla: Path) -> None:
    """Prefer uv + CPython 3.11; fall back to the kernel's pip."""
    uv = shutil.which("uv")
    python = sys.executable
    mark("bootstrap", uv=bool(uv), python=python)
    if uv:
        subprocess.run(
            [uv, "pip", "install", "--python", "3.11", *AUTO_AVSR_DEPS],
            check=False,
        )
    else:
        subprocess.run([python, "-m", "pip", "install", "--quiet", *AUTO_AVSR_DEPS], check=False)
    fork = WORKING / "auto_avsr"
    if not fork.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", AUTO_AVSR_REPO, str(fork)],
            check=False,
        )
        subprocess.run(["git", "-C", str(fork), "fetch", "--depth", "1", "origin", AUTO_AVSR_PIN], check=False)
        subprocess.run(["git", "-C", str(fork), "checkout", AUTO_AVSR_PIN], check=False)
    mark("auto_avsr_pin", pin=AUTO_AVSR_PIN, path=str(fork))
    mark("comilla_root", path=str(comilla))


def export_artifacts(pilot_out: Path) -> list[str]:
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
    summary = {
        "copied": copied,
        "working": str(WORKING),
        "pilot_out": str(pilot_out),
    }
    (WORKING / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    copied.append("run_summary.json")
    return copied


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Comilla VSR Kaggle kernel skeleton")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--local-smoke", action="store_true")
    parser.add_argument("--push", action="store_true", help="request HF upload; still dry-run without a token")
    args, _unknown = parser.parse_known_args(argv)
    if not ON_KAGGLE and not args.local_smoke and not args.dry_run:
        args.dry_run = True
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    comilla = repo_root()
    data_root = KAGGLE_INPUT if ON_KAGGLE else comilla / "pilot_out" / "smoke_data"
    pilot_out = WORKING / PILOT_OUT_NAME
    stub = train_stub_argv(data_root, WORKING / "exp")
    push_plan = hf_push_plan(WORKING, push=args.push)

    plan = {
        "on_kaggle": ON_KAGGLE,
        "working": str(WORKING),
        "data_root": str(data_root),
        "data_contract": "/kaggle/input/comilla-vsr/ (labels CSV + mouth crops in auto_avsr format)",
        "auto_avsr_pin": AUTO_AVSR_PIN,
        "python": "3.11 via uv if present, else kernel python",
        "train_stub": stub,
        "pilot": [
            sys.executable,
            "-m",
            "training.pilot",
            "--steps",
            "100",
            "--kill-resume-drill",
            "--artifact-dir",
            str(pilot_out),
        ],
        "hf_push": push_plan,
        "note": "train.py is printed, not executed. Pilot measures the venue.",
    }

    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    WORKING.mkdir(parents=True, exist_ok=True)
    mark("start", on_kaggle=ON_KAGGLE, local_smoke=args.local_smoke)
    mark("train_stub", argv=stub)

    if ON_KAGGLE:
        check_gpu()
        bootstrap_env(comilla)
        if not data_root.is_dir():
            mark("data_missing", path=str(data_root))
            raise SystemExit(f"data contract: {data_root} is missing; attach dataset comilla-vsr")
        pilot_cmd = plan["pilot"] + ["--data-root", str(data_root)]
    else:
        pilot_cmd = plan["pilot"] + ["--allow-cpu", "--synthetic-data", "--steps", "8"]

    mark("pilot_cmd", cmd=pilot_cmd)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(comilla) + os.pathsep + env.get("PYTHONPATH", "")
    env["PILOT_ARTIFACT_DIR"] = str(pilot_out)
    result = subprocess.run(pilot_cmd, cwd=comilla, env=env)
    if result.returncode != 0:
        mark("pilot_failed", returncode=result.returncode)
        return result.returncode

    copied = export_artifacts(pilot_out)
    mark("exported", files=copied)
    print("HF push:", json.dumps(push_plan))
    if not push_plan["dry_run"]:
        raise SystemExit(
            "HF upload is unimplemented in M3.4a plumbing; "
            "credentials were present and --push was set, so refusing rather than uploading"
        )
    mark("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
