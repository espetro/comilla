"""Kaggle batch kernel for the ssl-raven pretraining pilot.

Clone comilla and the pinned auto_avsr, check the prepared (video, FLAC/wav) pairs
under ``/kaggle/input``, run a few-batch smoke, then pretrain for one session
under a wall-clock cap. The 20 epoch pilot does not fit one session, so
``last.ckpt`` is exported and a later run resumes from it. Outputs in
``/kaggle/working``: ``ssl_encoder.pth``, ``last.ckpt``, ``metrics*.csv``,
``run_summary.json``.

This file does not download datasets and does not call ``kaggle kernels push``.
A pushed kernel gets no env vars or flags: edit the constants below instead.

Local:

    python ops/kaggle/vsr-ssl-pretrain/kernel.py --dry-run [--data-root DIR]
    python ops/kaggle/vsr-ssl-pretrain/kernel.py --local-smoke
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import shutil
import struct
import subprocess
import wave
import sys
from pathlib import Path

ON_KAGGLE = Path("/kaggle/working").is_dir()
WORKING = Path("/kaggle/working") if ON_KAGGLE else Path("pilot_out") / "kaggle-working"
# Checkpoints are 6 GB each and /kaggle/working holds 20 GB, so training writes
# to scratch and only the final files are copied over.
SCRATCH = Path("/kaggle/temp") if ON_KAGGLE else Path("pilot_out") / "kaggle-temp"
INPUT_ROOT = Path("/kaggle/input")
COMILLA_REPO = "https://github.com/espetro/comilla.git"
COMILLA_REF = os.environ.get("COMILLA_REF", "develop")
EXP_NAME = "vsr-ssl-pretrain"
LABEL_FILE = "ssl_train.csv"
ENCODER_NAME = "ssl_encoder.pth"

# Wall-clock cap for this session's full run. The first session is short on
# purpose: it reaches the stop rule's epoch 1 on 10 h of video. Raise to at most
# 540 once run_summary.json says "continue".
SESSION_MINUTES = int(os.environ.get("SSL_SESSION_MINUTES", "120"))
# "" starts fresh; "auto" resumes the one last.ckpt under /kaggle/input.
RESUME = os.environ.get("SSL_RESUME", "")
# Session 0 of the staged runbook: stop after the 4 batch smoke.
SMOKE_ONLY = os.environ.get("SSL_SMOKE_ONLY", "0") == "1"
# T4 memory is unmeasured. On OOM lower MAX_FRAMES (longer clips are dropped).
# Accumulation costs no memory and saves none; the pilot setting is 1.
MAX_FRAMES = int(os.environ.get("SSL_MAX_FRAMES", "400"))
ACCUMULATE = int(os.environ.get("SSL_ACCUMULATE", "1"))

# docs/decisions.md, 2026-12-25 pilot settings. The entry says bf16; the T4 is
# Turing, so this venue uses fp16 with a GradScaler (training/dtypesel.py).
MAX_EPOCHS = 20
WARMUP_EPOCHS = 1
LR = 0.0002
STOP_MARGIN = -0.3  # loss_minus_bound must be below this
STOP_GAP = 0.3  # shuffle_gap must be above this
STOP_SPREAD = 0.018  # teacher_spread must not drop under this
STOP_EPOCH = 1  # zero-based, as in the metrics CSV


def repo_root() -> Path:
    here = Path(__file__).resolve()
    if len(here.parents) > 3:
        return here.parents[3]
    return WORKING / "comilla"  # uploaded flat as /kaggle/src/script.py


def load_base():
    """The vsr-train kernel: bootstrap, markers, data binding, input lookup.

    On Kaggle it only exists inside the comilla clone, so clone first.
    """
    root = repo_root()
    if not (root / "ops").is_dir():
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", COMILLA_REF, COMILLA_REPO, str(root)],
            check=True,
        )
    path = root / "ops" / "kaggle" / "vsr-train" / "kernel.py"
    spec = importlib.util.spec_from_file_location("vsr_train_kernel", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def find_data_root(root: Path) -> Path:
    """The one prepared tree under the inputs, wherever Kaggle mounted it."""
    found = sorted(root.rglob(f"labels/{LABEL_FILE}")) if root.is_dir() else []
    if len(found) != 1:
        raise SystemExit(
            f"data contract: expected one labels/{LABEL_FILE} under {root}, found {len(found)}; "
            "attach the dataset comilla-vsr-ssl"
        )
    return found[0].parent.parent


def check_pairs(data_root: Path, max_frames: int) -> tuple[list[str], dict]:
    """Return the label rows to train on; stop on a missing or mismatched pair."""
    label = data_root / "labels" / LABEL_FILE
    if not label.is_file():
        raise SystemExit(f"data contract: {label} is missing")
    rows: list[str] = []
    problems: list[str] = []
    frames_total = dropped = 0
    for line in label.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        fields = line.split(",")
        if len(fields) != 4 or not fields[2].isdigit():
            raise SystemExit(f"data contract: bad label row {line!r}")
        dataset, rel_path, frames = fields[0], fields[1], int(fields[2])
        if frames > max_frames:
            dropped += 1
            continue
        video = data_root / dataset / rel_path
        audio = next((video.with_suffix(suffix) for suffix in (".flac", ".wav")
                      if video.with_suffix(suffix).is_file()), None)
        if not video.is_file() or audio is None:
            problems.append(f"{rel_path}: missing video or audio")
            continue
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=codec_name,sample_rate,channels",
             "-of", "csv=p=0", str(audio)], capture_output=True, text=True)
        shape = probe.stdout.strip()
        if shape not in ("flac,16000,1", "pcm_s16le,16000,1"):
            problems.append(f"{rel_path}: audio is {shape or 'unreadable'}, need 16 kHz mono FLAC/wav")
            continue
        rows.append(line)
        frames_total += frames
    if problems:
        raise SystemExit(f"data contract: {len(problems)} bad pairs, first: {problems[:5]}")
    if not rows:
        raise SystemExit(f"data contract: no clip of at most {max_frames} frames in {label}")
    stats = {
        "clips": len(rows),
        "frames": frames_total,
        "hours": round(frames_total / 25 / 3600, 3),
        "dropped_over_max_frames": dropped,
    }
    return rows, stats


def ssl_venue_config(driver, data_root: Path, exp_dir: Path, session_minutes: int, resume: Path | None = None):
    return driver.TrainConfig(
        objective="ssl-raven",
        accelerator="gpu",
        precision="16-mixed",
        strategy="auto",  # one GPU
        sync_batchnorm=False,
        num_workers=2,
        max_epochs=MAX_EPOCHS,
        warmup_epochs=WARMUP_EPOCHS,
        max_frames=MAX_FRAMES,
        lr=LR,
        save_top_k=1,
        save_last=True,  # the resume file
        max_time_minutes=session_minutes,
        ckpt_path=resume,
        exp_name=EXP_NAME,
        exp_dir=exp_dir,
        root_dir=data_root,
        train_file=LABEL_FILE,
        logger="csv",
        log_every_n_steps=10,
        video_decoder="torchcodec",
        ssl_mask_prob=0.2,
        ssl_mask_length=3,
        ssl_ema_momentum=0.999,
        ssl_weight_decay=0.04,
        ssl_target_norm="instance",
        ssl_accumulate=ACCUMULATE,
        env={
            "SLURM_JOB_ID": "0",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            # The resume checkpoint is our own; torch>=2.6 defaults would refuse it.
            "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
        },
    )


def smoke_of(driver, config):
    """A few batches from scratch, to catch a venue break before the session."""
    smoke = driver.smoke_config(config)
    smoke.ckpt_path = None
    smoke.max_time_minutes = None
    return smoke


def elapsed_minutes(checkpoint: dict) -> int:
    """Training time already in a checkpoint's Lightning Timer state.

    Lightning restores it on resume and counts it against ``max_time``, so the
    cap for a resumed session has to include it.
    """
    for key, state in checkpoint.get("callbacks", {}).items():
        if str(key).startswith("Timer"):
            return math.ceil(state.get("time_elapsed", {}).get("train", 0.0) / 60)
    return 0


def read_metrics(exp: Path) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(exp.glob("version_*/metrics.csv")):
        with open(path, newline="") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def stop_rule(rows: list[dict]) -> dict:
    """Apply the decision log's stop rule to logged steps (last 20 per epoch)."""
    epochs: dict[int, dict[str, list[float]]] = {}
    for row in rows:
        if not row.get("epoch") or not row.get("loss_minus_bound"):
            continue
        values = epochs.setdefault(int(row["epoch"]), {})
        for name in ("loss_minus_bound", "shuffle_gap", "teacher_spread"):
            values.setdefault(name, []).append(float(row[name]))
    tails = {
        epoch: {name: sum(v[-20:]) / len(v[-20:]) for name, v in values.items()}
        for epoch, values in sorted(epochs.items())
    }
    verdict, reasons = "too_early", []
    if any(t["teacher_spread"] < STOP_SPREAD for t in tails.values()):
        verdict, reasons = "stop", [f"teacher_spread under {STOP_SPREAD}"]
    elif tails and max(tails) >= STOP_EPOCH:
        gate = tails[STOP_EPOCH] if STOP_EPOCH in tails else tails[max(tails)]
        if gate["loss_minus_bound"] < STOP_MARGIN and gate["shuffle_gap"] > STOP_GAP:
            verdict = "continue"
        else:
            verdict, reasons = "stop", [f"loss_minus_bound/shuffle_gap miss {STOP_MARGIN}/{STOP_GAP}"]
    return {"verdict": verdict, "reasons": reasons, "epochs": tails}


def export_outputs(exp: Path, working: Path, summary: dict) -> dict:
    """Move the encoder, resume checkpoint and metrics out of scratch."""
    working.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for name in (ENCODER_NAME, "last.ckpt"):
        if (exp / name).is_file():
            shutil.move(str(exp / name), str(working / name))
            copied.append(name)
    for metrics in sorted(exp.glob("version_*/metrics.csv")):
        name = f"metrics_{metrics.parent.name}.csv"
        shutil.copy2(metrics, working / name)
        copied.append(name)
    summary = {**summary, "copied": copied, "stop_rule": stop_rule(read_metrics(exp))}
    (working / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def write_smoke_pairs(root: Path, clips: int = 4, frames: int = 8) -> None:
    """ssl_prepare's layout with placeholder video and silent 16 kHz wav."""
    from training.crops import write_crop

    rows = []
    for index in range(clips):
        rel = f"youtube-commons_video_seg16s/clip_{index:03d}.mp4"
        video = root / "youtube-commons" / rel
        write_crop(video, frames, 96, 96, seed=index)  # not a real mp4
        with wave.open(str(video.with_suffix(".wav")), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(16000)
            handle.writeframes(struct.pack("<h", 0) * (frames * 640))
        rows.append(f"youtube-commons,{rel},{frames},")
    label = root / "labels" / LABEL_FILE
    label.parent.mkdir(parents=True, exist_ok=True)
    label.write_text("\n".join(rows) + "\n", encoding="utf-8")


def build_plan(driver, data_root: Path) -> dict:
    config = ssl_venue_config(driver, data_root, SCRATCH / "exp", SESSION_MINUTES)
    try:
        data = check_pairs(data_root, MAX_FRAMES)[1]
    except SystemExit as error:
        data = {"error": str(error)}
    smoke = smoke_of(driver, config)
    return {
        "on_kaggle": ON_KAGGLE,
        "working": str(WORKING),
        "data_contract": "/kaggle/input/**/labels/ssl_train.csv plus <dataset>/<rel>.mp4 and .wav (ssl_prepare.py output)",
        "data_root": str(data_root),
        "data": data,
        "venue_patches": driver.patch_names(config),
        "train_argv": driver.build_argv(config, sys.executable),
        "ssl_config": json.loads(driver.ssl_env(config)[driver.SSL_CONFIG_ENV]),
        "precision": config.precision,
        "session_minutes": SESSION_MINUTES,
        "smoke_only": SMOKE_ONLY,
        "resume": RESUME or None,
        "smoke_argv": driver.build_argv(smoke, sys.executable),
        "stop_rule": {"loss_minus_bound_below": STOP_MARGIN, "shuffle_gap_above": STOP_GAP,
                      "teacher_spread_min": STOP_SPREAD, "epoch": STOP_EPOCH},
        "kaggle_submission": {
            "executed": False,
            "commands": [
                "kaggle kernels push -p ops/kaggle/vsr-ssl-pretrain",
                "kaggle kernels status joqsocjoq/comilla-vsr-ssl-pretrain",
                "kaggle kernels output joqsocjoq/comilla-vsr-ssl-pretrain -p OUT_DIR",
            ],
        },
    }


def run_kaggle(base) -> int:
    base.check_gpu()
    # Cheap input checks before the installs and clones.
    source = find_data_root(INPUT_ROOT)
    rows, stats = check_pairs(source, MAX_FRAMES)
    resume = base.resolve_input(RESUME, "last.ckpt", INPUT_ROOT)
    base.mark("data", path=str(source), resume=str(resume) if resume else None, **stats)
    fork, comilla = base.bootstrap_env(repo_root())
    driver = base._driver()

    data_root = base.bind_data_root(source, SCRATCH / "data_root")
    (data_root / "labels" / LABEL_FILE).write_text("\n".join(rows) + "\n", encoding="utf-8")

    minutes = SESSION_MINUTES
    if resume:
        import torch

        done = elapsed_minutes(torch.load(resume, map_location="cpu", weights_only=False, mmap=True))
        minutes += done
        base.mark("resume", already_trained_minutes=done, max_time_minutes=minutes)
    config = ssl_venue_config(driver, data_root, SCRATCH / "exp", minutes, resume)

    smoke = smoke_of(driver, config)
    base.mark("venue_patches", applied=driver.apply_patches(fork, smoke))
    rc = driver.run(smoke, fork, log_path=WORKING / "train_smoke.log")
    if rc != 0:
        base.mark("train_smoke_failed", returncode=rc)
        return rc
    base.mark("train_smoke_done")
    shutil.rmtree(SCRATCH / "exp" / smoke.exp_name, ignore_errors=True)
    if SMOKE_ONLY:
        base.mark("smoke_only_done")
        return 0

    driver.apply_patches(fork, config)
    base.mark("train_cmd", argv=driver.build_argv(config, sys.executable))
    rc = driver.run(config, fork, log_path=WORKING / "train.log")
    # Export even after a failure: a partial last.ckpt is still resumable.
    exp = SCRATCH / "exp" / EXP_NAME
    summary = export_outputs(exp, WORKING, {
        "returncode": rc,
        "data": stats,
        "session_minutes": SESSION_MINUTES,
        "resumed_from": str(resume) if resume else None,
        "ssl_config": json.loads(driver.ssl_env(config)[driver.SSL_CONFIG_ENV]),
    })
    base.mark("exported", files=summary["copied"], stop_rule=summary["stop_rule"]["verdict"])
    if rc == 0 and ENCODER_NAME not in summary["copied"]:
        base.mark("encoder_missing")
        return 1
    return rc


def run_local_smoke(base, data_root: Path) -> int:
    """CPU contract check on synthetic pairs, then the stdlib pilot. No train.py."""
    write_smoke_pairs(data_root)
    _rows, stats = check_pairs(data_root, MAX_FRAMES)
    base.mark("data", path=str(data_root), **stats)
    comilla = repo_root()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(comilla) + os.pathsep + env.get("PYTHONPATH", "")
    pilot_out = (WORKING / "ssl_pilot_out").resolve()
    env["PILOT_ARTIFACT_DIR"] = str(pilot_out)
    rc = subprocess.run(
        [sys.executable, "-m", "training.pilot", "--allow-cpu", "--synthetic-data",
         "--steps", "8", "--kill-resume-drill", "--artifact-dir", str(pilot_out)],
        cwd=comilla, env=env,
    ).returncode
    export_outputs(SCRATCH / "exp" / EXP_NAME, WORKING / "ssl_smoke", {"returncode": rc, "data": stats})
    base.mark("done" if rc == 0 else "pilot_failed", returncode=rc)
    return rc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Comilla VSR SSL pretrain Kaggle kernel")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--local-smoke", action="store_true")
    parser.add_argument("--data-root", type=Path, help="local prepared tree to check in --dry-run")
    args, _unknown = parser.parse_known_args(argv)

    base = load_base()
    if ON_KAGGLE and not args.dry_run and not args.local_smoke:
        return run_kaggle(base)
    smoke_data = repo_root() / "pilot_out" / "ssl_smoke_data"
    if args.local_smoke:
        sys.path.insert(0, str(repo_root()))
        return run_local_smoke(base, smoke_data)
    print(json.dumps(build_plan(base._driver(), args.data_root or smoke_data), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
