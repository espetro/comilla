"""Is the pretrained encoder better than random init yet? A short MPS probe.

    python3 ops/vsr_train/ssl_probe.py --encoder RUN/ssl_encoder.pth --stage s1

Enqueues one ``coordinate`` job holding the ``mps:gpu`` lease and prints its id.
The job fine-tunes on dataset v4 twice with identical settings, seed and batch
order (train.py seeds 42): once from the encoder, once from scratch. It compares
training loss on the same steps and validation loss after each block of steps,
and writes ``<work>/<stage>/probe.json``. At the default 4 x 100 steps the two
arms take 30 to 50 minutes on the M4.

This is a loss probe for a go/no-go decision, not a recognition score: WER
claims only come from the eval harness.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
AUTO_AVSR_PIN = "182b62837773ab01052d4ac21ef1d2203ea7d267"
AUTO_AVSR_REPO = "https://github.com/mpc001/auto_avsr.git"
LOCAL_CLONE = Path("/Volumes/Sandisk/agents/avsr-upstream")
DEFAULT_PYTHON = Path("/Volumes/Sandisk/agents/tmp/comilla-mps/.venv/bin/python")
DEFAULT_DATA = Path.home() / "comilla-datasets" / "comilla-vsr-autoavsr-v4"
DEFAULT_WORK = Path.home() / ".cache" / "comilla-ssl-probe"
ARMS = ("pretrained", "scratch")
LOADED = "Pretrained weights of the frontend, proj_encoder and encoder component are loaded successfully."
MIN_PAIRING = 0.5  # per-step losses of matched batches move together
# Smallest train loss difference that counts, as a share of the scratch loss.
# One seed cannot measure init-to-init spread, and the collapsed v4 encoder
# showed a "significant" 0.35%.
MIN_EFFECT = 0.01


def arm_argv(args, arm: str, out: Path) -> list[str]:
    """``train_local.py`` call for one arm; the arms differ only in the encoder."""
    argv = [
        str(args.python), str(REPO / "ops" / "mps" / "train_local.py"),
        "--python", str(args.python),
        "--auto-avsr", str(out / "auto_avsr"),
        "--data-root", str(args.data_root),
        "--exp-dir", str(out / "exp"),
        "--work-dir", str(out / f"work-{arm}"),
        "--exp-name", arm,
        "--max-epochs", str(args.blocks), "--warmup-epochs", "0",
        "--limit-train-batches", str(args.steps_per_block),
        "--max-frames", "400", "--train-num-buckets", "8", "--lr", "0.0002",
        # No checkpoints: only the metrics CSV is read, and each is 3 GB.
        "--save-top-k", "0", "--no-save-last",
    ]
    if arm == "pretrained":
        argv += ["--pretrained-encoder", str(args.encoder)]
    return argv


def read_arm(path: Path) -> tuple[dict[int, float], dict[int, float]]:
    """(train loss by step, validation loss by steps trained) from a metrics CSV."""
    train: dict[int, float] = {}
    val: dict[int, float] = {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("loss_step"):
                train[int(row["step"])] = float(row["loss_step"])
            if row.get("loss_val"):
                val[int(row["step"]) + 1] = float(row["loss_val"])
    return train, val


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def _correlation(a: list[float], b: list[float]) -> float:
    ma, mb = _mean(a), _mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den if den else 0.0


def compare(pretrained, scratch) -> dict:
    """better / worse / inconclusive from matched steps. Negative diffs favour the encoder."""
    (p_train, p_val), (s_train, s_val) = pretrained, scratch
    steps = sorted(set(p_train) & set(s_train))
    val_steps = sorted(set(p_val) & set(s_val))
    if not steps or not val_steps:
        return {"verdict": "invalid", "reason": "the arms share no train steps or no validation point"}
    if not all(math.isfinite(v) for arm in (p_train, s_train, p_val, s_val) for v in arm.values()):
        return {"verdict": "invalid", "reason": "non-finite loss"}
    pairing = _correlation([p_train[s] for s in steps], [s_train[s] for s in steps])
    late = steps[len(steps) // 2:]
    diffs = [p_train[s] - s_train[s] for s in late]
    # Block means, because neighbouring steps are not independent.
    size = max(10, len(diffs) // 10)
    blocks = [_mean(diffs[i:i + size]) for i in range(0, len(diffs) - size + 1, size)]
    mean = _mean(diffs)
    error = None
    if len(blocks) >= 5:
        centre = _mean(blocks)
        error = math.sqrt(sum((b - centre) ** 2 for b in blocks) / (len(blocks) - 1) / len(blocks))
    val_diff = {s: p_val[s] - s_val[s] for s in val_steps}
    last_val = val_diff[val_steps[-1]]
    scratch_late = _mean(s_train[s] for s in late)
    relative = mean / abs(scratch_late)
    verdict = "inconclusive"
    if pairing < MIN_PAIRING:
        verdict = "invalid"
    elif error is not None and mean + 2 * error < 0 and relative <= -MIN_EFFECT and last_val < 0:
        verdict = "better"
    elif error is not None and mean - 2 * error > 0 and relative >= MIN_EFFECT and last_val > 0:
        verdict = "worse"
    return {
        "verdict": verdict,
        "matched_steps": len(steps),
        "pairing_correlation": pairing,
        "train_late_diff": mean,
        "train_late_diff_stderr": error,
        "train_late_relative": relative,
        "min_effect": MIN_EFFECT,
        "train_late_pretrained": _mean(p_train[s] for s in late),
        "train_late_scratch": scratch_late,
        "val": {str(s): {"pretrained": p_val[s], "scratch": s_val[s], "diff": val_diff[s]} for s in val_steps},
    }


def latest_metrics(out: Path, arm: str) -> Path:
    found = sorted((out / "exp" / arm).glob("version_*/metrics.csv"),
                   key=lambda p: int(p.parent.name.split("_")[1]))
    if not found:
        raise SystemExit(f"probe: arm {arm} wrote no metrics.csv")
    return found[-1]


def run(args) -> int:
    """The job body: private clone, both arms, comparison."""
    out = args.work / args.stage
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    clone = out / "auto_avsr"
    # The driver patches the clone in place, so never share one.
    source = str(LOCAL_CLONE) if LOCAL_CLONE.is_dir() else AUTO_AVSR_REPO
    subprocess.run(["git", "clone", "--quiet", "--no-checkout", source, str(clone)], check=True)
    subprocess.run(["git", "-C", str(clone), "checkout", "--quiet", AUTO_AVSR_PIN], check=True)

    for arm in ARMS:
        print(f"PROBE arm {arm}", flush=True)
        rc = subprocess.run(arm_argv(args, arm, out), cwd=REPO).returncode
        if rc != 0:
            raise SystemExit(f"probe: arm {arm} exited {rc}; see {out / f'work-{arm}' / 'train.log'}")
        log = (out / f"work-{arm}" / "train.log").read_text(errors="replace")
        if (LOADED in log) != (arm == "pretrained"):
            raise SystemExit(f"probe: arm {arm} did not initialise as intended")
    # Weight-for-weight proof that the file is what the pretrained arm started from.
    subprocess.run([str(args.python), str(REPO / "ops" / "vsr_train" / "check_handoff.py"),
                    str(clone), str(args.encoder)], check=True)

    result = compare(*(read_arm(latest_metrics(out, arm)) for arm in ARMS))
    result.update(stage=args.stage, encoder=str(args.encoder), data_root=str(args.data_root),
                  steps_per_block=args.steps_per_block, blocks=args.blocks)
    (out / "probe.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"SSL probe {args.stage}: {result['verdict']} -> {out / 'probe.json'}")
    return 1 if result["verdict"] == "invalid" else 0


def enqueue_argv(args, argv: list[str]) -> list[str]:
    return ["coordinate", "enqueue", "--slot", "mps:gpu", "--cwd", str(REPO),
            "--max-runtime", "2h", "--max-attempts", "1", "--",
            "caffeinate", "-i", sys.executable, str(Path(__file__).resolve()), *argv, "--in-job"]


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--stage", required=True, help="names the output directory, e.g. s1")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON, help="interpreter with torch")
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--steps-per-block", type=int, default=100)
    parser.add_argument("--blocks", type=int, default=4, help="validation points per arm")
    parser.add_argument("--in-job", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.stage.replace("-", "").replace("_", "").isalnum():
        parser.error("--stage takes letters, digits, - and _ (it names a directory that gets replaced)")
    for name in ("encoder", "data_root", "work"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    # Not resolved: a venv python is a symlink that must stay one.
    args.python = Path(os.path.abspath(args.python.expanduser()))
    return args


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    for path, what in ((args.encoder, "encoder"), (args.python, "python"), (args.data_root / "labels", "dataset")):
        if not path.exists():
            raise SystemExit(f"probe: no {what} at {path}")
    if args.in_job:
        return run(args)
    # Absolute paths, so the job does not depend on the caller's directory.
    job = []
    for name, value in (("encoder", args.encoder), ("stage", args.stage), ("data-root", args.data_root),
                        ("python", args.python), ("work", args.work),
                        ("steps-per-block", args.steps_per_block), ("blocks", args.blocks)):
        job += [f"--{name}", str(value)]
    command = enqueue_argv(args, job)
    if args.dry_run:
        out = args.work / args.stage
        print(json.dumps({"enqueue": command, **{arm: arm_argv(args, arm, out) for arm in ARMS}}, indent=2))
        return 0
    return subprocess.run(command).returncode


if __name__ == "__main__":
    raise SystemExit(main())
