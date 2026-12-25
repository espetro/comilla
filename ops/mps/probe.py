"""Coordinate-gated MPS probe runner for comilla.

Every MPS-touching job on this machine runs under a shared `coordinate` lease
key, so a project that runs MPS work cannot starve the others. The lease key
is the same for every project (`mps:gpu`), which is what makes the mutual
exclusion work: two projects running MPS probes queue behind each other
instead of competing for the same GPU.

Usage (from a coordinate job, never as a bare foreground process):

    coordinate enqueue --cwd <repo> --max-runtime 2h -- \
        ops/mps/probe.py --probe train --max-epochs 1

Probes:

- ``train``  : the pinned auto_avsr recipe on MPS, through the shared driver.
- ``decode`` : greedy CTC decode smoke over a checkpoint.
- ``qat``    : the same training run with weight-only fake quantization
               enabled for the last fraction of the schedule.

The probe prints a JSON summary and writes it to the work directory; the
caller (a coordinate job) is responsible for the wake-up.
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
DEFAULT_AUTO_AVSR = Path("/Volumes/Sandisk/agents/tmp/comilla-onnx/auto_avsr")
DEFAULT_DATA_ROOT = Path("/Volumes/Sandisk/agents/tmp/comilla-vsr-autoavsr-v2")
DEFAULT_WORK = Path("/Volumes/Sandisk/agents/tmp/comilla-mps/probe")
DEFAULT_EXP = Path("/Volumes/Sandisk/agents/tmp/comilla-mps/exp")
DEFAULT_PYTHON = Path("/Volumes/Sandisk/agents/tmp/comilla-mps/.venv/bin/python")

# The shared lease key. Every project that runs MPS work on this machine must
# use this key, otherwise the mutual exclusion does not hold.
MPS_LEASE_KEY = "mps:gpu"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--probe",
        choices=["train", "decode", "qat"],
        default="train",
    )
    parser.add_argument("--auto-avsr", type=Path, default=DEFAULT_AUTO_AVSR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--exp-dir", type=Path, default=DEFAULT_EXP)
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--exp-name", default=None)
    parser.add_argument("--objective", choices=["supervised", "ssl-raven"], default="supervised")
    parser.add_argument("--precision", choices=["bf16-mixed", "16-mixed", "fp32"], default="bf16-mixed")
    parser.add_argument("--ssl-encoder-blocks", type=int, default=12)
    parser.add_argument("--ssl-target-norm", choices=["instance", "none"], default="instance")
    parser.add_argument("--ssl-accumulate", type=int, default=1)
    parser.add_argument("--max-epochs", type=int, default=1)
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=400)
    parser.add_argument("--train-num-buckets", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--save-top-k", type=int, default=1)
    parser.add_argument(
        "--no-save-last",
        dest="save_last",
        action="store_false",
        default=True,
        help="skip the duplicate last.ckpt (each checkpoint is ~2.9 GB)",
    )
    parser.add_argument("--limit-train-batches", type=int, default=None)
    parser.add_argument("--limit-val-batches", type=int, default=None)
    parser.add_argument("--max-time-minutes", type=int, default=None)
    parser.add_argument(
        "--qat-fraction",
        type=float,
        default=0.5,
        help="fraction of the schedule that runs with fake quantization",
    )
    parser.add_argument("--qat-bits", type=int, default=8)
    parser.add_argument("--ckpt", type=Path, default=None, help="checkpoint for --probe decode")
    parser.add_argument("--max-clips", type=int, default=5)
    parser.add_argument(
        "--lease-wait",
        default="2h",
        help="how long to queue for the shared MPS lease (e.g. 30m, 2h)",
    )
    return parser.parse_args(argv)


def _lease_key() -> str:
    return MPS_LEASE_KEY


def run_under_lease(argv: list[str], wait: str) -> subprocess.CompletedProcess:
    """Run ``argv`` under the shared MPS lease; queue instead of failing."""
    cmd = [
        "coordinate",
        "run",
        "--key",
        _lease_key(),
        "--label",
        "comilla-mps-probe",
        "--wait",
        wait,
        "--",
        *argv,
    ]
    print("MPS-LEASE " + json.dumps({"key": _lease_key(), "cmd": cmd[:6]}), flush=True)
    return subprocess.run(cmd, cwd=REPO)


def probe_train(args: argparse.Namespace, qat: bool) -> dict:
    """Run the pinned recipe on MPS through the shared driver."""
    train_local = _load(REPO / "ops" / "mps" / "train_local.py", "comilla_train_local")
    argv = [
        "--auto-avsr", str(args.auto_avsr),
        "--data-root", str(args.data_root),
        "--exp-dir", str(args.exp_dir),
        "--work-dir", str(args.work_dir),
        "--python", str(args.python),
        "--max-epochs", str(args.max_epochs),
        "--warmup-epochs", str(args.warmup_epochs),
        "--max-frames", str(args.max_frames),
        "--train-num-buckets", str(args.train_num_buckets),
        "--lr", str(args.lr),
        "--save-top-k", str(args.save_top_k),
        "--objective", args.objective,
        "--precision", args.precision,
        "--ssl-encoder-blocks", str(args.ssl_encoder_blocks),
        "--ssl-target-norm", args.ssl_target_norm,
        "--ssl-accumulate", str(args.ssl_accumulate),
    ]
    if not args.save_last:
        argv.append("--no-save-last")
    if args.exp_name:
        argv += ["--exp-name", args.exp_name]
    if qat:
        argv += ["--qat-schedule", "final-fraction", "--qat-fraction", str(args.qat_fraction),
                 "--qat-bits", str(args.qat_bits)]
    if args.limit_train_batches is not None:
        argv += ["--limit-train-batches", str(args.limit_train_batches)]
    if args.limit_val_batches is not None:
        argv += ["--limit-val-batches", str(args.limit_val_batches)]
    if args.max_time_minutes is not None:
        argv += ["--max-time-minutes", str(args.max_time_minutes)]

    t0 = time.time()
    proc = subprocess.run(
        [str(args.python), str(REPO / "ops" / "mps" / "train_local.py"), *argv],
        cwd=REPO,
    )
    summary_path = args.work_dir / "mps_summary.json"
    summary: dict = {}
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            summary = {"error": "unreadable summary"}
    summary["probe"] = "qat" if qat else "train"
    summary["probe_wall_s"] = round(time.time() - t0, 1)
    summary["probe_returncode"] = proc.returncode
    return summary


def probe_decode(args: argparse.Namespace) -> dict:
    """Greedy CTC decode smoke over a checkpoint."""
    if not args.ckpt:
        raise SystemExit("--probe decode needs --ckpt")
    argv = [
        str(args.python),
        str(REPO / "ops" / "mps" / "decode_smoke.py"),
        "--auto-avsr", str(args.auto_avsr),
        "--data-root", str(args.data_root),
        "--ckpt", str(args.ckpt),
        "--max-clips", str(args.max_clips),
    ]
    proc = subprocess.run(argv, cwd=REPO)
    return {"probe": "decode", "probe_returncode": proc.returncode, "ckpt": str(args.ckpt)}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    if args.probe == "decode":
        payload = probe_decode(args)
    elif args.probe == "qat":
        payload = probe_train(args, qat=True)
    else:
        payload = probe_train(args, qat=False)
    out = args.work_dir / f"probe_{args.probe}.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("PROBE " + json.dumps({k: v for k, v in payload.items() if k != "plan"}), flush=True)
    print("probe summary written to", out)
    return int(payload.get("probe_returncode", 0))


if __name__ == "__main__":
    raise SystemExit(main())
