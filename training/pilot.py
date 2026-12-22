"""Measured VSR training pilot: ``python -m training.pilot``.

The pilot exists to measure the venue, not to train a model: steps/s,
peak VRAM, crop throughput, checkpoint write time, and a kill-and-resume
drill. One module runs unchanged on Kaggle batch, Colab, and HF Jobs.

Contract: zero interactive input; config by argv and environment; every
artifact under the directory given by ``PILOT_ARTIFACT_DIR`` (or
``--artifact-dir``). Meaningful exit codes:

- 0: completed (or ``--dry-run`` printed the plan)
- 2: GPU assertion failed at step 0 (no CUDA or no nvidia-smi)
- 3: wall-clock budget exhausted (a checkpoint is written before exit)
- 1: any other failure

``--allow-cpu`` exists only for the local Apple Silicon smoke and prints
a loud warning. CPU smoke policy: tiny model, seconds, stdlib only.
Silent CPU fallback is a documented failure mode. Single GPU only, no DDP.
This is not the auto_avsr training recipe; that lives in `ops/kaggle/vsr-train/` and runs after this pilot on Kaggle.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from training.checkpoint import (
    config_hash,
    latest_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from training.crops import (
    KAGGLE_INPUT,
    LABEL_NAME,
    inspect_root,
    measure_crop_throughput,
    write_smoke_dataset,
)
from training.dtypesel import select_dtype
from training.tiny import TinyConfig, TinyVSR

EXIT_OK = 0
EXIT_ENV = 2
EXIT_BUDGET = 3
EXIT_ERROR = 1

ARTIFACT_ENV_VAR = "PILOT_ARTIFACT_DIR"
LOG_FILE = "train_log.jsonl"
REPORT_FILE = "pilot_report.json"
CHECKPOINT_SUBDIR = "checkpoints"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m training.pilot",
        description="Measured VSR training pilot (module docstring is the venue contract).",
    )
    parser.add_argument("--steps", type=int, default=100, help="total optimizer steps")
    parser.add_argument(
        "--kill-resume-drill",
        action="store_true",
        help="simulate a kill at ~40%% of the run, resume from checkpoint, verify continuity",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="permit CPU execution for the Apple Silicon smoke ONLY; logged loudly",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="probe the environment, print the resolved plan, train nothing",
    )
    parser.add_argument(
        "--artifact-dir",
        default=os.environ.get(ARTIFACT_ENV_VAR, "pilot_out"),
        help=f"artifact directory (default: ${ARTIFACT_ENV_VAR} or ./pilot_out)",
    )
    parser.add_argument("--ckpt-every", type=int, default=25, help="checkpoint cadence in steps")
    parser.add_argument("--keep", type=int, default=2, help="rolling checkpoints retained")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="wall-clock budget; on exhaustion a checkpoint is written and exit code is 3",
    )
    parser.add_argument(
        "--data-root",
        default=os.environ.get("COMILLA_VSR_ROOT", str(KAGGLE_INPUT)),
        help="auto_avsr-format crop+transcript root (default: /kaggle/input/comilla-vsr)",
    )
    parser.add_argument(
        "--label-name",
        default=LABEL_NAME,
        help="filename under <data-root>/labels/",
    )
    parser.add_argument(
        "--synthetic-data",
        action="store_true",
        help="build a tiny synthetic crop tree under the artifact dir (CPU smoke)",
    )
    return parser.parse_args(argv)


def _try_torch_probe() -> dict:
    """Optional torch/CUDA facts. Missing torch is fine for the CPU smoke."""
    try:
        import torch
    except ImportError:
        return {
            "torch_version": None,
            "cuda_available": False,
            "device_count": 0,
            "device_name": None,
            "compute_capability": None,
        }
    cuda_available = bool(torch.cuda.is_available())
    device_count = torch.cuda.device_count() if cuda_available else 0
    compute_capability = None
    device_name = None
    if cuda_available:
        capability = torch.cuda.get_device_capability(0)
        compute_capability = (int(capability[0]), int(capability[1]))
        device_name = torch.cuda.get_device_name(0)
    return {
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "device_count": device_count,
        "device_name": device_name,
        "compute_capability": compute_capability,
    }


def probe_environment() -> dict:
    """Everything the GPU assertion and the dtype decision need."""
    nvidia_smi = shutil.which("nvidia-smi")
    torch_probe = _try_torch_probe()
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "nvidia_smi_present": nvidia_smi is not None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "dtype": asdict(select_dtype(torch_probe["compute_capability"])),
        **torch_probe,
    }


def git_revision() -> str:
    try:
        root = Path(__file__).resolve().parent.parent
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _rng_snapshot() -> dict:
    snapshot = {"python": random.getstate()}
    try:
        import numpy as np

        snapshot["numpy"] = np.random.get_state()
    except ImportError:
        snapshot["numpy"] = None
    return snapshot


def _rng_restore(snapshot: dict) -> None:
    random.setstate(snapshot["python"])
    if snapshot.get("numpy") is not None:
        import numpy as np

        np.random.set_state(snapshot["numpy"])


def _log_line(log_path: Path, record: dict) -> None:
    with open(log_path, "a") as handle:
        handle.write(json.dumps(record) + "\n")


class _BudgetExhausted(Exception):
    def __init__(self, step: int):
        self.step = step


def _peak_vram_mb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 2**20
    except ImportError:
        pass
    return 0.0


def _config_hash(args: argparse.Namespace) -> str:
    return config_hash(
        {"steps": args.steps, "seed": args.seed, "lr": args.lr, "backend": "tiny"}
    )


def _payload(args: argparse.Namespace, backend: TinyVSR, step: int, dtype_name: str) -> dict:
    return {
        "step": step,
        "model": backend.state_dict(),
        "optimizer": {"opt_m": list(backend.opt_m)},
        "scaler": backend.scaler,
        "rng": _rng_snapshot(),
        "sampler": backend.position(),
        "config": backend.config_summary(),
        "config_hash": _config_hash(args),
        "git_revision": git_revision(),
        "dtype": dtype_name,
    }


def _snapshot_continuity(backend: TinyVSR, step: int) -> dict:
    return {
        "step": step,
        "param_sha256": backend.param_sha256(),
        "position": backend.position(),
    }


def _verify_continuity(backend: TinyVSR, step: int, snapshot: dict) -> dict:
    checks = {
        "step_match": step == snapshot["step"],
        "params_match": backend.param_sha256() == snapshot["param_sha256"],
        "position_match": backend.position() == snapshot["position"],
    }
    checks["all_match"] = all(checks.values())
    return checks


def _train_segment(
    args: argparse.Namespace,
    artifact_dir: Path,
    backend: TinyVSR,
    records,
    dtype_choice,
    kill_step: int | None,
    log_path: Path,
    expected_snapshot: dict | None = None,
) -> dict:
    ckpt_dir = artifact_dir / CHECKPOINT_SUBDIR
    resume_path = latest_checkpoint(ckpt_dir)
    resumed_from_step = 0
    continuity = None
    if resume_path is not None:
        payload = load_checkpoint(resume_path)
        if payload.get("config_hash") != _config_hash(args):
            _log_line(log_path, {"event": "config_mismatch_warning", "checkpoint": str(resume_path)})
        backend.load_state_dict(payload["model"])
        if payload.get("optimizer") and "opt_m" in payload["optimizer"]:
            backend.opt_m = list(payload["optimizer"]["opt_m"])
        _rng_restore(payload["rng"])
        backend.restore_position(payload["sampler"])
        resumed_from_step = payload["step"]
        if expected_snapshot is not None:
            continuity = _verify_continuity(backend, resumed_from_step, expected_snapshot)
        _log_line(
            log_path,
            {
                "event": "resume",
                "step": resumed_from_step,
                "checkpoint": str(resume_path),
                "continuity": continuity,
            },
        )

    step_times: list[float] = []
    step_rows: list[int] = []
    peak_vram_mb = 0.0
    checkpoint_writes: list[dict] = []
    segment_start = time.perf_counter()
    loss = None
    n_records = max(len(records), 1)

    for step in range(resumed_from_step + 1, args.steps + 1):
        record = records[(step - 1) % n_records]
        step_start = time.perf_counter()
        loss, rows = backend.step_on_crop(record)
        step_s = time.perf_counter() - step_start
        step_times.append(step_s)
        step_rows.append(rows)
        peak_vram_mb = max(peak_vram_mb, _peak_vram_mb())
        _log_line(
            log_path,
            {
                "event": "step",
                "step": step,
                "loss": round(loss, 6),
                "s_per_step": round(step_s, 6),
                "peak_vram_mb": round(peak_vram_mb, 1),
                "crops_per_s": round(rows / step_s, 1) if step_s else None,
            },
        )

        if kill_step is not None and step == kill_step:
            path, write_s = save_checkpoint(
                ckpt_dir, step, _payload(args, backend, step, dtype_choice.name), keep=args.keep
            )
            _log_line(
                log_path,
                {
                    "event": "checkpoint",
                    "step": step,
                    "path": str(path),
                    "write_s": round(write_s, 4),
                    "reason": "pre-kill drill",
                },
            )
            return {
                "outcome": "killed",
                "step": step,
                "loss": loss,
                "continuity_snapshot": _snapshot_continuity(backend, step),
                "peak_vram_mb": peak_vram_mb,
                "step_times": step_times,
                "step_rows": step_rows,
                "checkpoint_writes": checkpoint_writes,
                "resumed_from_step": resumed_from_step,
            }

        if step % args.ckpt_every == 0 or step == args.steps:
            path, write_s = save_checkpoint(
                ckpt_dir, step, _payload(args, backend, step, dtype_choice.name), keep=args.keep
            )
            checkpoint_writes.append({"step": step, "write_s": write_s, "path": str(path)})
            _log_line(
                log_path,
                {
                    "event": "checkpoint",
                    "step": step,
                    "path": str(path),
                    "write_s": round(write_s, 4),
                    "reason": "cadence",
                },
            )

        if args.max_seconds is not None and time.perf_counter() - segment_start > args.max_seconds:
            save_checkpoint(
                ckpt_dir, step, _payload(args, backend, step, dtype_choice.name), keep=args.keep
            )
            raise _BudgetExhausted(step)

    return {
        "outcome": "completed",
        "step": args.steps,
        "loss": loss,
        "peak_vram_mb": peak_vram_mb,
        "step_times": step_times,
        "step_rows": step_rows,
        "checkpoint_writes": checkpoint_writes,
        "resumed_from_step": resumed_from_step,
        "resume_continuity": continuity,
    }


def _summarize(times: list[float], batch_rows: list[int]) -> dict:
    if not times:
        return {"median_s_per_step": None, "mean_crops_per_s": None}
    ordered = sorted(times)
    total_rows = sum(batch_rows) if batch_rows else None
    return {
        "median_s_per_step": round(ordered[len(ordered) // 2], 6),
        "mean_crops_per_s": round(total_rows / sum(times), 1) if total_rows else None,
    }


def _resolve_data(args: argparse.Namespace, artifact_dir: Path) -> dict:
    """Pick the tree to measure.

    ``--synthetic-data`` always wins. Otherwise a real auto_avsr tree is used when the
    requested root holds the label file, even on the CPU smoke, so a converted tree can
    be validated locally. Without one, the CPU smoke falls back to its own crops and a
    GPU run fails loudly on the missing label file.
    """
    data_root = Path(args.data_root)
    label_path = data_root / "labels" / args.label_name
    if args.synthetic_data:
        smoke_root = artifact_dir / "smoke_data"
        contract = write_smoke_dataset(smoke_root, seed=args.seed)
        source = "synthetic"
    elif label_path.is_file():
        contract = inspect_root(args.data_root, args.label_name)
        source = "data-root"
    elif args.allow_cpu:
        smoke_root = artifact_dir / "smoke_data"
        contract = write_smoke_dataset(smoke_root, seed=args.seed)
        source = "synthetic"
    else:
        contract = inspect_root(args.data_root, args.label_name)
        source = "data-root"
    return {"contract": contract, "source": source}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.steps < 1:
        print("error: --steps must be >= 1", file=sys.stderr)
        return EXIT_ERROR
    artifact_dir = Path(args.artifact_dir)
    probe = probe_environment()
    dtype_choice = select_dtype(probe["compute_capability"])
    kill_step = int(args.steps * 0.4) if args.kill_resume_drill else None
    gpu_ok = probe["cuda_available"] and probe["nvidia_smi_present"]

    if args.dry_run:
        plan = {
            "command": (
                f"python -m training.pilot --steps {args.steps}"
                + (" --kill-resume-drill" if args.kill_resume_drill else "")
            ),
            "artifact_dir": str(artifact_dir),
            "data_root": args.data_root,
            "ckpt_every": args.ckpt_every,
            "keep": args.keep,
            "kill_step": kill_step,
            "gpu_assertion_would_pass": gpu_ok,
            "dtype": asdict(dtype_choice),
            "environment": probe,
            "train_recipe": "stub: auto_avsr train.py lands after M3.1/M3.2 accept data",
        }
        print(json.dumps(plan, indent=2, default=str))
        return EXIT_OK

    artifact_dir.mkdir(parents=True, exist_ok=True)
    log_path = artifact_dir / LOG_FILE
    _log_line(
        log_path,
        {"event": "start", "args": vars(args), "environment": probe, "git_revision": git_revision()},
    )

    if not gpu_ok and not args.allow_cpu:
        _log_line(log_path, {"event": "gpu_assertion_failed", "probe": probe})
        print(
            "FATAL: GPU assertion failed at step 0: "
            f"cuda_available={probe['cuda_available']} "
            f"nvidia_smi_present={probe['nvidia_smi_present']}. "
            "Silent CPU fallback is a documented failure mode; refusing to run. "
            "Use --allow-cpu only for the local Apple Silicon smoke.",
            file=sys.stderr,
        )
        return EXIT_ENV

    if not gpu_ok:
        print(
            "WARNING: --allow-cpu set: CPU smoke mode, measurements are not venue numbers.",
            file=sys.stderr,
        )
    print(
        f"pilot: device={'cuda' if probe['cuda_available'] else 'cpu'} "
        f"({probe['device_name'] or 'cpu'}) "
        f"dtype={dtype_choice.name} grad_scaler={dtype_choice.use_grad_scaler} "
        f"({dtype_choice.reason})"
    )

    resolved = _resolve_data(args, artifact_dir)
    contract = resolved["contract"]
    if not contract.ok:
        _log_line(
            log_path,
            {"event": "data_contract_failed", "missing": list(contract.missing), "root": str(contract.root)},
        )
        print(
            f"error: data contract failed under {contract.root}: missing {list(contract.missing)}",
            file=sys.stderr,
        )
        return EXIT_ERROR

    crop_stats = measure_crop_throughput(contract)
    _log_line(log_path, {"event": "crop_throughput", **crop_stats, "source": resolved["source"]})

    random.seed(args.seed)
    backend = TinyVSR(TinyConfig(lr=args.lr), seed=args.seed)
    drill = None
    try:
        first = _train_segment(
            args, artifact_dir, backend, contract.records, dtype_choice, kill_step, log_path
        )
        if first["outcome"] == "killed":
            snapshot = first["continuity_snapshot"]
            print(
                f"drill: simulated kill at step {first['step']}; "
                "tearing down all state and resuming from checkpoint"
            )
            _log_line(
                log_path,
                {
                    "event": "kill",
                    "step": first["step"],
                    "note": "simulated process death; all state torn down",
                },
            )
            del first
            del backend
            gc.collect()
            backend = TinyVSR(TinyConfig(lr=args.lr), seed=args.seed)
            resumed = _train_segment(
                args,
                artifact_dir,
                backend,
                contract.records,
                dtype_choice,
                None,
                log_path,
                expected_snapshot=snapshot,
            )
            continuity = resumed.get("resume_continuity") or {}
            drill = {
                "kill_step": snapshot["step"],
                "resumed_from_step": resumed["resumed_from_step"],
                "continuity": continuity,
            }
            _log_line(log_path, {"event": "drill_result", **drill})
            print(f"drill: continuity {continuity}")
            result = resumed
        else:
            result = first
    except _BudgetExhausted as budget:
        _log_line(log_path, {"event": "budget_exhausted", "step": budget.step})
        print(f"budget exhausted at step {budget.step}; checkpoint written", file=sys.stderr)
        return EXIT_BUDGET
    except KeyboardInterrupt:
        _log_line(log_path, {"event": "interrupted"})
        return EXIT_ERROR

    report = {
        "environment": probe,
        "dtype_choice": dtype_choice.reason,
        "steps_completed": result["step"],
        "final_loss": result["loss"],
        "peak_vram_mb": result["peak_vram_mb"],
        "crop_throughput": crop_stats,
        "performance": _summarize(result["step_times"], result["step_rows"]),
        "checkpoint_writes_s": [round(w["write_s"], 4) for w in result["checkpoint_writes"]],
        "drill": drill,
        "git_revision": git_revision(),
        "finished_at_unix": time.time(),
    }
    (artifact_dir / REPORT_FILE).write_text(json.dumps(report, indent=2, default=str) + "\n")
    _log_line(log_path, {"event": "finish", "steps": result["step"], "final_loss": result["loss"]})
    print(
        f"pilot done: {result['step']} steps, final loss {result['loss']:.4f}, "
        f"report at {artifact_dir / REPORT_FILE}"
    )
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
