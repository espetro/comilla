"""Stage gate for the ssl-raven pretrain: PASS or FAIL before more GPU hours.

    python ops/vsr_train/ssl_gate.py --metrics S1/metrics_version_0.csv [S2/... ] \
        --encoder S2/ssl_encoder.pth [--out gate.json]

Pass the metrics CSVs of every session so far, oldest first, and the encoder of
the latest one. Needs torch for the checkpoint check; without it the gate fails.
Prints JSON on stdout and a summary on stderr; exit 0 is PASS, 1 is FAIL.

The constant-predictor bound is not one number. ``ssl_raven.constant_bound``
computes it exactly from each batch's teacher targets (the lowest loss any
predictor with one output per clip can reach, summed over the three terms) and
logs it as ``constant_bound``. The gate reads it, step by step. With
instance-normalised targets it sits between about -0.1 and -0.8, not -2.8.

Thresholds (docs/decisions.md 2026-12-25; measured on dataset v4):

- loss - bound below -0.3 and shuffle_gap above 0.3, from zero-based epoch 1.
  The instance-norm run had -0.50 / 0.56 at the end of epoch 0 and -1.05 / 1.24
  at the end of epoch 1. The old targets had +0.04 / 0.004: nothing learned.
- teacher_spread never under 0.018. Healthy runs go 0.028 -> 0.0226 and level
  off; the collapsed calibration run crossed 0.018 near step 460 and ended at
  0.013.
- loss - bound must not rise by more than 0.05 between the last two windows.
  The healthy run falls in every window, so any clear rise is a regression.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "vsr_ssl_kernel", Path(__file__).resolve().parents[1] / "kaggle" / "vsr-ssl-pretrain" / "kernel.py"
)
if _spec is None or _spec.loader is None:
    raise ImportError("cannot load the Kaggle kernel module for the gate constants")
_kernel = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_kernel)

# One source for the decision-log thresholds: the kernel's in-run stop rule.
MARGIN = _kernel.STOP_MARGIN
GAP = _kernel.STOP_GAP
SPREAD_MIN = _kernel.STOP_SPREAD
EPOCH = _kernel.STOP_EPOCH

WINDOW = 20  # logged rows, as in the kernel
TREND_RISE = 0.05
ENCODER_TENSORS = 604  # 12-block video encoder, measured by check_handoff.py
PARTS = ("frontend", "proj_encoder", "encoder")
COLUMNS = ("loss", "constant_bound", "shuffle_gap", "teacher_spread")


def read_rows(paths: list[Path]) -> list[dict]:
    """Logged training steps in step order; a resumed session replaces overlaps."""
    steps: dict[int, dict] = {}
    for path in paths:
        with open(path, newline="") as handle:
            reader = csv.DictReader(handle)
            missing = [c for c in (*COLUMNS, "epoch", "step") if c not in (reader.fieldnames or [])]
            if missing:
                raise ValueError(f"{path}: no column {', '.join(missing)}")
            for row in reader:
                if not row["loss"]:
                    continue  # learning-rate rows
                step = int(row["step"])
                steps[step] = {"step": step, "epoch": int(row["epoch"]),
                               **{c: float(row[c]) for c in COLUMNS}}
    return [steps[s] for s in sorted(steps)]


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def check_metrics(rows: list[dict]) -> dict:
    """The metric checks, each ``{"ok": bool, ...numbers}``."""
    if not rows:
        return {"finite": {"ok": False, "reason": "no logged training steps"}}
    bad = [r["step"] for r in rows if not all(math.isfinite(r[c]) for c in COLUMNS)]
    if bad:
        return {"finite": {"ok": False, "reason": "non-finite values", "first_step": bad[0]}}
    lmb = [r["loss"] - r["constant_bound"] for r in rows]
    tail = rows[-WINDOW:]
    final_lmb, final_gap = _mean(lmb[-WINDOW:]), _mean(r["shuffle_gap"] for r in tail)
    epoch = rows[-1]["epoch"]

    spread = [r["teacher_spread"] for r in rows]
    width = min(WINDOW, len(spread))
    rolling = [_mean(spread[i:i + width]) for i in range(len(spread) - width + 1)]

    size = max(WINDOW, len(rows) // 4)
    if len(rows) >= 2 * size:
        previous, last = _mean(lmb[-2 * size:-size]), _mean(lmb[-size:])
        trend = {"ok": last - previous <= TREND_RISE, "previous": previous, "last": last,
                 "window_rows": size, "max_rise": TREND_RISE}
    else:
        trend = {"ok": False, "reason": f"need {2 * size} logged rows, have {len(rows)}"}

    return {
        "finite": {"ok": True, "rows": len(rows), "last_step": rows[-1]["step"]},
        "reached_epoch": {"ok": epoch >= EPOCH, "epoch": epoch, "need": EPOCH},
        "bound": {"ok": final_lmb < MARGIN and final_gap > GAP,
                  "loss": _mean(r["loss"] for r in tail),
                  "constant_bound": _mean(r["constant_bound"] for r in tail),
                  "loss_minus_bound": final_lmb, "below": MARGIN,
                  "shuffle_gap": final_gap, "above": GAP},
        "spread": {"ok": min(rolling) >= SPREAD_MIN, "start": rolling[0], "min": min(rolling),
                   "end": rolling[-1], "floor": SPREAD_MIN},
        "trend": trend,
    }


def load_state(path: Path):
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    finite = {k: bool(torch.isfinite(v).all()) for k, v in state.items() if v.is_floating_point()}
    return list(state), [k for k, ok in finite.items() if not ok]


def check_encoder(path: Path, load=load_state) -> dict:
    if not path.is_file():
        return {"ok": False, "reason": f"{path} is missing"}
    try:
        keys, nonfinite = load(path)
    except ImportError:
        return {"ok": False, "reason": "torch is not installed; run the gate with the MPS venv python"}
    except Exception as exc:  # truncated or foreign file
        return {"ok": False, "reason": f"does not load: {type(exc).__name__}: {exc}"[:300]}
    foreign = [k for k in keys if k.split(".")[0] not in PARTS]
    absent = [p for p in PARTS if not any(k.startswith(p + ".") for k in keys)]
    with open(path, "rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"ok": len(keys) == ENCODER_TENSORS and not (foreign or absent or nonfinite),
            "tensors": len(keys), "expected": ENCODER_TENSORS, "foreign": len(foreign),
            "absent_parts": absent, "nonfinite": len(nonfinite), "sha256": digest}


def decide(checks: dict) -> tuple[str, str]:
    """(verdict, action). Actions: go, resume, refetch, adjust, abort."""
    failed = {name for name, check in checks.items() if not check["ok"]}
    if not failed:
        return "PASS", "go"
    early = not checks.get("reached_epoch", {"ok": True})["ok"]
    if "metrics" in failed:
        return "FAIL", "refetch"
    if "finite" in failed or "spread" in failed:
        return "FAIL", "abort"
    if failed == {"encoder"}:
        return "FAIL", "refetch"
    # Before epoch 1 the bound and trend are not due yet: run a little longer.
    if early and failed <= {"reached_epoch", "bound", "trend"}:
        return "FAIL", "resume"
    if "bound" in failed:
        return "FAIL", "abort"
    return "FAIL", "adjust"


def gate(metrics: list[Path], encoder: Path, load=load_state) -> dict:
    try:
        checks = check_metrics(read_rows(metrics))
    except (OSError, ValueError) as error:
        checks = {"metrics": {"ok": False, "reason": f"unreadable: {error}"}}
    checks["encoder"] = check_encoder(encoder, load)
    verdict, action = decide(checks)
    return {"verdict": verdict, "action": action, "checks": checks,
            "metrics": [str(p) for p in metrics], "encoder": str(encoder)}


def summary(result: dict) -> str:
    lines = [f"SSL stage gate: {result['verdict']} (action: {result['action']})"]
    for name, check in result["checks"].items():
        detail = ", ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in check.items() if k not in ("ok", "sha256")
        )
        lines.append(f"  [{'ok' if check['ok'] else 'FAIL'}] {name}: {detail}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metrics", type=Path, nargs="+", required=True, help="oldest session first")
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="also write the JSON here")
    args = parser.parse_args(argv)
    result = gate(args.metrics, args.encoder)
    text = json.dumps(result, indent=2)
    print(text)
    print(summary(result), file=sys.stderr)
    if args.out:
        args.out.write_text(text + "\n")
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
