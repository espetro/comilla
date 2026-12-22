"""Prepare the measured VSR training-pilot job on HF Jobs.

This script does not submit anything by itself; it prints the exact
``hf jobs run`` command, its estimated cost ceiling, and the artifact
directory. Submission is a manual, user-confirmed step because it spends
money (AGENTS.md hard rule 3, docs/autonomy-policy.md).

The ``--submit`` flag is accepted so the refusal is explicit: the path
is unimplemented and always exits non-zero. Never pass secrets on the
command line; the printed command uses env-file / secret mounts.
"""

from __future__ import annotations

import argparse
import sys

# Public HF Jobs list prices, dollars per hour. Confirm on the pricing
# page before a real run; these are planning ceilings, not invoices.
TIERS = {
    "t4-small": 0.40,
    "l4x1": 0.80,
    "a10g-small": 1.00,
    "a100-large": 2.50,
}

PILOT_BUDGET_MINUTES = 60
DEFAULT_IMAGE = "pytorch/pytorch:2.9.0-cuda12.8-cudnn9-runtime"
DEFAULT_VOLUME = "espetro/comilla-artifacts:/run/artifacts"
ARTIFACT_MOUNT = "/run/artifacts/pilot"


def estimate(tier: str, timeout_minutes: int) -> float:
    return TIERS[tier] * timeout_minutes / 60


def build_command(tier: str, timeout_minutes: int, image: str, volume: str) -> str:
    return (
        "hf jobs run \\\n"
        f"    --flavor {tier}-gpu \\\n"
        f"    --timeout {timeout_minutes}m \\\n"
        f"    --volume {volume} \\\n"
        f"    {image} \\\n"
        f"    env PILOT_ARTIFACT_DIR={ARTIFACT_MOUNT} \\\n"
        "    python -m training.pilot --steps 100 --kill-resume-drill"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python ops/hf_jobs/submit.py",
        description="Print a priced hf jobs run command. Does not submit.",
    )
    parser.add_argument("--tier", choices=sorted(TIERS), default="a10g-small")
    parser.add_argument("--timeout-minutes", type=int, default=PILOT_BUDGET_MINUTES)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--volume", default=DEFAULT_VOLUME)
    parser.add_argument(
        "--submit",
        action="store_true",
        help="refused: paid submit is user-gated and unimplemented in this plumbing",
    )
    args = parser.parse_args(argv)

    if args.timeout_minutes <= 0:
        print("error: --timeout-minutes must be > 0", file=sys.stderr)
        return 1

    cost = estimate(args.tier, args.timeout_minutes)
    command = build_command(args.tier, args.timeout_minutes, args.image, args.volume)
    print(f"pilot tier: {args.tier}")
    print(f"timeout: {args.timeout_minutes} min")
    print(f"cost ceiling: ${cost:.2f} (plus storage egress)")
    print(f"artifact dir: {ARTIFACT_MOUNT}")
    print()
    print("command that would be submitted:")
    print(f"  {command}")
    print()
    if not args.submit:
        print("dry run only. Rerun with --submit after user confirmation.")
        return 0
    print(
        "submission path intentionally unimplemented; "
        "paid HF Jobs require explicit user confirmation "
        "(docs/autonomy-policy.md). Paste the command above yourself.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
