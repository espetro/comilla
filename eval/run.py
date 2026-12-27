#!/usr/bin/env python3
"""Comilla evaluation harness entry point.

Examples
--------
List the suites that ship with the repo::

    python3 eval/run.py list

Score one suite with the fixture backend (no model, no network)::

    python3 eval/run.py run --suite fixture-smoke --dry-run

Score one suite with the real backend and append a score record::

    python3 eval/run.py run --suite onnx-parity --results eval/results.jsonl

Every score record in ``eval/results.jsonl`` is written by this script.
Nothing else in the repository writes score records (AGENTS.md rule 1).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from comilla_eval.records import read_records  # noqa: E402
from comilla_eval.runner import BackendError, score_suite  # noqa: E402
from comilla_eval.suites import ManifestError, load_manifest  # noqa: E402

SUITES_DIR = HERE / "suites"
DEFAULT_RESULTS = HERE / "results.jsonl"


def _find_suite(name: str) -> Path:
    candidate = SUITES_DIR / f"{name}.json"
    if candidate.exists():
        return candidate
    for path in sorted(SUITES_DIR.glob("*.json")):
        try:
            if load_manifest(path).id == name:
                return path
        except ManifestError:
            continue
    raise ManifestError(f"no suite named {name!r} in {SUITES_DIR}")


def _print_run(result) -> None:
    suite = result.suite
    print(f"suite:      {suite.id} ({suite.kind}, provenance {suite.provenance_status})")
    print(f"metric:     {result.metric} {result.value:.4f} over {len(result.clips)} clip(s)")
    counts = result.counts
    print(
        f"errors:     S {counts.substitutions} D {counts.deletions} I {counts.insertions} "
        f"of {counts.reference_units} reference units"
    )
    print(f"normalization: {result.normalization}")
    print(f"model hash:   {result.model_hash}")
    print(f"dataset hash: {result.dataset_hash}")
    print(f"command:      {result.command}")
    if result.threshold is not None:
        limit = "max" if result.value <= result.threshold else "above max"
        print(f"threshold:    {result.threshold:.4f} ({limit})")
    extras = result.record or {}
    if extras.get("argmax_agreement") is not None:
        print(f"argmax:       {extras['argmax_agreement']:.4f} over {extras.get('argmax_clips', 0)} clip(s)")
    if extras.get("window_latency_ms"):
        print(f"onnx windows: {extras['window_latency_ms']}")
    if extras.get("decode_ms_mean") is not None:
        print(f"decode ms:    mean {extras['decode_ms_mean']}  max {extras.get('decode_ms_max')}")
    if extras.get("compare_window_latency_ms"):
        print(f"mlx windows:  {extras['compare_window_latency_ms']}")
    if extras.get("window_latency_thresholds"):
        for key, check in extras["window_latency_thresholds"].items():
            print(
                f"latency {key}: observed {check['observed_ms']} ms "
                f"vs bound {check['bound_ms']} ms"
            )
    if extras.get("greedy_wer_delta") is not None:
        print(
            f"greedy WER:   onnx {extras.get('greedy_wer')}  mlx {extras.get('compare_greedy_wer')}  "
            f"delta {extras['greedy_wer_delta']}"
        )
    print(f"verdict:      {result.verdict}")
    for failure in result.failures:
        print(f"failure:      {failure}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eval/run.py", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list the suite manifests")

    p_run = sub.add_parser("run", help="score a suite")
    p_run.add_argument("--suite", required=True, help="suite id or path to a manifest")
    p_run.add_argument("--results", default=str(DEFAULT_RESULTS), help="score record file")
    p_run.add_argument(
        "--dry-run",
        action="store_true",
        help="score without writing a record (fixture backend only, no model download)",
    )
    p_run.add_argument("--limit", type=int, default=None, help="score only the first N clips")
    p_run.add_argument("--json", action="store_true", help="print the summary as JSON")
    p_run.add_argument(
        "--per-clip",
        action="store_true",
        help="print one line per clip with its reference, hypothesis and error rate",
    )

    p_show = sub.add_parser("show", help="show a suite manifest")
    p_show.add_argument("--suite", required=True)

    p_records = sub.add_parser("records", help="print recorded score rows")
    p_records.add_argument("--results", default=str(DEFAULT_RESULTS))
    p_records.add_argument("--suite", default=None, help="filter by suite id")

    args = parser.parse_args(argv)

    if args.command == "list":
        for path in sorted(SUITES_DIR.glob("*.json")):
            suite = load_manifest(path)
            print(f"{suite.id:24} {suite.kind:18} {suite.provenance_status:14} {suite.title}")
        return 0

    if args.command == "show":
        path = Path(args.suite)
        if not path.exists():
            path = _find_suite(args.suite)
        suite = load_manifest(path)
        print(json.dumps(json.loads(suite.path.read_text(encoding="utf-8")), indent=2))
        return 0

    if args.command == "records":
        rows = read_records(Path(args.results))
        for row in rows:
            if args.suite and row.get("suite_id") != args.suite:
                continue
            print(json.dumps(row, sort_keys=True))
        return 0

    if args.command == "run":
        path = Path(args.suite)
        if not path.exists():
            path = _find_suite(args.suite)
        suite = load_manifest(path)
        if args.dry_run and suite.backend.kind != "fixture":
            print(
                "error: --dry-run needs a suite with a fixture backend; "
                f"suite {suite.id!r} uses a {suite.backend.kind} backend",
                file=sys.stderr,
            )
            return 2
        try:
            result = score_suite(
                suite,
                results_path=Path(args.results),
                dry_run=args.dry_run,
                limit=args.limit,
            )
        except (BackendError, ManifestError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        if args.json:
            print(
                json.dumps(
                    {
                        "suite_id": result.suite.id,
                        "metric": result.metric,
                        "value": result.value,
                        "verdict": result.verdict,
                        "threshold": result.threshold,
                        "model_hash": result.model_hash,
                        "dataset_hash": result.dataset_hash,
                        "normalization": result.normalization,
                        "clips": len(result.clips),
                    },
                    sort_keys=True,
                )
            )
        else:
            _print_run(result)
        if args.per_clip:
            for clip in result.clips:
                print(
                    f"  {clip.clip_id}: {clip.metric} {clip.value:.4f} "
                    f"ref={clip.reference!r} hyp={clip.hypothesis!r}"
                )
        return 0 if result.verdict in ("pass", "informational") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
