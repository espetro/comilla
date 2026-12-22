"""Running a suite: backend invocation, scoring, records and gate verdict.

The harness never loads a model itself. It runs a backend process per clip
and reads the hypothesis from its standard output. That keeps the harness
free of torch/onnx and means the thing being scored is the shipped binary,
not a Python re-implementation of it.

Backend contract (kind ``command``)
-----------------------------------
``command`` is the executable, ``args`` the argument list. The token
``{clip}`` in either is replaced by the clip path. The backend must print
one line of hypothesis text on stdout (extra lines are ignored, the last
non-empty line wins) and exit 0. Non-zero exit or empty output is a
backend failure for that clip and fails the run.

Backend contract (kind ``fixture``)
----------------------------------
Reads hypotheses from a JSONL file (``hypotheses`` in the manifest) instead
of running anything. This is what makes ``--dry-run`` possible with no model
download and no network.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .metrics import ErrorCounts, aggregate, error_rate, metric_name
from .normalization import NORMALIZATION_VERSION
from .records import append_record as append_record_impl
from .records import read_records as read_records_impl
from .suites import Suite, dataset_hash, load_reference_rows, sha256_file

CLIP_SUFFIXES = (".mp4", ".mov", ".webm", ".mkv", ".avi")


class BackendError(RuntimeError):
    """The backend failed on a clip."""


@dataclass(frozen=True)
class ClipResult:
    clip_id: str
    path: Path
    reference: str
    hypothesis: str
    metric: str
    value: float
    counts: ErrorCounts
    latency_ms: float


@dataclass(frozen=True)
class RunResult:
    suite: Suite
    clips: list[ClipResult]
    metric: str
    value: float
    counts: ErrorCounts
    model_hash: str
    dataset_hash: str
    command: str
    normalization: str
    verdict: str
    threshold: float | None
    failures: list[str]


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clip_id(path: Path) -> str:
    return path.stem


def find_clips(clips_dir: Path) -> list[Path]:
    if not clips_dir.exists():
        raise BackendError(f"clips directory not found: {clips_dir}")
    clips = [
        p
        for p in sorted(clips_dir.iterdir())
        if p.is_file() and p.suffix.lower() in CLIP_SUFFIXES
    ]
    if not clips:
        raise BackendError(f"no clips in {clips_dir}")
    return clips


def _load_fixture_hypotheses(suite: Suite, backend) -> dict[str, str]:
    path = suite.path.parent / (backend.hypotheses or "")
    if not path.exists():
        raise BackendError(f"fixture hypotheses file not found: {path}")
    rows: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        row = json.loads(line)
        rows[str(row["id"])] = str(row["text"])
    return rows


def run_backend(backend, suite: Suite, clip: Path) -> tuple[str, float]:
    """Return ``(hypothesis, latency_ms)`` for one clip.

    ``backend`` is a :class:`comilla_eval.suites.Backend`; ``suite`` supplies
    the fixture hypothesis file for fixture backends.
    """
    if backend.kind == "fixture":
        rows = _load_fixture_hypotheses(suite, backend)
        clip_id = _clip_id(clip)
        if clip_id not in rows:
            raise BackendError(f"no fixture hypothesis for clip {clip_id!r}")
        return rows[clip_id], 0.0

    command = list(backend.command)
    args = []
    for a in backend.args:
        a = a.replace("{clip}", str(clip))
        if "{model}" in a:
            a = a.replace("{model}", _model_path(backend, suite))
        args.append(a)
    argv = command + args
    env = dict(os.environ)
    env.update(backend.env)
    started = dt.datetime.now(dt.timezone.utc)
    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
    except OSError as exc:
        raise BackendError(f"could not start backend {argv[0]!r}: {exc}") from exc
    elapsed = (dt.datetime.now(dt.timezone.utc) - started).total_seconds() * 1000.0
    if completed.returncode != 0:
        raise BackendError(
            f"backend {argv[0]!r} exited {completed.returncode} on {clip.name}: "
            f"{completed.stderr.strip()[:400]}"
        )
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        raise BackendError(f"backend {argv[0]!r} produced no hypothesis for {clip.name}")
    return lines[-1], elapsed


def _resolved_command(suite: Suite, backend) -> str:
    """The backend invocation with every placeholder resolved except {clip}.

    The clip path varies per clip, so it stays as the placeholder. The model
    path is fixed for the run and gets resolved here, so the recorded command
    is the one that was actually run.
    """
    if backend.kind == "fixture":
        return f"fixture:{backend.hypotheses}"
    parts = [str(part) for part in backend.command]
    for arg in backend.args:
        if "{model}" in arg:
            try:
                arg = arg.replace("{model}", _model_path(backend, suite))
            except BackendError:
                pass
        parts.append(arg)
    return " ".join(parts)


def _model_path(backend, suite: Suite) -> str:
    """Resolve the ``{model}`` placeholder for a backend argument.

    The path is resolved relative to the manifest directory, so a manifest
    can name its model next to itself.
    """
    declared = backend.env.get("COMILLA_EVAL_MODEL_PATH")
    if not declared:
        raise BackendError(
            "backend arguments use {model} but COMILLA_EVAL_MODEL_PATH is not set in the manifest"
        )
    path = Path(declared)
    if not path.is_absolute():
        path = suite.path.parent / path
    return str(path)


def _model_hash(backend, suite: Suite) -> str:
    """Fingerprint the thing being scored.

    For a command backend this is the sha256 of the model file the backend
    was pointed at, if the manifest names one. Otherwise the fingerprint is
    the backend command itself, so two different backends never share a hash.
    """
    declared = backend.env.get("COMILLA_EVAL_MODEL_PATH")
    if declared:
        path = Path(declared)
        if not path.is_absolute():
            path = suite.path.parent / path
        if path.exists():
            return sha256_file(path)
        return f"missing:{declared}"
    return "backend:" + backend.describe()


def score_suite(
    suite: Suite,
    *,
    results_path: Path,
    dry_run: bool = False,
    limit: int | None = None,
) -> RunResult:
    """Run one suite and append a score record to ``results_path``."""
    references = load_reference_rows(suite.references)
    clips = find_clips(suite.clips_dir)
    if limit:
        clips = clips[:limit]

    missing = [c.stem for c in clips if c.stem not in references]
    if missing:
        raise BackendError(
            f"suite {suite.id!r}: {len(missing)} clip(s) have no reference row: "
            f"{', '.join(missing[:5])}"
        )

    version = suite.normalization or NORMALIZATION_VERSION
    base_metric = suite.metric or metric_name(suite.lang)

    results: list[ClipResult] = []
    failures: list[str] = []
    for clip in clips:
        clip_id = _clip_id(clip)
        try:
            hypothesis, latency = run_backend(suite.backend, suite, clip)
        except BackendError as exc:
            failures.append(str(exc))
            continue
        pair_metric, value, counts = error_rate(
            references[clip_id], hypothesis, suite.lang, version
        )
        results.append(
            ClipResult(
                clip_id=clip_id,
                path=clip,
                reference=references[clip_id],
                hypothesis=hypothesis,
                metric=pair_metric,
                value=value,
                counts=counts,
                latency_ms=latency,
            )
        )

    if not results:
        raise BackendError(
            f"suite {suite.id!r}: no clip produced a hypothesis. " + "; ".join(failures[:3])
        )

    counts = aggregate([r.counts for r in results])
    value = counts.rate

    # Parity mode: the suite also names a reference backend. The metric is the
    # error-rate difference between the candidate backend and the reference
    # one, so the gate asks "is the candidate as good as the reference".
    compare_counts: ErrorCounts | None = None
    compare_value: float | None = None
    if suite.compare is not None:
        compare_results: list[ClipResult] = []
        for clip in clips:
            clip_id = _clip_id(clip)
            try:
                hypothesis, _latency = run_backend(suite.compare, suite, clip)
            except BackendError as exc:
                failures.append(str(exc))
                continue
            _m, _v, counts_one = error_rate(
                references[clip_id], hypothesis, suite.lang, version
            )
            compare_results.append(
                ClipResult(
                    clip_id=clip_id,
                    path=clip,
                    reference=references[clip_id],
                    hypothesis=hypothesis,
                    metric=base_metric,
                    value=counts_one.rate,
                    counts=counts_one,
                    latency_ms=0.0,
                )
            )
        if not compare_results:
            raise BackendError(
                f"suite {suite.id!r}: the comparison backend produced no hypothesis. "
                + "; ".join(failures[:3])
            )
        compare_counts = aggregate([r.counts for r in compare_results])
        compare_value = compare_counts.rate
        value = value - compare_value

    metric = f"{base_metric}_delta" if suite.compare is not None else base_metric

    threshold = None
    verdict = "informational"
    if suite.thresholds:
        key = f"max_{metric}"
        if key in suite.thresholds:
            threshold = suite.thresholds[key]
            verdict = "pass" if value <= threshold else "fail"
        elif f"min_{metric}" in suite.thresholds:
            threshold = suite.thresholds[f"min_{metric}"]
            verdict = "pass" if value >= threshold else "fail"
    if failures:
        verdict = "fail"

    dhash = dataset_hash([r.path for r in results], suite.references)
    mhash = _model_hash(suite.backend, suite)
    command = _resolved_command(suite, suite.backend)
    compare_command = _resolved_command(suite, suite.compare) if suite.compare else ""

    record = {
        "suite_id": suite.id,
        "model_hash": mhash,
        "dataset_hash": dhash,
        "metric": metric,
        "value": round(value, 6),
        "ts": _now(),
        "command": command,
        "normalization": version,
        "suite_kind": suite.kind,
        "provenance": suite.provenance_status,
        "clips_scored": len(results),
        "clips_failed": len(failures),
        "reference_units": counts.reference_units,
        "substitutions": counts.substitutions,
        "deletions": counts.deletions,
        "insertions": counts.insertions,
        "threshold": threshold,
        "verdict": verdict,
        "dry_run": bool(dry_run),
    }
    latencies = [r.latency_ms for r in results if r.latency_ms > 0.0]
    if latencies:
        record["latency_ms_mean"] = round(sum(latencies) / len(latencies), 3)
        record["latency_ms_max"] = round(max(latencies), 3)
    if compare_counts is not None:
        record["compare_command"] = compare_command
        record["compare_model_hash"] = _model_hash(suite.compare, suite)
        record["compare_value"] = round(compare_value or 0.0, 6)
        record["compare_reference_units"] = compare_counts.reference_units

    if not dry_run:
        append_record(results_path, record)

    return RunResult(
        suite=suite,
        clips=results,
        metric=metric,
        value=value,
        counts=counts,
        model_hash=mhash,
        dataset_hash=dhash,
        command=command,
        normalization=version,
        verdict=verdict,
        threshold=threshold,
        failures=failures,
    )


def append_record(results_path: Path, record: dict) -> None:
    """Append one score record. Delegates to :mod:`comilla_eval.records`."""
    append_record_impl(results_path, record)


def read_records(results_path: Path) -> list[dict]:
    return read_records_impl(results_path)
