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
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .metrics import ErrorCounts, aggregate, error_rate, metric_name
from .normalization import NORMALIZATION_VERSION
from .records import append_record as append_record_impl
from .records import read_records as read_records_impl
from .suites import Suite, dataset_hash, load_reference_rows, sha256_file

CLIP_SUFFIXES = (".mp4", ".mov", ".webm", ".mkv", ".avi", ".gray")
EVAL_SIDECAR_PREFIX = "COMILLA_EVAL "
WINDOW_LENGTHS = ("37", "73", "151")
# Opt-in latency bounds in a suite's ``thresholds``: ``max_window_latency_ms_37``
# caps the candidate backend's mean window latency at T=37, and
# ``max_compare_window_latency_ms_73`` caps the compare backend's. Without a
# ``_<T>`` suffix the bound applies to every window length the backend
# reported. Latency is machine-dependent, so these are per-suite opt-ins.
WINDOW_LATENCY_THRESHOLD = re.compile(
    r"^max_(compare_)?window_latency_ms(?:_(37|73|151))?$"
)


class BackendError(RuntimeError):
    """The backend failed on a clip."""


@dataclass(frozen=True)
class Sidecar:
    """Optional extras a command backend may report on stderr.

    One line starting with ``COMILLA_EVAL `` then a JSON object. Used by the
    M1.4 parity gate for argmax agreement and per-window encode latency.
    """

    argmax: tuple[int, ...] | None = None
    encode_ms: float | None = None
    decode_ms: float | None = None
    window_latency_ms: dict[str, float] | None = None
    greedy_text: str | None = None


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
    sidecar: Sidecar = Sidecar()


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
    record: dict | None = None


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


def parse_sidecar(stderr: str) -> Sidecar:
    """Read the last ``COMILLA_EVAL`` JSON line from a backend's stderr."""
    payload = None
    for line in stderr.splitlines():
        stripped = line.strip()
        if stripped.startswith(EVAL_SIDECAR_PREFIX):
            payload = stripped[len(EVAL_SIDECAR_PREFIX) :]
    if payload is None:
        return Sidecar()
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise BackendError(f"COMILLA_EVAL sidecar is not JSON: {exc}") from exc
    argmax = data.get("argmax")
    windows = data.get("window_latency_ms")
    return Sidecar(
        argmax=tuple(int(x) for x in argmax) if isinstance(argmax, list) else None,
        encode_ms=float(data["encode_ms"]) if "encode_ms" in data else None,
        decode_ms=float(data["decode_ms"]) if "decode_ms" in data else None,
        window_latency_ms=(
            {str(k): float(v) for k, v in windows.items()}
            if isinstance(windows, dict)
            else None
        ),
        greedy_text=str(data["greedy_text"]) if "greedy_text" in data else None,
    )


def argmax_agreement(candidate: tuple[int, ...] | None, reference: tuple[int, ...] | None) -> float | None:
    """Fraction of frames whose CTC argmax matches. None if either side is missing."""
    if candidate is None or reference is None:
        return None
    if not candidate or len(candidate) != len(reference):
        return None
    return sum(a == b for a, b in zip(candidate, reference)) / len(candidate)


def _check_window_latency_thresholds(
    suite: Suite, record: dict
) -> tuple[dict[str, dict], list[str]]:
    """Evaluate opt-in ``max_(compare_)?window_latency_ms[_<T>]`` thresholds.

    Returns ``(evaluated, failures)``. ``evaluated`` maps each checked bound to
    the observed mean so the record shows what the gate saw. A declared bound
    whose window length the backend never reported is a failure: the suite
    asked for a check the run could not perform.
    """
    evaluated: dict[str, dict] = {}
    failures: list[str] = []
    for key, bound in suite.thresholds.items():
        match = WINDOW_LATENCY_THRESHOLD.match(key)
        if not match:
            continue
        compare_side = match.group(1) is not None
        only_length = match.group(2)
        observed = record.get(
            "compare_window_latency_ms" if compare_side else "window_latency_ms"
        )
        side = "compare backend " if compare_side else "backend "
        if observed is None:
            failures.append(f"{side}window latency was not reported for {key}")
            continue
        lengths = [only_length] if only_length else list(observed)
        for length in lengths:
            got = observed.get(length)
            if got is None:
                failures.append(
                    f"{side}window latency T={length} was not reported for {key}"
                )
                continue
            evaluated[f"{key}@T{length}"] = {
                "bound_ms": bound,
                "observed_ms": got,
            }
            if got > bound:
                failures.append(
                    f"{side}mean window latency T={length} is {got:.1f} ms, "
                    f"above {key} {bound:.1f} ms"
                )
    return evaluated, failures


def run_backend(backend, suite: Suite, clip: Path) -> tuple[str, float, Sidecar]:
    """Return ``(hypothesis, latency_ms, sidecar)`` for one clip.

    ``backend`` is a :class:`comilla_eval.suites.Backend`; ``suite`` supplies
    the fixture hypothesis file for fixture backends. An empty stdout is a
    valid empty hypothesis (noise clips, failed recognition). A non-zero exit
    is still a failure.
    """
    if backend.kind == "fixture":
        rows = _load_fixture_hypotheses(suite, backend)
        clip_id = _clip_id(clip)
        if clip_id not in rows:
            raise BackendError(f"no fixture hypothesis for clip {clip_id!r}")
        return rows[clip_id], 0.0, Sidecar()

    command = [
        _resolve_executable(_expand_token(part, backend, suite, clip), suite)
        for part in backend.command
    ]
    args = [
        _resolve_executable(_expand_token(a, backend, suite, clip), suite)
        for a in backend.args
    ]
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
    sidecar = parse_sidecar(completed.stderr)
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    hypothesis = lines[-1] if lines else ""
    return hypothesis, elapsed, sidecar


def _resolved_command(suite: Suite, backend) -> str:
    """The backend invocation with every placeholder resolved except {clip}.

    The clip path varies per clip, so it stays as the placeholder. The model
    path is fixed for the run and gets resolved here, so the recorded command
    is the one that was actually run.
    """
    if backend.kind == "fixture":
        return f"fixture:{backend.hypotheses}"
    parts = []
    for part in list(backend.command) + list(backend.args):
        try:
            part = _expand_token(part, backend, suite)
        except BackendError:
            pass
        parts.append(part)
    if parts:
        parts[0] = _resolve_executable(parts[0], suite)
    return " ".join(parts)


def _expand_token(token: str, backend, suite: Suite, clip: Path | None = None) -> str:
    """Replace {clip}, {model} and {tokens} in a command or argument."""
    if clip is not None:
        token = token.replace("{clip}", str(clip))
    if "{model}" in token:
        token = token.replace("{model}", _env_path(backend, suite, "COMILLA_EVAL_MODEL_PATH"))
    if "{tokens}" in token:
        token = token.replace("{tokens}", _env_path(backend, suite, "COMILLA_EVAL_TOKENS_PATH"))
    return os.path.expandvars(token)


def _resolve_executable(exe: str, suite: Suite) -> str:
    """Resolve a relative backend binary against the repository root."""
    path = Path(exe)
    if path.is_absolute():
        return exe
    repo = suite.path.resolve().parent.parent.parent
    for candidate in (repo / exe, Path.cwd() / exe):
        if candidate.exists():
            return str(candidate)
    return exe


def _env_path(backend, suite: Suite, key: str) -> str:
    declared = backend.env.get(key)
    if not declared:
        raise BackendError(
            f"backend arguments use a path placeholder but {key} is not set in the manifest"
        )
    path = Path(declared)
    if not path.is_absolute():
        path = suite.path.parent / path
    return str(path)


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
            hypothesis, latency, sidecar = run_backend(suite.backend, suite, clip)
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
                sidecar=sidecar,
            )
        )

    if not results:
        raise BackendError(
            f"suite {suite.id!r}: no clip produced a hypothesis. " + "; ".join(failures[:3])
        )

    scored = [r for r in results if r.counts.reference_units > 0]
    counts = aggregate([r.counts for r in scored]) if scored else aggregate([r.counts for r in results])
    value = counts.rate

    # Parity mode: the suite also names a reference backend. The metric is the
    # error-rate difference between the candidate backend and the reference
    # one, so the gate asks "is the candidate as good as the reference".
    compare_counts: ErrorCounts | None = None
    compare_value: float | None = None
    compare_results: list[ClipResult] = []
    if suite.compare is not None:
        for clip in clips:
            clip_id = _clip_id(clip)
            try:
                hypothesis, latency, sidecar = run_backend(suite.compare, suite, clip)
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
                    latency_ms=latency,
                    sidecar=sidecar,
                )
            )
        if not compare_results:
            raise BackendError(
                f"suite {suite.id!r}: the comparison backend produced no hypothesis. "
                + "; ".join(failures[:3])
            )
        compare_scored = [r for r in compare_results if r.counts.reference_units > 0]
        compare_counts = aggregate(
            [r.counts for r in compare_scored] if compare_scored else [r.counts for r in compare_results]
        )
        compare_value = compare_counts.rate
        value = value - compare_value

        by_id = {r.clip_id: r for r in compare_results}
        for candidate in results:
            reference_clip = by_id.get(candidate.clip_id)
            if reference_clip is None:
                continue
            if reference_clip.hypothesis.strip() and not candidate.hypothesis.strip():
                failures.append(
                    f"{candidate.clip_id}: candidate hypothesis is empty where the "
                    "reference runtime produced text"
                )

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
    encode_times = [r.sidecar.encode_ms for r in results if r.sidecar.encode_ms is not None]
    if encode_times:
        record["encode_ms_mean"] = round(sum(encode_times) / len(encode_times), 3)
        record["encode_ms_max"] = round(max(encode_times), 3)
    decode_times = [r.sidecar.decode_ms for r in results if r.sidecar.decode_ms is not None]
    if decode_times:
        record["decode_ms_mean"] = round(sum(decode_times) / len(decode_times), 3)
        record["decode_ms_max"] = round(max(decode_times), 3)
    window_means: dict[str, float] = {}
    for length in WINDOW_LENGTHS:
        samples = [
            r.sidecar.window_latency_ms[length]
            for r in results
            if r.sidecar.window_latency_ms and length in r.sidecar.window_latency_ms
        ]
        if samples:
            window_means[length] = round(sum(samples) / len(samples), 3)
    if window_means:
        record["window_latency_ms"] = window_means
    if compare_counts is not None:
        record["compare_command"] = compare_command
        record["compare_model_hash"] = _model_hash(suite.compare, suite)
        record["compare_value"] = round(compare_value or 0.0, 6)
        record["compare_reference_units"] = compare_counts.reference_units
        compare_windows: dict[str, float] = {}
        for length in WINDOW_LENGTHS:
            samples = [
                r.sidecar.window_latency_ms[length]
                for r in compare_results
                if r.sidecar.window_latency_ms and length in r.sidecar.window_latency_ms
            ]
            if samples:
                compare_windows[length] = round(sum(samples) / len(samples), 3)
        if compare_windows:
            record["compare_window_latency_ms"] = compare_windows
        agreements = []
        length_mismatches = []
        by_id = {r.clip_id: r for r in compare_results}
        for candidate in results:
            reference_clip = by_id.get(candidate.clip_id)
            if reference_clip is None:
                continue
            left, right = candidate.sidecar.argmax, reference_clip.sidecar.argmax
            if left is None or right is None:
                continue
            if len(left) != len(right):
                length_mismatches.append(candidate.clip_id)
                continue
            match = argmax_agreement(left, right)
            if match is not None:
                agreements.append(match)
        if length_mismatches:
            failures.append(
                "argmax length mismatch on " + ", ".join(length_mismatches)
            )
        if agreements:
            record["argmax_agreement"] = round(sum(agreements) / len(agreements), 6)
            record["argmax_clips"] = len(agreements)
        greedy_pairs = []
        for candidate in results:
            reference_clip = by_id.get(candidate.clip_id)
            if (
                reference_clip is None
                or candidate.sidecar.greedy_text is None
                or reference_clip.sidecar.greedy_text is None
                or candidate.counts.reference_units == 0
            ):
                continue
            greedy_pairs.append((candidate, reference_clip))
        if greedy_pairs:
            cand_g = aggregate(
                [
                    error_rate(c.reference, c.sidecar.greedy_text or "", suite.lang, version)[2]
                    for c, _ in greedy_pairs
                ]
            )
            ref_g = aggregate(
                [
                    error_rate(c.reference, r.sidecar.greedy_text or "", suite.lang, version)[2]
                    for c, r in greedy_pairs
                ]
            )
            record["greedy_wer"] = round(cand_g.rate, 6)
            record["compare_greedy_wer"] = round(ref_g.rate, 6)
            record["greedy_wer_delta"] = round(cand_g.rate - ref_g.rate, 6)

    if suite.thresholds:
        extra_fail = []
        if "min_argmax_agreement" in suite.thresholds:
            got = record.get("argmax_agreement")
            need = suite.thresholds["min_argmax_agreement"]
            record["argmax_agreement_threshold"] = need
            if got is None:
                extra_fail.append("argmax agreement was not reported")
            elif got < need:
                extra_fail.append(
                    f"argmax agreement {got:.4f} is below min_argmax_agreement {need:.4f}"
                )
        for item in extra_fail:
            failures.append(item)
            if verdict != "fail":
                verdict = "fail"
        latency_evaluated, latency_failures = _check_window_latency_thresholds(
            suite, record
        )
        if latency_evaluated:
            record["window_latency_thresholds"] = latency_evaluated
            if verdict == "informational" and not latency_failures:
                verdict = "pass"
        for item in latency_failures:
            failures.append(item)
            if verdict != "fail":
                verdict = "fail"
    if failures:
        verdict = "fail"
    record["verdict"] = verdict
    record["clips_failed"] = len(failures)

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
        record=record,
    )


def append_record(results_path: Path, record: dict) -> None:
    """Append one score record. Delegates to :mod:`comilla_eval.records`."""
    append_record_impl(results_path, record)


def read_records(results_path: Path) -> list[dict]:
    return read_records_impl(results_path)
