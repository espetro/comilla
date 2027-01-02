#!/usr/bin/env python3
"""Export text-verified pseudo-labels from ``ssl_captions.py label`` output.

Why this exists
---------------
The caption labeler has two acceptance gates:

1. ``text_ok``: the Parakeet transcript agrees with the timed YouTube caption
   under the text checks (normalized match / mismatch threshold).
2. ``speaker_ok``: an AV mouth-envelope sync score clears a calibrated
   threshold.

On the 2027-01-02 run (10,720 clips) the sync calibration was unusable
(GRID held-out AUC 0.794, in-domain pool-swap AUC 0.673, both below the 0.80
floor). Empirically the per-clip sync score carries no information about
transcript correctness on these 96x96 in-the-wild crops: Pearson correlation
between sync and text mismatch is ~0.009, and score distributions are
identical for text-pass and text-fail clips. Requiring ``speaker_ok is True``
therefore rejected every clip (0 accepted) even though 8,038 clips passed the
text gate (26.7 h).

This exporter does **not** revive or relax the speaker gate. It writes a
separate, quarantined tier (``text_verified``, ``speaker_verified=false``,
``sync_gate_used=false``) containing only text-verified clips joined to their
pool media paths. Nothing in ``hours_en.py`` or the training manifests reads
these files; they are prepared as candidate Parakeet pseudo-labels for the
200 h training decision and must not be reported as fully accepted labels.

Safety / semantics
------------------
* Read-only with respect to ``clip-labels.jsonl`` and ``pool_manifest.jsonl``.
* Writes only its own two outputs, via tmp file + ``os.replace``.
* Stdlib only. Deterministic ordering (sorted by ``clip_id``), no timestamps in
  rows, so re-running on unchanged inputs yields byte-identical output.
* Pool hours are unaffected: exported clips already count as SSL pool hours.

Usage
-----
    python3 tools/vsr_data/export_text_labels.py \
        --pool /Volumes/sddhub/agents/comilla-datasets/comilla-ssl-pool
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from typing import Any, Iterable

DEFAULT_POOL = "/Volumes/sddhub/agents/comilla-datasets/comilla-ssl-pool"
LABELS_NAME = os.path.join("labels", "clip-labels.jsonl")
MANIFEST_NAME = "pool_manifest.jsonl"
OUT_NAME = os.path.join("labels", "pseudo-text-labels.jsonl")
SUMMARY_NAME = os.path.join("labels", "pseudo-text-summary.json")

# The AV sync gate was calibrated unusable on this run. Recorded here so every
# exported artifact is self-describing; the live value is also recomputed from
# the exported rows and written to the summary.
SYNC_GATE_NOTE = (
    "speaker/AV-sync gate not used: calibrate_sync returned usable=false "
    "(GRID AUC 0.794, pool-swap AUC 0.673 < 0.80 floor) and sync is "
    "uncorrelated with transcript mismatch on 96x96 crops (Pearson r~0.009). "
    "These rows are text-verified only, not speaker-verified."
)


def read_jsonl(path: str) -> Iterable[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"bad JSON in {path}:{line_no}: {exc}") from exc


def atomic_write_text(path: str, text: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def resolve_audio(video_rel: str, audio_hint: Any) -> tuple[str | None, bool]:
    """Return (audio path relative to pool root, exists).

    The manifest stores the video path relative to the pool root and an
    ``audio`` field that is the audio extension (``wav``/``flac``). The audio
    is a same-stem sibling of the video. Fall back to common extensions if the
    hint is missing or stale.
    """
    stem_rel = os.path.splitext(video_rel)[0]
    candidates: list[str] = []
    hint = str(audio_hint).strip().lower() if audio_hint else ""
    if hint:
        candidates.append(stem_rel + "." + hint)
    for ext in ("flac", "wav", "m4a", "aac"):
        candidate = stem_rel + "." + ext
        if candidate not in candidates:
            candidates.append(candidate)
    for rel in candidates:
        if os.path.exists(rel):
            return rel, True
    # Nothing present: report the hinted/default path so the gap is visible.
    fallback = candidates[0] if candidates else stem_rel + ".flac"
    return fallback, False


def pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    sxx = sum(v * v for v in dx)
    syy = sum(v * v for v in dy)
    if sxx <= 0 or syy <= 0:
        return None
    return sum(a * b for a, b in zip(dx, dy)) / math.sqrt(sxx * syy)


def quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_values[lo]
    frac = pos - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac


def build_manifest_index(manifest_path: str) -> tuple[dict[str, dict[str, Any]], int]:
    """clip_id -> manifest row. Duplicate clip ids keep the row whose video exists."""
    index: dict[str, dict[str, Any]] = {}
    duplicates = 0
    for row in read_jsonl(manifest_path):
        clip_id = row.get("clip_id")
        if not clip_id:
            continue
        if clip_id not in index:
            index[clip_id] = row
            continue
        duplicates += 1
        current = index[clip_id]
        new_video = row.get("video_path")
        old_video = current.get("video_path")
        if new_video and not (old_video and os.path.exists(old_video)) and os.path.exists(new_video):
            index[clip_id] = row
    return index, duplicates


def export(pool: str, fps: float) -> dict[str, Any]:
    pool = os.path.abspath(pool)
    labels_path = os.path.join(pool, LABELS_NAME)
    manifest_path = os.path.join(pool, MANIFEST_NAME)
    out_path = os.path.join(pool, OUT_NAME)
    summary_path = os.path.join(pool, SUMMARY_NAME)

    if not os.path.isfile(labels_path):
        raise FileNotFoundError(labels_path)
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(manifest_path)

    # Media paths in the manifest are relative to the pool root, so resolve
    # existence checks from there without changing the caller's cwd globally.
    previous_cwd = os.getcwd()
    os.chdir(pool)
    try:
        manifest_index, manifest_duplicates = build_manifest_index(MANIFEST_NAME)

        total_rows = 0
        text_ok_rows = 0
        empty_text_rows = 0
        accepted_true = 0
        excluded_unmatched = 0
        excluded_missing_video = 0
        excluded_missing_audio = 0
        selected: list[dict[str, Any]] = []
        unmatched: list[str] = []
        missing_video_sample: list[str] = []
        missing_audio_sample: list[str] = []

        for label in read_jsonl(LABELS_NAME):
            total_rows += 1
            text = (label.get("text") or "").strip()
            if label.get("text_ok") is not True:
                continue
            text_ok_rows += 1
            if not text:
                empty_text_rows += 1
                continue
            if label.get("accepted") is True:
                accepted_true += 1

            clip_id = label.get("clip_id")
            manifest_row = manifest_index.get(clip_id)
            if manifest_row is None:
                # No media path to train on: count it, do not emit a row.
                excluded_unmatched += 1
                if len(unmatched) < 20:
                    unmatched.append(clip_id)
                continue

            video_rel = manifest_row.get("video_path") or ""
            video_exists = bool(video_rel and os.path.exists(video_rel))
            if not video_exists:
                excluded_missing_video += 1
                if len(missing_video_sample) < 20:
                    missing_video_sample.append(clip_id)
                continue

            audio_rel, audio_exists = resolve_audio(video_rel, manifest_row.get("audio"))
            if not audio_exists:
                excluded_missing_audio += 1
                if len(missing_audio_sample) < 20:
                    missing_audio_sample.append(clip_id)
                continue

            frames = label.get("frames")
            if not isinstance(frames, (int, float)):
                frames = manifest_row.get("frames")
            frames = int(frames) if isinstance(frames, (int, float)) else 0

            section = label.get("section")
            section_start = section_end = None
            section_duration = None
            if isinstance(section, list) and len(section) == 2:
                try:
                    section_start = float(section[0])
                    section_end = float(section[1])
                    section_duration = max(0.0, section_end - section_start)
                except (TypeError, ValueError):
                    section_start = section_end = section_duration = None

            row = {
                "clip_id": clip_id,
                "video_id": label.get("video_id") or manifest_row.get("video_id"),
                "section": section,
                "section_start_sec": section_start,
                "section_end_sec": section_end,
                "section_duration_sec": section_duration,
                "frames": frames,
                "fps": fps,
                "duration_sec_frames": (frames / fps) if frames else None,
                "video_path": video_rel or None,
                "video_abs": os.path.join(pool, video_rel) if video_rel else None,
                "video_exists": video_exists,
                "audio_path": audio_rel,
                "audio_abs": os.path.join(pool, audio_rel) if audio_rel else None,
                "audio_exists": audio_exists,
                "text": text,
                "asr_text": label.get("asr_text"),
                "caption_text": label.get("caption_text"),
                "mismatch": label.get("mismatch"),
                "sync": label.get("sync"),
                "caption_kind": label.get("caption_kind"),
                "caption_sha256": label.get("caption_sha256"),
                "caption_track": label.get("caption_track"),
                "asr_model": label.get("asr_model"),
                "source_label_source": label.get("label_source"),
                "label_source": "asr+youtube-caption-textonly",
                "tier": "text_verified",
                "speaker_verified": False,
                "sync_gate_used": False,
                "sync_usable": False,
                "sync_gate_note": SYNC_GATE_NOTE,
            }
            selected.append(row)

        selected.sort(key=lambda r: (r.get("clip_id") or ""))

        # ---- aggregate stats over exported rows -------------------------
        durations = [r["duration_sec_frames"] for r in selected if r["duration_sec_frames"]]
        section_durations = [
            r["section_duration_sec"] for r in selected if r["section_duration_sec"] is not None
        ]
        mismatches = [
            float(r["mismatch"]) for r in selected if isinstance(r.get("mismatch"), (int, float))
        ]
        sync_pairs = [
            (float(r["sync"]), float(r["mismatch"]))
            for r in selected
            if isinstance(r.get("sync"), (int, float))
            and isinstance(r.get("mismatch"), (int, float))
        ]
        sync_values = [s for s, _ in sync_pairs]
        mismatch_for_sync = [m for _, m in sync_pairs]
        r_sync_mismatch = pearson(sync_values, mismatch_for_sync)

        caption_kind_counts: dict[str, int] = {}
        audio_ext_counts: dict[str, int] = {}
        for r in selected:
            kind = r.get("caption_kind") or "unknown"
            caption_kind_counts[kind] = caption_kind_counts.get(kind, 0) + 1
            if r.get("audio_path"):
                ext = os.path.splitext(r["audio_path"])[1].lstrip(".").lower() or "none"
            else:
                ext = "none"
            audio_ext_counts[ext] = audio_ext_counts.get(ext, 0) + 1

        total_frames = sum(int(r.get("frames") or 0) for r in selected)
        duration_hours_frames = total_frames / fps / 3600.0
        section_hours = sum(section_durations) / 3600.0

        def stats_block(values: list[float]) -> dict[str, float | int | None]:
            if not values:
                return {"count": 0, "mean": None, "median": None, "p95": None, "min": None, "max": None}
            ordered = sorted(values)
            return {
                "count": len(values),
                "mean": statistics.fmean(values),
                "median": statistics.median(values),
                "p95": quantile(ordered, 0.95),
                "min": ordered[0],
                "max": ordered[-1],
            }

        summary = {
            "artifact": "pseudo-text-labels",
            "tier": "text_verified",
            "quarantined": True,
            "consumed_by": (
                "nothing yet. Candidate Parakeet pseudo-labels for the 200h "
                "training decision; hours_en.py and training manifests do not "
                "read this file."
            ),
            "pool_root": pool,
            "labels_file": os.path.relpath(labels_path, pool),
            "manifest_file": os.path.relpath(manifest_path, pool),
            "outputs": {
                "labels": os.path.relpath(out_path, pool),
                "summary": os.path.relpath(summary_path, pool),
            },
            "fps": fps,
            "counts": {
                "label_rows_total": total_rows,
                "text_ok_rows": text_ok_rows,
                "empty_text_after_text_ok": empty_text_rows,
                "exported_rows": len(selected),
                "accepted_true_in_source": accepted_true,
                "excluded_unmatched_manifest": excluded_unmatched,
                "excluded_missing_video": excluded_missing_video,
                "excluded_missing_audio": excluded_missing_audio,
                "manifest_duplicate_clip_ids": manifest_duplicates,
            },
            "excluded_samples": {
                "unmatched": unmatched,
                "missing_video": missing_video_sample,
                "missing_audio": missing_audio_sample,
            },
            "hours": {
                "frames_total": total_frames,
                "duration_hours_frames": duration_hours_frames,
                "section_duration_hours": section_hours,
            },
            "caption_kind_counts": dict(sorted(caption_kind_counts.items())),
            "audio_ext_counts": dict(sorted(audio_ext_counts.items())),
            "mismatch_stats": stats_block(mismatches),
            "sync_stats": stats_block(sync_values),
            "sync_mismatch_pearson": r_sync_mismatch,
            "speaker_gate": {
                "sync_gate_used": False,
                "sync_usable": False,
                "speaker_verified": False,
                "source_accepted_rows": accepted_true,
                "note": SYNC_GATE_NOTE,
            },
            "row_schema": sorted(selected[0].keys()) if selected else [],
        }

        # ---- write atomically -------------------------------------------
        lines = [json.dumps(row, ensure_ascii=False) for row in selected]
        atomic_write_text(out_path, ("\n".join(lines) + "\n") if lines else "")
        atomic_write_text(
            summary_path,
            json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        )
        return summary
    finally:
        os.chdir(previous_cwd)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pool", default=DEFAULT_POOL, help="Pool root containing pool_manifest.jsonl and labels/")
    parser.add_argument("--fps", type=float, default=25.0, help="Frame rate used for frames->duration")
    args = parser.parse_args(argv)

    summary = export(args.pool, args.fps)
    c = summary["counts"]
    h = summary["hours"]
    print("export_text_labels")
    print(f"  pool:                 {summary['pool_root']}")
    print(f"  label rows:           {c['label_rows_total']}")
    print(f"  text_ok rows:         {c['text_ok_rows']}")
    print(f"  exported:             {c['exported_rows']}")
    print(f"  source accepted=true: {c['accepted_true_in_source']}")
    print(
        "  excluded no-join/no-video/no-audio: "
        f"{c['excluded_unmatched_manifest']} / "
        f"{c['excluded_missing_video']} / {c['excluded_missing_audio']}"
    )
    print(f"  hours (frames/{args.fps:g}): {h['duration_hours_frames']:.4f}")
    print(f"  hours (section span): {h['section_duration_hours']:.4f}")
    r = summary.get("sync_mismatch_pearson")
    print(f"  pearson(sync,mismatch): {r:.4f}" if isinstance(r, float) else "  pearson: n/a")
    print(f"  wrote {summary['outputs']['labels']}")
    print(f"  wrote {summary['outputs']['summary']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
