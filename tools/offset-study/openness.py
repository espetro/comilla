# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy>=2,<3"]
# ///
"""Compare Vision vs MediaPipe mouth-openness traces for utterance segmentation.

    uv run tools/offset-study/openness.py ROOT ALIGN_ROOT

ROOT contains one subdirectory per clip, each with mediapipe/trace.csv
(capture-landmarks, 25 fps) and vision/crop_times.csv (vision-study, source
frames). ALIGN_ROOT is the GRID align tree:
ALIGN_ROOT/{speaker}/align/{utt}.align.

Prints speech vs silence percentiles of raw openness and of the six-frame
spread the segmenter uses (sorted[4] - sorted[1]). START=0.043, SUSTAIN=0.030.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

STEP = 0.04
MAX_GAP = 0.32
START = 0.043
SUSTAIN = 0.030
# GRID align units: 1000 ticks per frame at 25 fps (matches 3 s clips ending near 74500).
ALIGN_HZ = 25000.0


def resample_openness(frames: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Same nearest-slot rule as crates/capture/src/resample.rs."""
    out: list[tuple[float, float]] = []
    previous = None
    nxt = 0.0
    for t, value in frames:
        if previous is not None and t > previous[0] and t - previous[0] < MAX_GAP:
            last, prev_value = previous
            while nxt <= t + 0.0001:
                pick = prev_value if nxt - last < t - nxt else value
                out.append((nxt, pick))
                nxt += STEP
        else:
            out.append((t, value))
            nxt = t + STEP
        previous = (t, value)
    return out


def read_trace(path: Path) -> list[tuple[float, float]]:
    rows = []
    with path.open() as f:
        for row in csv.DictReader(f):
            rows.append((float(row["timestamp"]), float(row["openness"])))
    return rows


def spread(values: list[float]) -> np.ndarray:
    """Per-frame gaps[4]-gaps[1] over the last six samples, matching Recording.swift."""
    out = np.full(len(values), np.nan)
    for i in range(5, len(values)):
        window = sorted(values[i - 5 : i + 1])
        out[i] = window[4] - window[1]
    return out


def parse_align(path: Path) -> list[tuple[float, float, str]]:
    intervals = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        start, end, word = float(parts[0]) / ALIGN_HZ, float(parts[1]) / ALIGN_HZ, parts[2]
        intervals.append((start, end, word))
    return intervals


def is_speech(t: float, intervals: list[tuple[float, float, str]]) -> bool:
    for start, end, word in intervals:
        if start <= t < end:
            return word not in ("sil", "sp")
    return False


def percentiles(a: np.ndarray) -> dict[str, float]:
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {k: float("nan") for k in ("n", "mean", "p10", "p50", "p90", "p95")}
    return {
        "n": float(a.size),
        "mean": float(a.mean()),
        "p10": float(np.percentile(a, 10)),
        "p50": float(np.percentile(a, 50)),
        "p90": float(np.percentile(a, 90)),
        "p95": float(np.percentile(a, 95)),
    }


def fmt(s: dict[str, float]) -> str:
    if not np.isfinite(s["n"]) or s["n"] == 0:
        return "n=0"
    return (
        f"n={int(s['n'])} mean={s['mean']:.4f} p10={s['p10']:.4f} "
        f"p50={s['p50']:.4f} p90={s['p90']:.4f} p95={s['p95']:.4f}"
    )


def load_clip(clip_dir: Path) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    mp = read_trace(clip_dir / "mediapipe" / "trace.csv")
    vision_src = read_trace(clip_dir / "vision" / "crop_times.csv")
    vision = resample_openness(vision_src)
    return mp, vision


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: openness.py ROOT ALIGN_ROOT", file=sys.stderr)
        return 2
    root = Path(sys.argv[1])
    align_root = Path(sys.argv[2])
    clips = sorted(p for p in root.iterdir() if p.is_dir() and (p / "mediapipe" / "trace.csv").exists())
    if not clips:
        print(f"no clip dirs under {root}", file=sys.stderr)
        return 1

    buckets: dict[str, dict[str, list[float]]] = {
        "mp": {"speech_open": [], "sil_open": [], "speech_spread": [], "sil_spread": []},
        "vis": {"speech_open": [], "sil_open": [], "speech_spread": [], "sil_spread": []},
    }
    detection = []

    for clip_dir in clips:
        cid = clip_dir.name
        speaker, utt = cid.split("_", 1)
        align_path = align_root / speaker / "align" / f"{utt}.align"
        if not align_path.is_file():
            print(f"skip {cid}: no align at {align_path}", file=sys.stderr)
            continue
        intervals = parse_align(align_path)
        mp, vis = load_clip(clip_dir)
        detection.append((cid, len(mp), len(vis)))

        for key, series in (("mp", mp), ("vis", vis)):
            times = [t for t, _ in series]
            values = [v for _, v in series]
            spr = spread(values)
            for i, (t, v) in enumerate(series):
                speech = is_speech(t, intervals)
                dest_open = "speech_open" if speech else "sil_open"
                dest_spr = "speech_spread" if speech else "sil_spread"
                buckets[key][dest_open].append(v)
                if np.isfinite(spr[i]):
                    buckets[key][dest_spr].append(float(spr[i]))

        mp_s = spread([v for _, v in mp])
        vis_s = spread([v for _, v in vis])
        n = min(len(mp), len(vis))
        if n:
            speech_flags = [is_speech(mp[i][0], intervals) for i in range(n)]
            print(
                f"{cid}: mp={len(mp)} vis={len(vis)} "
                f"speech_frames={sum(speech_flags)} sil_frames={n - sum(speech_flags)}"
            )

    print()
    print("raw openness")
    for path, label in (("vis", "Vision"), ("mp", "MediaPipe")):
        print(f"  {label} speech  {fmt(percentiles(np.array(buckets[path]['speech_open'])))}")
        print(f"  {label} silence {fmt(percentiles(np.array(buckets[path]['sil_open'])))}")
    print()
    print("six-frame spread (sorted[4]-sorted[1]), the segmenter statistic")
    for path, label in (("vis", "Vision"), ("mp", "MediaPipe")):
        speech = np.array(buckets[path]["speech_spread"])
        silence = np.array(buckets[path]["sil_spread"])
        print(f"  {label} speech  {fmt(percentiles(speech))}")
        print(f"  {label} silence {fmt(percentiles(silence))}")
        if speech.size:
            print(
                f"    speech > START {100 * np.mean(speech > START):.1f}%   "
                f"> SUSTAIN {100 * np.mean(speech > SUSTAIN):.1f}%"
            )
        if silence.size:
            print(
                f"    silence > START {100 * np.mean(silence > START):.1f}%   "
                f"> SUSTAIN {100 * np.mean(silence > SUSTAIN):.1f}%"
            )

    vis_s = np.array(buckets["vis"]["speech_spread"])
    mp_s = np.array(buckets["mp"]["speech_spread"])
    vis_z = np.array(buckets["vis"]["sil_spread"])
    mp_z = np.array(buckets["mp"]["sil_spread"])
    print()
    if vis_s.size and mp_s.size:
        print(
            f"MediaPipe/Vision median spread ratio, speech: {np.median(mp_s) / np.median(vis_s):.3f}"
        )
    if vis_z.size and mp_z.size and np.median(vis_z) > 0:
        print(
            f"MediaPipe/Vision median spread ratio, silence: {np.median(mp_z) / np.median(vis_z):.3f}"
        )
    print(f"START={START} SUSTAIN={SUSTAIN}")
    print(f"clips={len(detection)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
