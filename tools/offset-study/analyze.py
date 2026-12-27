# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy>=2,<3"]
# ///
"""Vision vs MediaPipe landmark offset study (M2.3, issue #10).

    uv run tools/offset-study/analyze.py MEDIAPIPE_DIR VISION_DIR

MEDIAPIPE_DIR holds the output of `capture-landmarks` (landmarks.csv, crops.gray,
trace.csv). VISION_DIR holds the output of the Swift harness (landmarks.csv,
crop_times.csv, crops.gray of per-source-frame 88x88 crops). Prints landmark
deltas normalized by inter-ocular distance and end-to-end 25 fps crop diffs.
"""

import csv
import sys
from pathlib import Path

import numpy as np

SIDE = 88
STEP = 0.04
MAX_GAP = 0.32
CROP_BYTES = SIDE * SIDE


def read_landmarks(path: Path):
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def fnum(row, key):
    v = row[key]
    return float(v) if v not in ("", None) else None


def point(row, prefix):
    x, y = fnum(row, prefix + "_x"), fnum(row, prefix + "_y")
    return None if x is None else np.array([x, y])


def stats(values):
    a = np.asarray(values, dtype=float)
    return {
        "mean": a.mean(),
        "p50": np.percentile(a, 50),
        "p95": np.percentile(a, 95),
        "max": a.max(),
    }


def fmt(s):
    return f"mean {s['mean']:.4f}  p50 {s['p50']:.4f}  p95 {s['p95']:.4f}  max {s['max']:.4f}"


def resample(frames):
    """frames: list of (time, crop ndarray). Same rule as crates/capture/src/resample.rs."""
    out = []
    previous = None  # (time, crop)
    nxt = 0.0
    for t, crop in frames:
        if previous is not None and t > previous[0] and t - previous[0] < MAX_GAP:
            last, prev_crop = previous
            while nxt <= t + 0.0001:
                pick = prev_crop if nxt - last < t - nxt else crop
                out.append((nxt, pick))
                nxt += STEP
        else:
            out.append((t, crop))
            nxt = t + STEP
        previous = (t, crop)
    return out


def read_crops_gray(path: Path, times_path: Path):
    data = np.fromfile(path, dtype=np.uint8)
    n = data.size // CROP_BYTES
    crops = data[: n * CROP_BYTES].reshape(n, SIDE, SIDE)
    times = []
    with open(times_path) as f:
        for row in csv.DictReader(f):
            times.append(float(row["timestamp"]))
    return times, crops


def main():
    mp_dir, vision_dir = Path(sys.argv[1]), Path(sys.argv[2])
    mp = read_landmarks(mp_dir / "landmarks.csv")
    vs = read_landmarks(vision_dir / "landmarks.csv")
    assert len(mp) == len(vs), (len(mp), len(vs))

    # --- per-frame landmark deltas -------------------------------------------------
    pairs = []
    for m, v in zip(mp, vs):
        mt, vt = float(m["timestamp"]), float(v["timestamp"])
        assert abs(mt - vt) < 1e-4, (mt, vt)
        ma, va = point(m, "left"), point(v, "left")
        if ma is None or va is None:
            continue
        iod = float(np.linalg.norm(point(m, "right") - point(m, "left")))
        pairs.append((m, v, iod))

    print(f"frames={len(mp)} paired_with_anchors={len(pairs)}")
    agreed = sum(
        1
        for m, v in zip(mp, vs)
        if (m["left_x"] != "") == (v["left_x"] != "")
    )
    print(f"anchor-presence agreement: {agreed}/{len(mp)}")

    regions = ["eye_a", "eye_b", "outer", "inner", "left", "right", "mouth"]
    print("\nlandmark deltas (Vision - MediaPipe), normalized by MediaPipe inter-ocular distance")
    header = f"{'region':<8} {'|d| mean':>18} {'|d| p95':>18} {'|d| max':>18}   signed mean dx,dy (%IOD)"
    print(header)
    norm_deltas = {}
    for name in regions:
        mags, dxs, dys = [], [], []
        for m, v, iod in pairs:
            pm, pv = point(m, name), point(v, name)
            if pm is None or pv is None:
                continue
            d = (pv - pm) / iod
            mags.append(np.linalg.norm(d))
            dxs.append(d[0])
            dys.append(d[1])
        if not mags:
            continue
        s = stats(mags)
        norm_deltas[name] = (float(np.mean(dxs)), float(np.mean(dys)))
        print(
            f"{name:<8} {s['mean']*100:17.3f}% {np.percentile(mags,95)*100:17.3f}% "
            f"{s['max']*100:17.3f}%   {np.mean(dxs)*100:+.3f}%, {np.mean(dys)*100:+.3f}%"
        )

    # --- end-to-end crop comparison -------------------------------------------------
    mp_times, mp_crops = read_crops_gray(mp_dir / "crops.gray", mp_dir / "trace.csv")
    vs_times_raw, vs_crops_raw = [], []
    with open(vision_dir / "crop_times.csv") as f:
        for row in csv.DictReader(f):
            vs_times_raw.append(float(row["timestamp"]))
    data = np.fromfile(vision_dir / "crops.gray", dtype=np.uint8)
    n = len(vs_times_raw)
    vs_crops_raw = data[: n * CROP_BYTES].reshape(n, SIDE, SIDE)

    # Resample Vision crops with the same rule as resample.rs. The Rust pipeline
    # calls resampler.reset() on every frame without a crop, so a missing crop
    # clears `previous` here too.
    landmark_times = [float(r["timestamp"]) for r in vs]
    lookup = {round(t, 6): i for i, t in enumerate(vs_times_raw)}
    out = []
    previous = None
    nxt = 0.0
    for i, t in enumerate(landmark_times):
        j = lookup.get(round(t, 6))
        if j is None:
            previous = None  # resampler.reset()
            continue
        crop = vs_crops_raw[j]
        if previous is not None and t > previous[0] and t - previous[0] < MAX_GAP:
            last, prev_crop = previous
            while nxt <= t + 0.0001:
                pick = prev_crop if nxt - last < t - nxt else crop
                out.append((nxt, pick))
                nxt += STEP
        else:
            out.append((t, crop))
            nxt = t + STEP
        previous = (t, crop)
    vs_resampled = out

    mp_map = {round(t, 4): c for t, c in zip(mp_times, mp_crops)}
    matched = [(t, c, mp_map[round(t, 4)]) for t, c in vs_resampled if round(t, 4) in mp_map]
    print(
        f"\ncrops: mediapipe_25fps={len(mp_times)} vision_resampled={len(vs_resampled)} "
        f"matched_by_timestamp={len(matched)}"
    )
    if not matched:
        # fall back to positional alignment
        k = min(len(mp_times), len(vs_resampled))
        matched = [(vs_resampled[i][0], vs_resampled[i][1], mp_crops[i]) for i in range(k)]
        print(f"falling back to positional alignment on {k} frames")

    diffs = np.abs(
        np.stack([m[1].astype(np.int16) for m in matched])
        - np.stack([m[2].astype(np.int16) for m in matched])
    )
    flat = diffs.reshape(-1)
    per_frame = diffs.mean(axis=(1, 2))
    print(f"crop diff over {len(matched)} frames x {SIDE}x{SIDE}:")
    print(f"  mean abs:        {flat.mean():.3f} gray levels")
    print(f"  p50 abs:         {np.percentile(flat, 50):.3f}")
    print(f"  p95 abs:         {np.percentile(flat, 95):.3f}")
    print(f"  max abs:         {flat.max():.0f}")
    print(f"  per-frame MAE mean {per_frame.mean():.3f}  p95 {np.percentile(per_frame, 95):.3f}  max {per_frame.max():.3f}")


if __name__ == "__main__":
    main()
