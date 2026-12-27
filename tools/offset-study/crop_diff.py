# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy>=2,<3"]
# ///
"""Isolates the landmark contribution to the crop difference.

    uv run tools/offset-study/crop_diff.py VIDEO MP_DIR VISION_DIR

MP_DIR is the output of `capture-landmarks`, VISION_DIR the output of the Swift
harness. The video is decoded to grayscale once and the tools/vsr_data geometry
(crop_video.Tracker + cut, a tested port of MouthTracker.swift) runs twice: once
with the MediaPipe anchors, once with the Vision anchors. Both crop sets see the
same pixels, so their difference is the landmark offset alone. Each Python crop
set is also compared against the shipped binary output to size the port noise.
"""

import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
VSR = Path(os.environ.get("COMILLA_VSR_DIR", REPO.parent / "comilla-vsr"))
sys.path.insert(0, str(VSR / "tools" / "vsr_data"))
import crop_video  # noqa: E402  (geometry only; MediaPipe imports are lazy)

SIDE = 88
STEP = 0.04
MAX_GAP = 0.32


def frame_times(video):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "frame=best_effort_timestamp_time", "-of", "csv=p=0", str(video)],
        check=True, capture_output=True, text=True,
    ).stdout
    return [float(line.split(",")[0]) for line in out.splitlines() if line.strip()]


def video_size(video):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", str(video)],
        check=True, capture_output=True, text=True,
    ).stdout.strip().split(",")
    return int(out[0]), int(out[1])


def decode_gray(video, width, height):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:v:0",
         "-fps_mode", "passthrough", "-pix_fmt", "gray", "-f", "rawvideo", "-"],
        check=True, capture_output=True,
    ).stdout
    frame_bytes = width * height
    n = len(raw) // frame_bytes
    return np.frombuffer(raw[: n * frame_bytes], dtype=np.uint8).reshape(n, height, width)


def read_anchors(path):
    anchors = []
    with open(path) as f:
        for row in csv.DictReader(f):
            vals = [row[k] for k in ("left_x", "left_y", "right_x", "right_y", "mouth_x", "mouth_y")]
            anchors.append(
                None
                if all(v == "" for v in vals)
                else np.array(
                    [[float(vals[0]), float(vals[1])],
                     [float(vals[2]), float(vals[3])],
                     [float(vals[4]), float(vals[5])]]
                )
            )
    return anchors


def resample_stream(times, crop_at):
    """crop_at(t) -> crop or None. Same rule as resample.rs, reset on missing."""
    out = []
    previous = None
    nxt = 0.0
    for t in times:
        crop = crop_at(t)
        if crop is None:
            previous = None
            continue
        if previous is not None and t > previous[0] and t - previous[0] < MAX_GAP:
            last, prev_crop = previous
            while nxt <= t + 0.0001:
                out.append((nxt, prev_crop if nxt - last < t - nxt else crop))
                nxt += STEP
        else:
            out.append((t, crop))
            nxt = t + STEP
        previous = (t, crop)
    return out


def crops_for(anchors_per_frame, times, frames):
    """Full pipeline in Python: smooth anchors, cut 88x88, resample to 25 fps."""
    tracker = crop_video.Tracker()
    per_frame = {}
    for t, anchors, gray in zip(times, anchors_per_frame, frames):
        smoothed = tracker.smooth(t, anchors)
        if smoothed is not None:
            per_frame[round(t, 6)] = crop_video.cut(gray, smoothed, side=SIDE)
    return resample_stream(times, lambda t: per_frame.get(round(t, 6)))


def read_crops_gray(path, times_path):
    data = np.fromfile(path, dtype=np.uint8)
    n = data.size // (SIDE * SIDE)
    crops = data[: n * SIDE * SIDE].reshape(n, SIDE, SIDE)
    with open(times_path) as f:
        times = [float(r["timestamp"]) for r in csv.DictReader(f)]
    return times, crops


def compare(name, a, b):
    bmap = {round(t, 4): c for t, c in b}
    pairs = [(c, bmap[round(t, 4)]) for t, c in a if round(t, 4) in bmap]
    if not pairs:
        print(f"{name}: no timestamp matches")
        return
    d = np.abs(
        np.stack([p[0].astype(np.int16) for p in pairs])
        - np.stack([p[1].astype(np.int16) for p in pairs])
    )
    flat = d.reshape(-1)
    print(
        f"{name}: n={len(pairs)} mean={flat.mean():.3f} p50={np.percentile(flat, 50):.3f} "
        f"p95={np.percentile(flat, 95):.3f} max={flat.max():.0f}"
    )


def main():
    video, mp_dir, vs_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    width, height = video_size(video)
    times = frame_times(video)
    print(f"video {width}x{height}, {len(times)} frames")
    frames = decode_gray(video, width, height)
    print(f"decoded {frames.shape[0]} gray frames")

    mp_anchors = read_anchors(mp_dir / "landmarks.csv")
    vs_anchors = read_anchors(vs_dir / "landmarks.csv")
    assert len(mp_anchors) == len(times) == len(vs_anchors)

    mp_crops = crops_for(mp_anchors, times, frames)
    vs_crops = crops_for(vs_anchors, times, frames)
    print(f"python crops: mediapipe={len(mp_crops)} vision={len(vs_crops)}")

    compare("MP-vs-Vision crops, same pixels (landmark offset only)", mp_crops, vs_crops)

    mt, mc = read_crops_gray(mp_dir / "crops.gray", mp_dir / "trace.csv")
    compare("python MP crops vs capture-landmarks crops.gray", mp_crops, list(zip(mt, mc)))

    vt, vc = read_crops_gray(vs_dir / "crops.gray", vs_dir / "crop_times.csv")
    vs_times = [float(r["timestamp"]) for r in csv.DictReader(open(vs_dir / "landmarks.csv"))]
    lookup = {round(t, 6): i for i, t in enumerate(vt)}
    swift_vs = resample_stream(vs_times, lambda t: vc[lookup[round(t, 6)]] if round(t, 6) in lookup else None)
    compare("python Vision crops vs Swift resampled crops.gray", vs_crops, swift_vs)


if __name__ == "__main__":
    main()
