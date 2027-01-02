# /// script
# requires-python = "==3.12.*"
# dependencies = ["mediapipe==1.5.0", "numpy>=2,<3", "sentencepiece>=0.2,<0.3"]
# ///
"""How much of a good video survives when the same footage arrives in a worse form.

    uv run tools/vsr_data/robustness.py SOURCE.mp4 OUT_DIR [--start S] [--seconds N]

Cuts an excerpt, makes damaged copies of it with ffmpeg, runs the miner's own probe,
segment and crop steps on each, and compares with the undamaged excerpt: seconds kept,
why segments were rejected, and the mean pixel difference of the crops at the same times.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crop_video as cv  # noqa: E402
import ssl_pool as sp  # noqa: E402

X264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]


def vf(filters: str, *extra: str) -> list[str]:
    return ["-vf", filters, *X264, *extra, "-c:a", "copy"]


# name -> (suffix, ffmpeg arguments after -i)
VARIANTS: dict[str, tuple[str, list[str]]] = {
    "p240": (".mp4", vf("scale=-2:240")),
    "p144": (".mp4", vf("scale=-2:144")),
    "p1080": (".mp4", vf("scale=-2:1080")),
    "dark": (".mp4", vf("eq=brightness=-0.25:contrast=0.7")),
    "blur": (".mp4", vf("gblur=sigma=1.5")),
    "crushed": (".mp4", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "40", "-c:a", "copy"]),
    "fps15": (".mp4", vf("fps=15")),
    "fps60": (".mp4", vf("fps=60")),
    # Irregular timestamps: after the first third, every second frame is dropped, not retimed.
    "vfr": (".mp4", vf("select='lt(t,20)+not(mod(n,2))'", "-fps_mode", "vfr")),
    "anamorphic": (".mp4", vf("scale=trunc(iw*3/8)*2:ih,setsar=4/3")),
    "portrait": (".mp4", vf("pad=iw:trunc(iw*16/18)*2:0:(oh-ih)/2")),
    "letterbox": (".mp4", vf("pad=trunc(iw*4/6)*2:trunc(ih*4/6)*2:(ow-iw)/2:(oh-ih)/2")),
    "vp9": (".webm", ["-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8",
                      "-b:v", "600k", "-c:a", "libopus"]),
    "av1": (".mp4", ["-c:v", "libsvtav1", "-preset", "10", "-crf", "35", "-c:a", "copy"]),
    "late_start": (".mkv", ["-c", "copy", "-output_ts_offset", "7"]),
    # A second, small face in a corner (a poster, an audience member, a thumbnail).
    "small_extra_face": (".mp4", ["-filter_complex",
                                  "[0:v]split[a][b];[b]scale=iw/4:-2[s];[a][s]overlay=W-w:0",
                                  *X264, "-c:a", "copy"]),
    # Two equal faces: which one speaks is unknown, so the default policy should keep none.
    "two_faces": (".mp4", ["-filter_complex", "[0:v]split[a][b];[b]hflip[c];[a][c]hstack",
                           *X264, "-c:a", "copy"]),
}


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def make_variants(base: Path, folder: Path, names: list[str]) -> dict[str, Path]:
    out = {}
    for name in names:
        if name == "rotated":
            # Stored sideways with a rotation flag, as phones record.
            sideways = folder / "sideways.mp4"
            path = folder / "rotated.mp4"
            if not path.is_file():
                ffmpeg("-i", str(base), *vf("transpose=clock", "-an"), str(sideways))
                ffmpeg("-display_rotation", "90", "-i", str(sideways), "-i", str(base),
                       "-map", "0:v", "-map", "1:a", "-c", "copy", str(path))
        else:
            suffix, arguments = VARIANTS[name]
            path = folder / f"{name}{suffix}"
            if not path.is_file():
                ffmpeg("-i", str(base), *arguments, str(path))
        out[name] = path
    return out


def pieces(path, video, span, landmarks):
    if hasattr(sp, "crop_segment_pieces"):
        return sp.crop_segment_pieces(path, video, span, landmarks, 0.9)
    outcome = sp.crop_segment(path, video, span, landmarks, 0.9)
    return [outcome if isinstance(outcome, str) else (*outcome, video)]


def run(path: Path, folder: Path, landmarks) -> tuple[dict, dict[int, np.ndarray]]:
    """The miner's steps on one file. Returns (report, crops keyed by 25 fps frame number)."""
    folder.mkdir(parents=True, exist_ok=True)
    crops: dict[int, np.ndarray] = {}
    report: dict = {"segments": 0, "kept": 0, "seconds": 0.0, "rejected": {}}
    try:
        spans = sp.segments(sp.probe_video(path, landmarks))
    except (cv.Skip, subprocess.CalledProcessError, OSError) as reason:
        report["rejected"] = {str(reason)[:80]: 1}
        return report, crops
    report["segments"] = len(spans)
    for index, span in enumerate(spans):
        for number, outcome in enumerate(pieces(path, folder / f"s{index}.mp4", span, landmarks)):
            if isinstance(outcome, str):
                report["rejected"][outcome] = report["rejected"].get(outcome, 0) + 1
                continue
            first, frames, _coverage, video = outcome
            report["kept"] += 1
            report["seconds"] += frames / 25
            start = round(first * 25)
            for offset, (_, frame) in enumerate(cv.frames(video)):
                crops[start + offset] = frame[..., 0].astype(np.int16)
    report["seconds"] = round(report["seconds"], 1)
    return report, crops


def drift(base: dict[int, np.ndarray], other: dict[int, np.ndarray], shift: int = 0) -> float | None:
    """Mean absolute pixel difference over frames present in both."""
    common = [k for k in base if k + shift in other]
    if not common:
        return None
    return round(float(np.mean([np.abs(base[k] - other[k + shift]).mean() for k in common])), 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--only", nargs="*", default=[*VARIANTS, "rotated"])
    parser.add_argument("--model-cache", type=Path, default=Path.home() / ".cache" / "comilla-vsr")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    base = args.out / "base.mp4"
    if not base.is_file():
        ffmpeg("-ss", str(args.start), "-i", str(args.source), "-t", str(args.seconds),
               *X264, "-c:a", "aac", str(base))
    landmarks = cv.Landmarks(cv.model_path(args.model_cache))
    baseline, reference = run(base, args.out / "crops-base", landmarks)
    results = {"base": baseline}
    print(json.dumps({"variant": "base", **baseline}), flush=True)
    for name, path in make_variants(base, args.out, args.only).items():
        report, crops = run(path, args.out / f"crops-{name}", landmarks)
        # Crops are compared at the same time; allow one frame either way for resampling.
        scores = [d for s in (-1, 0, 1) if (d := drift(reference, crops, s)) is not None]
        report["drift"] = min(scores) if scores else None
        report["share_of_base"] = (round(report["seconds"] / baseline["seconds"], 2)
                                   if baseline["seconds"] else None)
        results[name] = report
        print(json.dumps({"variant": name, **report}), flush=True)
    (args.out / "robustness.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
