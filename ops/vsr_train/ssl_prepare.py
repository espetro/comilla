# /// script
# requires-python = "==3.12.*"
# dependencies = ["mediapipe==1.5.0", "numpy>=2,<3", "sentencepiece>=0.2,<0.3"]
# ///
"""Cut a few harvested sections into unlabeled (video, audio) pairs for ssl-raven.

    uv run ops/vsr_train/ssl_prepare.py OUT_DIR MANIFEST.jsonl... [--limit 6]

Manifests are the bulk harvest's section manifests; only rows whose section file
still exists are used. Sources are read, never modified. Output is an auto_avsr
data root: 96x96 25 fps gray crops, a same-stem 16 kHz mono wav aligned to the
first cropped frame, and a label list with an empty token column.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "vsr_data"))
import crop_video  # noqa: E402

DATASET = "youtube-commons"
SUBDIR = "youtube-commons_video_seg16s"
LABEL_FILE = "ssl_train.csv"


def first_face_time(path: Path, landmarks) -> float:
    """Timestamp of the first frame crop_clip keeps, where its output starts."""
    import cv2

    for time, bgr in crop_video.frames(path):
        if landmarks(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)) is not None:
            return time
    raise crop_video.Skip("no usable face")


def write_audio(source: Path, out: Path, start: float, seconds: float) -> None:
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-i", str(source), "-ss", f"{start:.3f}",
         "-t", f"{seconds:.3f}", "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(out)],
        check=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("manifests", type=Path, nargs="+")
    parser.add_argument("--limit", type=int, default=6, help="clips to write")
    parser.add_argument("--max-frames", type=int, default=400)
    parser.add_argument("--model-cache", type=Path, default=Path.home() / ".cache" / "comilla")
    args = parser.parse_args()

    landmarks = crop_video.Landmarks(crop_video.model_path(args.model_cache))
    labels: list[str] = []
    for manifest in args.manifests:
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if len(labels) >= args.limit:
                break
            row = json.loads(line)
            source = manifest.parent / row["video_path"]
            if not source.is_file():
                continue
            name = f"{SUBDIR}/{row['clip_id']}.mp4"
            target = args.out / DATASET / name
            try:
                crops, _ = crop_video.crop_clip(source, landmarks, 0.9, args.max_frames)
                crop_video.write_video(target, crops)
                write_audio(source, target.with_suffix(".wav"),
                            first_face_time(source, landmarks), len(crops) / 25)
            except (crop_video.Skip, subprocess.CalledProcessError) as reason:
                print(f"skip {row['clip_id']}: {reason}", file=sys.stderr)
                continue
            labels.append(f"{DATASET},{name},{len(crops)},")
    if not labels:
        print("no clip could be prepared", file=sys.stderr)
        return 1
    label_path = args.out / "labels" / LABEL_FILE
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text("\n".join(labels) + "\n", encoding="utf-8")
    print(f"{len(labels)} clips, {sum(int(x.split(',')[2]) for x in labels)} frames -> {label_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
