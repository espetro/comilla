# /// script
# requires-python = "==3.12.*"
# dependencies = ["mediapipe==1.5.0", "numpy>=2,<3", "sentencepiece>=0.2,<0.3"]
# ///
"""Cut a few harvested sections into unlabeled (video, audio) pairs for ssl-raven.

    uv run ops/vsr_train/ssl_prepare.py OUT_DIR MANIFEST.jsonl... [--limit 6]

Manifests are the bulk harvest's section manifests; only rows whose section file
still exists are used. Sources are read, never modified. Output is an auto_avsr
data root: 96x96 25 fps gray AV1 crops, a same-stem 16 kHz mono FLAC aligned
to the first cropped frame, and a label list with an empty token column.

Clips that are already mouth crops (a square frame of at most 256 px, such as
the consolidated dataset's 96x96 seg16s videos) skip face detection entirely:
their frames are re-encoded as-is and paired with the same-stem .flac or legacy
.wav beside the source when one exists, after a duration check against the video length.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "vsr_data"))
import crop_video  # noqa: E402

DATASET = "youtube-commons"
SUBDIR = "youtube-commons_video_seg16s"
LABEL_FILE = "ssl_train.csv"
SKIPPED_FILE = "skipped.jsonl"
AUDIO_TOLERANCE_S = 0.1  # wav vs video length slack before a pair counts as mismatched


def pair_audio(source: Path, target: Path, start: float, seconds: float,
               pre_cropped: bool) -> None:
    """Write the clip's aligned 16 kHz mono FLAC beside its mp4.

    A pre-cropped clip's same-stem audio is already aligned to its first frame,
    so it is reused after a duration check (copied when it is already canonical
    FLAC, re-encoded otherwise). Anything else extracts audio from the source
    video at the crop's start offset.
    """
    sibling = crop_video.existing_audio_path(source)
    if pre_cropped and sibling is not None:
        duration = crop_video.media_duration(sibling)
        if duration is None:
            raise crop_video.Skip(f"unreadable audio {sibling.name}")
        if abs(duration - seconds) > AUDIO_TOLERANCE_S:
            raise crop_video.Skip(
                f"audio is {duration:.2f}s but video is {seconds:.2f}s")
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=codec_name,sample_rate,channels",
             "-of", "csv=p=0", str(sibling)], capture_output=True, text=True)
        if probe.stdout.strip() == "flac,16000,1":
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(sibling, target)
        else:
            crop_video.write_audio(sibling, target, 0.0, seconds)
        return
    crop_video.write_audio(source, target, start, seconds)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("manifests", type=Path, nargs="+")
    parser.add_argument("--limit", type=int, default=6, help="clips to write")
    parser.add_argument("--max-frames", type=int, default=400)
    parser.add_argument("--model-cache", type=Path, default=Path.home() / ".cache" / "comilla")
    args = parser.parse_args()

    landmarks = None  # built on the first full-frame clip; crop inputs never need it
    labels: list[str] = []
    skipped: list[dict] = []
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
            pre_cropped = crop_video.is_pre_cropped(source)
            try:
                if pre_cropped:
                    crops, _, start = crop_video.pre_cropped_clip(source, args.max_frames)
                else:
                    if landmarks is None:
                        landmarks = crop_video.Landmarks(crop_video.model_path(args.model_cache))
                    crops, _, start = crop_video.crop_clip(source, landmarks, 0.9, args.max_frames)
                pair_audio(source, crop_video.preferred_audio_path(target), start, len(crops) / 25, pre_cropped)
                crop_video.write_video(target, crops)
            except (crop_video.Skip, subprocess.CalledProcessError, OSError) as reason:
                print(f"skip {row['clip_id']}: {reason}", file=sys.stderr)
                skipped.append({"clip_id": row["clip_id"], "video_path": row["video_path"],
                                "reason": str(reason)})
                continue
            labels.append(f"{DATASET},{name},{len(crops)},")
    if labels:
        label_path = args.out / "labels" / LABEL_FILE
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("\n".join(labels) + "\n", encoding="utf-8")
        print(f"{len(labels)} clips, {sum(int(x.split(',')[2]) for x in labels)} frames -> {label_path}")
    if skipped:
        skipped_path = args.out / SKIPPED_FILE
        skipped_path.parent.mkdir(parents=True, exist_ok=True)
        skipped_path.write_text(
            "".join(json.dumps(row) + "\n" for row in skipped), encoding="utf-8")
        reasons = {}
        for row in skipped:
            reasons[row["reason"]] = reasons.get(row["reason"], 0) + 1
        print(f"skipped {len(skipped)} clips -> {skipped_path}", file=sys.stderr)
        for reason, count in sorted(reasons.items(), key=lambda kv: -kv[1]):
            print(f"  {count:4d}  {reason}", file=sys.stderr)
    if not labels:
        print("no clip could be prepared", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
