# /// script
# requires-python = "==3.12.*"
# dependencies = []
# ///
"""End-to-end proof that a ``tools/vsr_data`` export loads through auto_avsr.

    uv run tools/vsr_data/proof_auto_avsr.py [--out DIR]

The proof builds a synthetic export bundle in the format ``crop_video.py`` writes,
converts it with ``auto_avsr.convert_export``, then walks the tree the way upstream's
``train.py`` data pipeline does. Nothing is downloaded and nothing is trained.

The upstream reading rules, with the pinned citations
(``mpc001/auto_avsr`` at ``182b62837773ab01052d4ac21ef1d2203ea7d267``):

* the label file is ``<root>/labels/<dataset>_<split>_transcript_lengths_seg16s.csv``
  (``datamodule/data_module.py``, ``preparation/merge.py:65``);
* a row is four comma-separated fields
  (``datamodule/av_dataset.py:56``: ``split(",")`` into four names);
* media resolves as ``<root>/<dataset>/<rel_path>`` (``datamodule/av_dataset.py:62``);
* batches are bucketed by ``input_length`` under a frame budget of ``--max-frames``
  (1600 by default, ``train.py``) with 50 buckets, and the loader pads the time axis
  (inputs 0.0, targets -1), turning a 1-D target into ``[B, 1, T]`` and the video into
  ``[B, T, C, H, W]`` (``datamodule/data_module.py``: ``collate_pad``);
* the read-time crop is 88x88 (``datamodule/transforms.py:94`` train, ``:102`` val and
  test) out of the 96x96 frames upstream stores
  (``preparation/detectors/mediapipe/video_process.py:59-60``).

This script emulates those rules in the standard library so it can run in CI without
torch. The authoritative check is upstream's own loader, run by
``check_upstream_loader.py`` against the tree this script produces.

Exit codes: 0 every check passed, 1 a check failed.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import auto_avsr as aa

# Upstream's train-time defaults, from train.py --max-frames and data_module.py.
MAX_FRAMES = aa.DEFAULT_MAX_FRAMES
NUM_BUCKETS = aa.DEFAULT_NUM_BUCKETS

# Upstream's crop geometry.
STORED = aa.STORED_CROP_HW
LOADED = aa.LOAD_CROP_HW

# torchvision's Grayscale() weights (ITU-R 601-2 luma).
LUMA = (0.2989, 0.5870, 0.1140)

CLIPS = (
    # stem, frames, token ids
    ("clip_000", 25, (3, 7, 11)),
    ("clip_001", 40, (5, 2)),
    ("clip_002", 12, (9, 9, 9, 4)),
)
LONG_CLIP = ("clip_003", aa.MAX_SEGMENT_FRAMES + 5, (1, 2))
MISMATCH_CLIP = ("clip_004", 30, (7, 8))


def _run(command: list[str]) -> bytes:
    done = subprocess.run(command, capture_output=True)
    if done.returncode != 0:
        raise RuntimeError(
            f"{command[0]} failed: {done.stderr.decode('utf-8', 'replace')[:400]}"
        )
    return done.stdout


def make_video(path: Path, frames: int) -> None:
    """A 96x96 grayscale 25 fps H.264 clip, the shape upstream stores."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", f"testsrc=size={STORED[0]}x{STORED[1]}:rate={aa.FPS}",
            "-frames:v", str(frames),
            "-pix_fmt", "gray", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
            str(path),
        ]
    )


def build_export(
    export_dir: Path,
    dataset: str = "comilla",
    with_long_clip: bool = True,
    with_mismatch: bool = False,
) -> dict:
    """Write an export bundle in the layout ``crop_video.py`` produces.

    ``with_long_clip`` adds a clip longer than one 16 s segment, which the converter
    must refuse. ``with_mismatch`` adds a clip whose label frame count does not match
    the video, which the converter must also refuse.
    """
    label_rows: list[str] = []
    clips = (*CLIPS, LONG_CLIP) if with_long_clip else CLIPS
    for stem, frames, tokens in clips:
        make_video(export_dir / dataset / f"{dataset}_video" / f"{stem}.mp4", frames)
        text_path = export_dir / dataset / f"{dataset}_text" / f"{stem}.txt"
        text_path.parent.mkdir(parents=True, exist_ok=True)
        text_path.write_text(f"spoken words for {stem}\n", encoding="utf-8")
        label_rows.append(
            f"{dataset},{dataset}_video/{stem}.mp4,{frames},{' '.join(str(t) for t in tokens)}"
        )
    if with_mismatch:
        stem, frames, tokens = MISMATCH_CLIP
        make_video(export_dir / dataset / f"{dataset}_video" / f"{stem}.mp4", frames)
        label_rows.append(
            f"{dataset},{dataset}_video/{stem}.mp4,{frames - 5},{' '.join(str(t) for t in tokens)}"
        )
    labels = export_dir / "labels"
    labels.mkdir(parents=True, exist_ok=True)
    (labels / "train.csv").write_text("\n".join(label_rows) + "\n", encoding="utf-8")
    return {"dataset": dataset, "rows": len(label_rows)}


def decode_rgb(path: Path) -> tuple[int, bytes]:
    """Decode to raw RGB24 like ``torchvision.io.read_video`` does."""
    raw = _run(
        [
            "ffmpeg", "-v", "error", "-i", str(path),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
    )
    frame_bytes = STORED[0] * STORED[1] * 3
    return len(raw) // frame_bytes, raw


def luma_plane(frame: bytes) -> bytes:
    """Grayscale one RGB frame the way torchvision's ``Grayscale()`` does."""
    out = bytearray(STORED[0] * STORED[1])
    for index in range(STORED[0] * STORED[1]):
        base = index * 3
        value = (
            LUMA[0] * frame[base] + LUMA[1] * frame[base + 1] + LUMA[2] * frame[base + 2]
        )
        out[index] = min(255, max(0, int(value + 0.5)))
    return bytes(out)


def centre_crop(plane: bytes, size: int = LOADED[0]) -> bytes:
    """Upstream's val/test crop: ``CenterCrop(88)`` over a 96x96 frame."""
    offset = (STORED[0] - size) // 2
    out = bytearray(size * size)
    for row in range(size):
        start = (row + offset) * STORED[0] + offset
        out[row * size : (row + 1) * size] = plane[start : start + size]
    return bytes(out)


def bucket_assignment(lengths: list[int], num_buckets: int = NUM_BUCKETS) -> list[int]:
    """``torch.bucketize`` against ``torch.linspace(min, max, num_buckets)``.

    ``torch.bucketize`` with ``right=False`` returns the index ``i`` such that
    ``boundaries[i-1] < value <= boundaries[i]``, which is the count of boundaries
    strictly below the value.
    """
    low, high = min(lengths), max(lengths)
    if high == low:
        boundaries = [low] * num_buckets
    else:
        step = (high - low) / (num_buckets - 1)
        boundaries = [low + step * index for index in range(num_buckets)]
    return [sum(1 for bound in boundaries if bound < length) for length in lengths]


def batches_by_frame_budget(
    lengths: list[int], max_frames: int = MAX_FRAMES, num_buckets: int = NUM_BUCKETS
) -> list[list[int]]:
    """``CustomBucketDataset``'s batching, minus the shuffle.

    Upstream sorts by bucket assignment and then fills a batch while the summed frame
    count stays under ``max_frames``.
    """
    assignments = bucket_assignment(lengths, num_buckets)
    order = sorted(range(len(lengths)), key=lambda index: assignments[index])
    batches: list[list[int]] = []
    current: list[int] = []
    current_frames = 0
    for index in order:
        length = lengths[index]
        if current and current_frames + length > max_frames:
            batches.append(current)
            current = []
            current_frames = 0
        current.append(index)
        current_frames += length
    if current:
        batches.append(current)
    return batches


def collate_pad(
    inputs: list[list[float]], targets: list[list[int]]
) -> tuple[list[list[float]], list[list[int]]]:
    """``collate_pad``: pad the time axis, inputs with 0.0 and targets with -1.

    Upstream pads the time axis of every sample to the longest one in the batch, then
    reshapes: a 1-D target becomes ``[B, 1, T]`` (``unsqueeze(1)``) and a 4-D video
    stays ``[B, T, C, H, W]``.
    """
    max_input = max(len(item) for item in inputs)
    max_target = max(len(item) for item in targets)
    padded_inputs = [list(item) + [0.0] * (max_input - len(item)) for item in inputs]
    padded_targets = [list(item) + [-1] * (max_target - len(item)) for item in targets]
    return padded_inputs, padded_targets


def check_tree(root: Path, label_file: str) -> dict:
    """Every upstream reading rule, applied to the converted tree."""
    problems: list[str] = []
    rows = aa.read_label_file(root / "labels" / label_file)
    lengths: list[int] = []
    tokens: list[list[int]] = []
    for row in rows:
        media = root / row.dataset / row.rel_path
        if not media.is_file():
            problems.append(f"missing media {media}")
            continue
        if not row.rel_path.startswith(f"{row.dataset}{aa.VIDEO_DIR_SUFFIX}/"):
            problems.append(f"rel_path {row.rel_path} is not under the seg16s video dir")
        frames, raw = decode_rgb(media)
        if frames != row.input_length:
            problems.append(
                f"{media.name} decodes to {frames} frames, the label says {row.input_length}"
            )
        if frames:
            cropped = centre_crop(luma_plane(raw[: STORED[0] * STORED[1] * 3]))
            if len(cropped) != LOADED[0] * LOADED[1]:
                problems.append(f"{media.name} does not crop to {LOADED[0]}x{LOADED[1]}")
        lengths.append(row.input_length)
        tokens.append(list(row.token_ids))

    batches = batches_by_frame_budget(lengths) if lengths else []
    batch_report = []
    for batch in batches:
        padded_inputs, padded_targets = collate_pad(
            [[0] * lengths[index] for index in batch],
            [tokens[index] for index in batch],
        )
        batch_report.append(
            {
                "size": len(batch),
                "frames": sum(lengths[index] for index in batch),
                "input_shape": [len(batch), len(padded_inputs[0]), 1, LOADED[0], LOADED[1]],
                "target_shape": [len(batch), 1, len(padded_targets[0])],
            }
        )
    return {"rows": len(rows), "problems": problems, "batches": batch_report}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=None, help="keep the generated tree here")
    args = parser.parse_args(argv)

    if not shutil.which("ffmpeg"):
        print("ffmpeg is required to build the synthetic fixture", file=sys.stderr)
        return 1

    holder = None
    if args.out is None:
        holder = tempfile.TemporaryDirectory(prefix="comilla-auto-avsr-proof-")
        work = Path(holder.name)
    else:
        work = args.out
        work.mkdir(parents=True, exist_ok=True)
    export_dir = work / "export"
    root = work / "auto_avsr_tree"
    try:
        built = build_export(export_dir, with_mismatch=True)
        report = aa.convert_export(export_dir, root)
        expected_refusal = [
            error for error in report.errors if "more than one" in error
        ]
        expected_mismatch = [
            error for error in report.errors if "frames but the label says" in error
        ]
        converted = {
            "clips": report.clips,
            "label_files": report.label_files,
            "errors": report.errors,
        }
        label_file = aa.label_name(built["dataset"], "train")
        tree = aa.verify_tree(root, label_file=label_file)
        pipeline = check_tree(root, label_file)

        ok = (
            report.clips == len(CLIPS)
            and len(expected_refusal) == 1
            and len(expected_mismatch) == 1
            and tree.ok
            and not pipeline["problems"]
            and bool(pipeline["batches"])
        )
        print(
            json.dumps(
                {
                    "ok": ok,
                    "export": built,
                    "converted": converted,
                    "refused_long_clip": expected_refusal,
                    "refused_frame_mismatch": expected_mismatch,
                    "tree": {
                        "rows": tree.rows,
                        "problems": [problem.__dict__ for problem in tree.problems],
                    },
                    "pipeline": pipeline,
                },
                indent=2,
            )
        )
        if not ok:
            print("the proof failed", file=sys.stderr)
            return 1
        return 0
    finally:
        if holder is not None:
            holder.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
