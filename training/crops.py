"""auto_avsr mouth-crop directory contract.

Production layout (mpc001/auto_avsr preparation, Apache-2.0) under a root
such as ``/kaggle/input/comilla-vsr/``:

    <root>/
      labels/<dataset>_<split>_transcript_lengths_seg16s.csv
      <dataset>/<dataset>_video_seg16s/...   mouth-crop videos or .npy
      <dataset>/<dataset>_text_seg16s/...    transcript .txt files

CSV row: ``dataset,rel_path,input_length,token_id_str`` where ``rel_path``
is relative to ``<root>/<dataset>/`` and ``input_length`` is the frame
count. Mouth crops are 88x88 grayscale @25 fps after
``preparation/`` face-align + mouth ROI (the step some forks call
``crop_mouth.py``).

This module validates that layout and can build a tiny synthetic tree for
the local CPU smoke. It does not download datasets and does not implement
the real preprocessor.
"""

from __future__ import annotations

import os
import random
import struct
from dataclasses import dataclass
from pathlib import Path

CROP_MAGIC = b"CMLP"
DATASET_NAME = "comilla"
VIDEO_DIRNAME = f"{DATASET_NAME}_video_seg16s"
TEXT_DIRNAME = f"{DATASET_NAME}_text_seg16s"
LABEL_NAME = f"{DATASET_NAME}_train_transcript_lengths_seg16s.csv"
KAGGLE_INPUT = Path("/kaggle/input/comilla-vsr")

# Production invariant. Smoke crops are smaller so the local run stays in seconds.
PRODUCTION_CROP_HW = (88, 88)
SMOKE_CROP_HW = (16, 16)
SMOKE_FRAMES = 8


@dataclass(frozen=True)
class CropRecord:
    dataset: str
    rel_path: str
    input_length: int
    token_ids: tuple[int, ...]
    path: Path


@dataclass(frozen=True)
class DataContract:
    root: Path
    label_path: Path
    records: tuple[CropRecord, ...]
    missing: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return bool(self.records) and not self.missing


def write_crop(path: os.PathLike | str, frames: int, height: int, width: int, seed: int) -> None:
    """Write a tiny unsigned-byte crop. Not the auto_avsr npy/mp4 format."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    payload = bytes(rng.randrange(256) for _ in range(frames * height * width))
    with open(path, "wb") as handle:
        handle.write(CROP_MAGIC)
        handle.write(struct.pack("<III", frames, height, width))
        handle.write(payload)


def read_crop(path: os.PathLike | str) -> tuple[int, int, int, bytes]:
    """Return (T, H, W, payload). Raises ValueError on a bad header."""
    with open(path, "rb") as handle:
        magic = handle.read(4)
        if magic != CROP_MAGIC:
            raise ValueError(f"{path} is not a comilla smoke crop")
        header = handle.read(12)
        if len(header) != 12:
            raise ValueError(f"{path} has a truncated crop header")
        frames, height, width = struct.unpack("<III", header)
        payload = handle.read(frames * height * width)
        if len(payload) != frames * height * width:
            raise ValueError(f"{path} has truncated crop pixels")
        return frames, height, width, payload


def crop_mean(payload: bytes) -> float:
    if not payload:
        return 0.0
    return sum(payload) / (len(payload) * 255.0)


def parse_label_line(line: str) -> tuple[str, str, int, tuple[int, ...]]:
    dataset, rel_path, input_length, token_id_str = line.split(",", 3)
    tokens = tuple(int(part) for part in token_id_str.split() if part)
    return dataset, rel_path, int(input_length), tokens


def inspect_root(root: os.PathLike | str, label_name: str = LABEL_NAME) -> DataContract:
    """Check an auto_avsr-format tree. Missing files are listed, never downloaded."""
    root = Path(root)
    label_path = root / "labels" / label_name
    records: list[CropRecord] = []
    missing: list[str] = []
    if not label_path.is_file():
        return DataContract(root, label_path, (), (str(label_path),))
    for raw in label_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        dataset, rel_path, input_length, tokens = parse_label_line(line)
        path = root / dataset / rel_path
        record = CropRecord(dataset, rel_path, input_length, tokens, path)
        records.append(record)
        if not path.is_file():
            missing.append(str(path))
    return DataContract(root, label_path, tuple(records), tuple(missing))


def write_smoke_dataset(
    root: os.PathLike | str,
    n_clips: int = 8,
    frames: int = SMOKE_FRAMES,
    height: int = SMOKE_CROP_HW[0],
    width: int = SMOKE_CROP_HW[1],
    seed: int = 1234,
) -> DataContract:
    """Build a tiny auto_avsr-shaped tree for the local CPU smoke."""
    root = Path(root)
    text_dir = root / DATASET_NAME / TEXT_DIRNAME
    labels_dir = root / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    rows: list[list[str]] = []
    for index in range(n_clips):
        stem = f"clip_{index:03d}"
        rel_path = f"{VIDEO_DIRNAME}/{stem}.crop"
        crop_path = root / DATASET_NAME / rel_path
        write_crop(crop_path, frames, height, width, seed=seed + index)
        transcript = f"smoke clip {index}"
        (text_dir / f"{stem}.txt").parent.mkdir(parents=True, exist_ok=True)
        (text_dir / f"{stem}.txt").write_text(transcript + "\n")
        token_ids = " ".join(str((seed + index + t) % 50) for t in range(4))
        rows.append([DATASET_NAME, rel_path, str(frames), token_ids])
    label_path = labels_dir / LABEL_NAME
    # auto_avsr writes raw comma-separated lines, not RFC CSV quoting.
    label_path.write_text("".join(",".join(row) + "\n" for row in rows))
    return inspect_root(root)


def measure_crop_throughput(contract: DataContract) -> dict:
    """Read every crop once. Returns crops/s and bytes/s; 0s if empty."""
    import time

    if not contract.records:
        return {"crops": 0, "bytes": 0, "seconds": 0.0, "crops_per_s": 0.0, "bytes_per_s": 0.0}
    start = time.perf_counter()
    total_bytes = 0
    for record in contract.records:
        _, _, _, payload = read_crop(record.path)
        total_bytes += len(payload)
    seconds = time.perf_counter() - start
    crops = len(contract.records)
    return {
        "crops": crops,
        "bytes": total_bytes,
        "seconds": round(seconds, 6),
        "crops_per_s": round(crops / seconds, 3) if seconds else 0.0,
        "bytes_per_s": round(total_bytes / seconds, 1) if seconds else 0.0,
    }
