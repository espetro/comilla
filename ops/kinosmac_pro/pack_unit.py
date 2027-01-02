# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2,<3"]
# ///
"""Thin AV1+FLAC transfer unit for a remote crop host (kinosmac-pro).

The unit is a directory, not a dataset tree:

    UNIT/REGISTER.md
    UNIT/manifest.jsonl
    UNIT/sections/<clip_id>.mkv   canonical AV1 q30 + 16 kHz mono FLAC
    UNIT/unit.json

Ship already-cut sections only. Pull back 96x96 grayscale AV1 crops plus FLAC.
Never pack GRID, AMI closeups, CAS, or source videos.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

PROVENANCE_ID = "Fixture"
REGISTER = """## Corpora
| Dataset | License | Status |
|---|---|---|
| Fixture | self-generated | accepted |
"""


def run(cmd: list[str], *, stdin: bytes | None = None) -> None:
    subprocess.run(cmd, input=stdin, check=True)


def cartoon_frames(frames: int, width: int = 320, height: int = 240) -> bytes:
    """A MediaPipe-accepting cartoon, numpy-only so this packer does not import cv2."""
    out = bytearray()
    for i in range(frames):
        image = np.full((height, width, 3), 60, np.uint8)
        shift = int(6 * np.sin(i / 4))
        x = width // 2 + shift
        y = height // 2
        yy, xx = np.ogrid[:height, :width]
        face = ((xx - x) / 60.0) ** 2 + ((yy - y) / 80.0) ** 2 <= 1
        image[face] = (150, 180, 225)
        for ex in (x - 24, x + 24):
            eye = ((xx - ex) / 13.0) ** 2 + ((yy - (y - 20)) / 6.0) ** 2 <= 1
            image[eye] = (245, 245, 245)
            pupil = ((xx - ex) / 5.0) ** 2 + ((yy - (y - 20)) / 5.0) ** 2 <= 1
            image[pupil] = (40, 30, 20)
        mouth = i % 8
        lips = ((xx - x) / 24.0) ** 2 + ((yy - (y + 38)) / (6 + mouth / 2)) ** 2 <= 1
        image[lips] = (90, 90, 180)
        hole = ((xx - x) / 16.0) ** 2 + ((yy - (y + 38)) / max(1, mouth / 2)) ** 2 <= 1
        if mouth > 1:
            image[hole] = (40, 30, 80)
        out.extend(image.tobytes())
    return bytes(out)


def write_section(path: Path, *, frames: int = 50, fps: int = 25) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = cartoon_frames(frames)
    height, width = 240, 320
    video_in = ["ffmpeg", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0"]
    audio_in = ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=16000:duration={frames / fps:.3f}"]
    encode = ["-map", "0:v:0", "-map", "1:a:0",
              "-c:v", "libsvtav1", "-crf", "30", "-preset", "8",
              "-c:a", "flac", "-ar", "16000", "-ac", "1", str(path)]
    run(video_in + audio_in + encode, stdin=raw)


def copy_section(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def write_manifest(path: Path, clip_id: str, video_rel: str) -> None:
    row = {
        "video_path": video_rel,
        "transcript": "hello there",
        "language": "en",
        "speaker_id": "fixture_spk",
        "license": "self-generated",
        "provenance_id": PROVENANCE_ID,
        "split": "train",
        "clip_id": clip_id,
    }
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")


def bytes_under(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def seal_tar(unit: Path, tar_path: Path) -> None:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(unit, arcname=unit.name)


def make_synthetic(unit: Path) -> dict:
    if unit.exists():
        shutil.rmtree(unit)
    unit.mkdir(parents=True)
    clip_id = "fixture-hello"
    rel = f"sections/{clip_id}.mkv"
    write_section(unit / rel)
    write_manifest(unit / "manifest.jsonl", clip_id, rel)
    (unit / "REGISTER.md").write_text(REGISTER, encoding="utf-8")
    info = {
        "kind": "vsr-crop-unit-v1",
        "codec": "av1+flac",
        "video": "libsvtav1 crf30 preset8",
        "audio": "flac 16kHz mono",
        "clip_count": 1,
        "bytes": bytes_under(unit),
        "created_unix": int(time.time()),
        "host": os.uname().nodename,
    }
    (unit / "unit.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def import_mkv(src: Path, unit: Path, clip_id: str) -> dict:
    if src.stat().st_size > 8 * 1024 * 1024:
        raise SystemExit(f"{src} is {src.stat().st_size} bytes; unit cap is 8 MiB")
    if unit.exists():
        shutil.rmtree(unit)
    unit.mkdir(parents=True)
    rel = f"sections/{clip_id}.mkv"
    copy_section(src, unit / rel)
    write_manifest(unit / "manifest.jsonl", clip_id, rel)
    (unit / "REGISTER.md").write_text(REGISTER, encoding="utf-8")
    info = {
        "kind": "vsr-crop-unit-v1",
        "codec": "av1+flac (imported, not re-encoded)",
        "clip_count": 1,
        "bytes": bytes_under(unit),
        "source": str(src),
        "created_unix": int(time.time()),
        "host": os.uname().nodename,
    }
    (unit / "unit.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def pack_return(crop_dir: Path, tar_path: Path) -> dict:
    if not (crop_dir / "manifest.jsonl").is_file():
        raise SystemExit(f"{crop_dir} has no manifest.jsonl; not a crop_video output")
    seal_tar(crop_dir, tar_path)
    return {"tar": str(tar_path), "bytes": tar_path.stat().st_size}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    syn = sub.add_parser("make-synthetic", help="few-second cartoon AV1+FLAC unit")
    syn.add_argument("unit", type=Path)
    syn.add_argument("--tar", type=Path, help="also write unit.tar.gz")
    imp = sub.add_parser("import-mkv", help="copy one already-cut AV1+FLAC mkv into a unit")
    imp.add_argument("mkv", type=Path)
    imp.add_argument("unit", type=Path)
    imp.add_argument("--clip-id", default="imported")
    imp.add_argument("--tar", type=Path)
    ret = sub.add_parser("return-pack", help="tar 96x96 crops plus audio for the pull-back")
    ret.add_argument("crops", type=Path)
    ret.add_argument("tar", type=Path)
    args = parser.parse_args()
    if args.command == "make-synthetic":
        info = make_synthetic(args.unit)
        if args.tar:
            seal_tar(args.unit, args.tar)
            info["tar"] = str(args.tar)
            info["tar_bytes"] = args.tar.stat().st_size
        print(json.dumps(info))
        return 0
    if args.command == "import-mkv":
        info = import_mkv(args.mkv, args.unit, args.clip_id)
        if args.tar:
            seal_tar(args.unit, args.tar)
            info["tar"] = str(args.tar)
            info["tar_bytes"] = args.tar.stat().st_size
        print(json.dumps(info))
        return 0
    print(json.dumps(pack_return(args.crops, args.tar)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
