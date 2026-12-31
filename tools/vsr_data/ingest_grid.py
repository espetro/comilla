# /// script
# requires-python = ">=3.11"
# ///
"""GRID training ingest: Sheffield zips -> crop_video.py manifest, eval speakers held out.

    uv run tools/vsr_data/ingest_grid.py download DST
    uv run tools/vsr_data/ingest_grid.py manifest DST DST/crop-manifest.jsonl

Hold-out speakers s1/s2/s4/s29 never appear in the crop manifest. Speaker s21 has no video.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

HOLD_OUT = frozenset({"s1", "s2", "s4", "s29"})
MISSING_VIDEO = frozenset({"s21"})
ALL_SPEAKERS = [f"s{n}" for n in range(1, 35)]
TRAIN_SPEAKERS = [s for s in ALL_SPEAKERS if s not in HOLD_OUT and s not in MISSING_VIDEO]
VAL_SPEAKERS = frozenset({"s6", "s8"})
SKIP_ALIGN = frozenset({"sil", "sp"})
BASE = "https://spandh.dcs.shef.ac.uk/gridcorpus"
PROVENANCE_ID = "GRID"
LICENSE = "CC BY 4.0"


def training_speakers() -> list[str]:
    return TRAIN_SPEAKERS


def transcript(align: Path) -> str:
    words = []
    for line in align.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[2].lower() not in SKIP_ALIGN:
            words.append(parts[2])
    return " ".join(words)


def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"get {url}", file=sys.stderr)
    urllib.request.urlretrieve(url, part)
    part.replace(dest)


def unpack_speaker(dst: Path, speaker: str) -> None:
    zip_path = dst / "source" / f"{speaker}.mpg_vcd.zip"
    tar_path = dst / "align" / f"{speaker}.tar"
    mpg_dir = dst / "source" / speaker
    align_dir = dst / "align" / speaker
    mpg_dir.mkdir(parents=True, exist_ok=True)
    align_dir.mkdir(parents=True, exist_ok=True)
    if zip_path.is_file() and not any(mpg_dir.rglob("*.mpg")):
        subprocess.run(["unzip", "-n", "-q", str(zip_path), "-d", str(mpg_dir)], check=False)
    if tar_path.is_file() and not any(align_dir.rglob("*.align")):
        subprocess.run(["tar", "-xf", str(tar_path), "-C", str(align_dir)], check=True)


def download(dst: Path, speakers: list[str]) -> None:
    for speaker in speakers:
        if speaker in HOLD_OUT or speaker in MISSING_VIDEO:
            continue
        fetch(f"{BASE}/{speaker}/video/{speaker}.mpg_vcd.zip",
              dst / "source" / f"{speaker}.mpg_vcd.zip")
        fetch(f"{BASE}/{speaker}/align/{speaker}.tar",
              dst / "align" / f"{speaker}.tar")
        unpack_speaker(dst, speaker)


def find_mpg(dst: Path, speaker: str, stem: str) -> Path | None:
    direct = dst / "source" / speaker / speaker / f"{stem}.mpg"
    if direct.is_file():
        return direct
    matches = list((dst / "source" / speaker).rglob(f"{stem}.mpg"))
    return matches[0] if matches else None


def find_align(dst: Path, speaker: str, stem: str) -> Path | None:
    direct = dst / "align" / speaker / "align" / f"{stem}.align"
    if direct.is_file():
        return direct
    matches = list((dst / "align" / speaker).rglob(f"{stem}.align"))
    return matches[0] if matches else None


def build_manifest(dst: Path, speakers: list[str] | None = None) -> list[dict]:
    wanted = speakers or training_speakers()
    rows = []
    for speaker in wanted:
        if speaker in HOLD_OUT or speaker in MISSING_VIDEO:
            continue
        aligns = sorted((dst / "align" / speaker).rglob("*.align"))
        split = "val" if speaker in VAL_SPEAKERS else "train"
        for align in aligns:
            stem = align.stem
            mpg = find_mpg(dst, speaker, stem)
            if mpg is None:
                continue
            text = transcript(align)
            if not text:
                continue
            rows.append({
                "video_path": str(mpg.resolve()),
                "transcript": text,
                "language": "en",
                "speaker_id": speaker,
                "license": LICENSE,
                "provenance_id": PROVENANCE_ID,
                "split": split,
                "clip_id": f"{speaker}_{stem}",
            })
    return rows


def dump_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("download")
    d.add_argument("dst", type=Path)
    d.add_argument("--speakers", nargs="*", default=None)
    m = sub.add_parser("manifest")
    m.add_argument("dst", type=Path)
    m.add_argument("out", type=Path)
    m.add_argument("--speakers", nargs="*", default=None)
    args = p.parse_args()
    if args.command == "download":
        speakers = args.speakers or training_speakers()
        download(args.dst, speakers)
        print(json.dumps({"dst": str(args.dst), "speakers": speakers}))
        return 0
    rows = build_manifest(args.dst, args.speakers)
    dump_jsonl(args.out, rows)
    print(json.dumps({"rows": len(rows), "out": str(args.out),
                      "speakers": sorted({r["speaker_id"] for r in rows})}))
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
