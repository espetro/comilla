# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Write the auto_avsr label list for the unlabeled SSL pool.

    uv run tools/vsr_data/pool_labels.py POOL_DIR OUT_CSV [--split train]

The SSL pool holds 96x96 25 fps AV1 crops with a same-stem 16 kHz FLAC beside
them. The label file is the list the loader walks: dataset, path relative to
the dataset directory, frames, and an empty token column (the objective is
self-supervised, so there is no text).

    youtube-commons,youtube-commons_ssl_video/<clip>.mp4,394,

Only clips whose crop and audio both exist are listed. A clip that is still
being written is left out rather than listed with a missing file, so the list
is a snapshot of what a training run can actually read.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DATASET = "youtube-commons"
SUBDIR = "youtube-commons_ssl_video"


def jsonl(path: Path):
    if not path.is_file():
        return
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pool", type=Path, help="pool dir with pool_manifest.jsonl")
    parser.add_argument("out", type=Path, help="label csv to write")
    parser.add_argument("--split", default="train")
    args = parser.parse_args(argv)

    pool = args.pool.resolve()
    rows = list(jsonl(pool / "pool_manifest.jsonl"))
    lines: list[str] = []
    seen: set[str] = set()
    missing = 0
    for row in rows:
        relative = str(row.get("video_path") or "")
        if not relative or not relative.endswith(".mp4"):
            continue
        clip = relative.rsplit("/", 1)[-1]
        if clip in seen:
            continue
        crop = pool / relative
        audio = crop.with_suffix(".flac")
        if not audio.is_file():
            audio = crop.with_suffix(".wav")
        if not crop.is_file() or not audio.is_file():
            missing += 1
            continue
        seen.add(clip)
        frames = int(row.get("frames") or 0)
        lines.append(f"{DATASET},{relative.split('/', 1)[1]},{frames},")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    print(json.dumps({"clips": len(lines), "skipped_incomplete": missing,
                      "out": str(args.out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
