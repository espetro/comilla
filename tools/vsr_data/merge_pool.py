"""Merge a pool harvested on another machine into the shared pool.

The offload host keeps its own pool because the shared volume is not mounted
there. This tool copies the media of the rows that are new to the shared pool
and appends their manifest rows and miner report rows, so the hour recount
picks them up. It is idempotent: a clip that is already in the shared pool is
skipped, and a rerun over the same source pool changes nothing.

Usage:
  uv run tools/vsr_data/merge_pool.py SOURCE_POOL SHARED_POOL [--dry-run]
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

MANIFEST = "pool_manifest.jsonl"
REPORT = "videos.jsonl"
MIN_MEDIA_BYTES = 1024


def jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


@contextlib.contextmanager
def locked(pool: Path):
    """The same exclusive hold the miners take on the manifest and the report.

    The caption attach rewrites the whole manifest, so a merge that appends
    without the lock would lose rows or interleave with that rewrite.
    """
    with (pool / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def media_ok(path: Path) -> bool:
    """The media has to be readable, or the crop would poison the training set."""
    try:
        if path.stat().st_size < MIN_MEDIA_BYTES:
            return False
    except OSError:
        return False
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=codec_name", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0 and bool(out.stdout.strip())


def merge(source: Path, shared: Path, dry_run: bool) -> int:
    source_manifest = source / MANIFEST
    if not source_manifest.is_file():
        print(f"no manifest in {source}", file=sys.stderr)
        return 1

    shared_manifest = shared / MANIFEST
    shared_report = shared / REPORT
    source_rows = jsonl(source_manifest)
    source_report = jsonl(source / REPORT)

    with locked(shared):
        known_clips = {row.get("clip_id") for row in jsonl(shared_manifest)}
        known_videos = {row.get("video_id") for row in jsonl(shared_report)}

        added_rows: list[dict] = []
        copied = 0
        rejected: list[str] = []
        for row in source_rows:
            clip_id = row.get("clip_id")
            if not clip_id or clip_id in known_clips:
                continue
            relative = row.get("video_path")
            if not relative:
                continue
            origin = source / relative
            target = shared / relative
            if not media_ok(origin):
                rejected.append(str(clip_id))
                continue
            if not dry_run:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(origin, target)
                for suffix in (".flac", ".wav"):
                    audio = origin.with_suffix(suffix)
                    if audio.is_file():
                        shutil.copy2(audio, target.with_suffix(suffix))
            copied += 1
            added_rows.append(row)

        added_report = []
        for row in source_report:
            video_id = row.get("video_id")
            if not video_id or video_id in known_videos:
                continue
            added_report.append(row)

        if not dry_run:
            with shared_manifest.open("a", encoding="utf-8") as handle:
                for row in added_rows:
                    handle.write(json.dumps(row) + "\n")
            with shared_report.open("a", encoding="utf-8") as handle:
                for row in added_report:
                    handle.write(json.dumps(row) + "\n")

    print(json.dumps({
        "source_manifest_rows": len(source_rows),
        "clips_copied": copied,
        "manifest_rows_added": len(added_rows),
        "report_rows_added": len(added_report),
        "rejected_media": len(rejected),
        "dry_run": dry_run,
    }))
    for clip_id in rejected[:10]:
        print(f"rejected unreadable media: {clip_id}", file=sys.stderr)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_pool", type=Path)
    parser.add_argument("shared_pool", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    source = args.source_pool.resolve()
    shared = args.shared_pool.resolve()
    if not shared.is_dir():
        print(f"shared pool {shared} is not a directory", file=sys.stderr)
        return 1
    return merge(source, shared, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
