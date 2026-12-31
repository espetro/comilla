# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Run bounded, resumable YouTube fetch -> face-crop -> cleanup waves.

    uv run tools/vsr_data/bulk_wave.py CANDIDATES WORK_DIR DATA_ROOT BATCH \
        --max-videos 240 --chunk 24 --windows-per-video 3

All network access remains in youtube_fetch.py, with its default 4-8 s jitter
between yt-dlp calls. A chunk is cropped before its downloaded section videos
are deleted. Accepted crops are permanent; rejected sections are discarded.
Every long-running invocation should be a coordinate job, not an ad-hoc job.
The runner returns 75 without fetching when DATA_ROOT has under --min-free-gib.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()] if path.exists() else []


def free_gib(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / (1024 ** 3)


def require_space(path: Path, minimum: float) -> None:
    available = free_gib(path)
    if available < minimum:
        raise RuntimeError(f"disk pause: {available:.2f} GiB free at {path}, need {minimum:.2f}")


def run(command: list[str]) -> None:
    print("bulk-wave command: " + json.dumps(command), file=sys.stderr, flush=True)
    subprocess.run(command, cwd=REPO, check=False)


def crop_pending(work: Path, data_root: Path, batch: str, min_free: float) -> int:
    """Crop source sections still on disk, then remove only those sections."""
    out = data_root / batch
    accepted = {row["clip_id"] for row in jsonl(out / "manifest.jsonl")}
    pending = []
    for row in jsonl(work / "manifest.jsonl"):
        source = work / row["video_path"]
        if source.is_file() and row["clip_id"] not in accepted:
            pending.append(row)
    if not pending:
        return 0
    require_space(data_root, min_free)
    pending_path = work / "crop-pending.jsonl"
    tmp = pending_path.with_name(f".crop-pending.{os.getpid()}.tmp")
    tmp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pending),
                   encoding="utf-8")
    tmp.replace(pending_path)
    command = ["uv", "run", "tools/vsr_data/crop_video.py", str(pending_path), str(out)]
    print("bulk-wave command: " + json.dumps(command), file=sys.stderr, flush=True)
    done = subprocess.run(command, cwd=REPO, check=False)
    if done.returncode:
        print(f"bulk-wave: crop failed ({done.returncode}); retaining {len(pending)} sections",
              file=sys.stderr, flush=True)
        return done.returncode
    # Never remove anything except a section explicitly named by this work
    # ledger. Do not follow arbitrary video_path values outside the work dir.
    video_dir = (work / "videos").resolve()
    for row in pending:
        source = (work / row["video_path"]).resolve()
        if source.is_file() and source.parent == video_dir:
            source.unlink()
    return 0


def wave(args: argparse.Namespace) -> int:
    try:
        require_space(args.data_root, args.min_free_gib)
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        return 75
    for offset in range(0, args.max_videos, args.chunk):
        try:
            require_space(args.data_root, args.min_free_gib)
        except RuntimeError as error:
            print(str(error), file=sys.stderr)
            return 75
        count = min(args.chunk, args.max_videos - offset)
        command = ["uv", "run", "tools/vsr_data/youtube_fetch.py",
                   str(args.candidates), str(args.work), "--resume",
                   "--max-videos", str(count), "--windows-per-video", str(args.windows_per_video),
                   "--sleep", str(args.sleep[0]), str(args.sleep[1])]
        if args.face_prefilter is not None:
            command += ["--face-prefilter", str(args.face_prefilter)]
        print("bulk-wave command: " + json.dumps(command), file=sys.stderr, flush=True)
        result = subprocess.run(command, cwd=REPO, check=False)
        # A fetch can return 1 after a complete chunk of failed downloads;
        # earlier rows may still have produced sections, so crop them first.
        cropped = crop_pending(args.work, args.data_root, args.batch, args.min_free_gib)
        if cropped:
            return cropped
        if result.returncode:
            return result.returncode
        print(f"bulk-wave: completed chunk {offset // args.chunk + 1} ({count} new candidates)",
              file=sys.stderr, flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("batch")
    parser.add_argument("--max-videos", type=int, default=240)
    parser.add_argument("--chunk", type=int, default=24)
    parser.add_argument("--windows-per-video", type=int, default=3)
    parser.add_argument("--sleep", type=float, nargs=2, default=[4.0, 8.0], metavar=("MIN", "MAX"))
    parser.add_argument("--face-prefilter", type=float, default=None, metavar="THRESHOLD",
                        help="pass --face-prefilter through to youtube_fetch.py")
    parser.add_argument("--min-free-gib", type=float, default=5.0)
    args = parser.parse_args(argv)
    if args.max_videos <= 0 or args.chunk <= 0 or args.windows_per_video <= 0:
        parser.error("video, chunk and window counts must be positive")
    if args.sleep[0] < 4 or args.sleep[1] < args.sleep[0]:
        parser.error("keep YouTube pacing at --sleep >= 4 seconds, with MIN <= MAX")
    args.work = args.work.resolve()
    args.data_root = args.data_root.resolve()
    try:
        return wave(args)
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        return 75
    except subprocess.CalledProcessError as error:
        return error.returncode


if __name__ == "__main__":
    raise SystemExit(main())
