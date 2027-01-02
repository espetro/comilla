# /// script
# requires-python = "==3.12.*"
# dependencies = ["mediapipe==1.5.0", "numpy>=2,<3", "sentencepiece>=0.2,<0.3"]
# ///
"""ssl_pool.py `mine` with downloads running ahead of cropping, and a d1-2b look at each video.

    uv run tools/vsr_data/ssl_async.py sources.jsonl [POOL_DIR] [--shard 0/3] [--gate shadow]

One downloader and one miner per process, joined by a bounded queue, so the next download
overlaps the current crop without asking YouTube for videos any faster than they are mined.
Scale with --shard, one process per public IP and machine budget. Pool rows, locks and
reports are ssl_pool.py's own, so both miners can share a pool.

The gate asks d1-2b about a few frames of each download. "shadow" (default) only records
the answers in WORK/gate.jsonl beside what the video then yielded; "skip" drops videos whose
best frame scores under --gate-threshold; "off" asks nothing. An unreachable model never
drops a video.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import random
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crop_video as cv  # noqa: E402
import ssl_pool as sp  # noqa: E402
import youtube_fetch as yf  # noqa: E402

D1_URL = "http://127.0.0.1:1234/v1/systemone"
QUESTIONS = {
    "usable": {"type": "noul", "instructions": "Is there exactly one speaker facing the camera, "
                                               "large and clear enough to read their lips?"},
    "screen": {"type": "noul", "instructions": "Is this frame a slide, document or computer "
                                               "screen, with no person filmed by a camera?"},
}


def frame_jpeg(source: Path, at: float) -> bytes:
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{at:.3f}", "-i", str(source), "-frames:v", "1",
         "-vf", "scale=512:-2", "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
        capture_output=True, timeout=120).stdout


def ask_d1(image: bytes, attempts: int = 3) -> dict:
    body = {"model": "d1-2b", "state": "A frame from an online video.", "questions": QUESTIONS,
            "images": ["data:image/jpeg;base64," + base64.b64encode(image).decode()]}
    request = urllib.request.Request(D1_URL, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)["answers"]
        except OSError:  # LM Studio answers 504 under load
            if attempt + 1 == attempts:
                raise
            time.sleep(5 * (attempt + 1))
    raise ValueError("attempts must be positive")


def look(source: Path, frames: int) -> dict:
    """Best "usable" and mean "screen" over evenly spaced frames; {"error": ...} on failure."""
    try:
        duration = cv.media_duration(source)
        answers = []
        for index in range(frames):
            image = frame_jpeg(source, duration * (index + 0.5) / frames)
            if image:
                answers.append(ask_d1(image))
        usable = [a["usable"]["noul"] for a in answers]
        screen = [a["screen"]["noul"] for a in answers]
        if not usable:
            return {"error": "no frames"}
        return {"frames": len(usable), "usable_max": round(max(usable), 4),
                "usable_mean": round(sum(usable) / len(usable), 4),
                "screen_mean": round(sum(screen) / len(screen), 4)}
    except Exception as error:  # the gate is advisory: anything wrong with it keeps the video
        return {"error": str(error)[:200]}


def discard(work: Path, video_id: str) -> None:
    for partial in work.glob("*"):
        if partial.name.startswith(f"{video_id}."):
            partial.unlink()


async def downloads(args, pool: Path, work: Path, rows: list[dict], queue: asyncio.Queue) -> int:
    """Feeds (row, fetch, source) to the miner. Returns the exit code the run should end with."""
    failures, attempted, code = 0, 0, 0
    started = time.monotonic()
    for row in rows:
        if sp.mine_budget_hit(attempted, args.max_videos, started, args.max_minutes):
            break
        try:
            sp.require_volumes(pool, work)
        except cv.Skip as error:
            print(f"disk pause: {error}", file=sys.stderr)
            code = 75
            break
        if sp.free_gib(pool) < args.min_free_gib:
            print(f"disk pause: under {args.min_free_gib} GiB free at {pool}", file=sys.stderr)
            code = 75
            break
        attempted += 1
        local = row.get("video_path")
        fetch = None
        if local:
            source = args.sources.parent / local
        else:
            await asyncio.sleep(random.uniform(*yf.DEFAULT_SLEEP))
            fetch = await asyncio.to_thread(sp.download_result, row["video_id"], work)
            source = fetch.source
        if source is not None and source.is_file():
            failures = 0
        elif not local and (fetch is None or fetch.kind != "unavailable"):
            failures += 1
        await queue.put((row, fetch, source))
        if failures >= args.max_fetch_failures:
            print(f"{args.max_fetch_failures} downloads failed in a row (rate limit?); stopping",
                  file=sys.stderr)
            code = 75
            break
    await queue.put(None)
    return code


async def miner(args, pool: Path, work: Path, queue: asyncio.Queue, landmarks, executor,
                thread: ThreadPoolExecutor) -> list[dict]:
    loop = asyncio.get_running_loop()
    reports = []
    while (item := await queue.get()) is not None:
        row, fetch, source = item
        report = {"video_id": row["video_id"], "status": "failed"}
        if fetch is not None and fetch.kind:
            report["fetch"] = fetch.kind
            report["reason"] = f"fetch {fetch.kind}: {fetch.error}"[:200]
        new, gate = [], None
        try:
            if source is not None and source.is_file():
                if args.gate != "off":
                    gate = await asyncio.to_thread(look, source, args.gate_frames)
                if args.gate == "skip" and gate.get("usable_max", 1.0) < args.gate_threshold:
                    report["status"] = "gated"  # not retried; ssl_pool.py mine would retry it
                    report["reason"] = f"gate: best frame {gate['usable_max']}"
                else:
                    new, report = await loop.run_in_executor(
                        thread, lambda: sp.mine_video(row, source, pool, landmarks, work=work,
                                                      executor=executor))
        except (cv.Skip, subprocess.CalledProcessError) as error:
            report["reason"] = str(error)[:200]
        finally:
            if not row.get("video_path"):  # only ever delete what this run downloaded
                discard(work, row["video_id"])
        if gate is not None:
            with (work / "gate.jsonl").open("a") as log:
                log.write(json.dumps({"video_id": row["video_id"], "mode": args.gate, **gate,
                                      "status": report["status"],
                                      "pool_s": report.get("pool_s"),
                                      "duration_s": report.get("duration_s")}) + "\n")
        reports = sp.record(pool, new, report)
        sp.log_drop(work, report, new)
        print(json.dumps(report), file=sys.stderr, flush=True)
    return reports


def pending(args, pool: Path) -> list[dict]:
    """This shard's rows that may be mined and have not been."""
    statuses = sp.corpus_statuses(args.register)
    with sp.locked(pool):
        latest = {r["video_id"]: r for r in sp.jsonl(pool / sp.REPORT)}
    index, count = args.shard
    rows = []
    for row in sp.jsonl(args.sources)[index::count]:
        if reason := sp.usable(row, statuses):
            print(f"skip {row.get('video_id')}: {reason}", file=sys.stderr)
            continue
        last = latest.get(row["video_id"], {})
        if last.get("status") in ("done", "gated"):
            continue
        if last.get("fetch") == "unavailable" and not args.retry_terminal:
            continue
        rows.append(row)
    return rows


async def run(args, landmarks, executor) -> int:
    pool = args.pool.resolve()
    pool.mkdir(parents=True, exist_ok=True)
    work = (args.work or pool / "downloads").resolve()
    work.mkdir(parents=True, exist_ok=True)
    rows = pending(args, pool)
    queue: asyncio.Queue = asyncio.Queue(maxsize=args.prefetch)
    # MediaPipe stays on one thread for the whole run.
    with ThreadPoolExecutor(1) as thread:
        async with asyncio.TaskGroup() as group:
            fetching = group.create_task(downloads(args, pool, work, rows, queue))
            mining = group.create_task(
                miner(args, pool, work, queue, landmarks, executor, thread))
    print(json.dumps(sp.summary(mining.result())))
    return fetching.result()


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sources", type=Path, help="JSONL; rows with video_path are not downloaded")
    p.add_argument("pool", type=Path, nargs="?", default=sp.DEFAULT_POOL)
    p.add_argument("--work", type=Path, help="downloads; default POOL_DIR/downloads")
    p.add_argument("--shard", type=sp.shard, default=(0, 1))
    p.add_argument("--max-videos", type=int, default=500)
    p.add_argument("--max-minutes", type=float, default=720.0)
    p.add_argument("--crop-workers", type=sp.crop_workers, default=1)
    p.add_argument("--max-fetch-failures", type=int, default=3)
    p.add_argument("--retry-terminal", action="store_true")
    p.add_argument("--min-free-gib", type=float, default=8.0)
    p.add_argument("--model-cache", type=Path, default=Path.home() / ".cache" / "comilla")
    p.add_argument("--register", type=Path, default=sp.REGISTER)
    p.add_argument("--prefetch", type=int, default=1, help="downloads waiting for the miner")
    p.add_argument("--gate", choices=("off", "shadow", "skip"), default="shadow")
    p.add_argument("--gate-frames", type=int, default=8)
    p.add_argument("--gate-threshold", type=float, default=0.2)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.prefetch < 1 or args.gate_frames < 1:
        raise SystemExit("--prefetch and --gate-frames must be at least 1")
    model = cv.model_path(args.model_cache)
    landmarks = cv.Landmarks(model)
    if args.crop_workers > 1:
        with sp.crop_pool(args.crop_workers, model) as executor:
            return asyncio.run(run(args, landmarks, executor))
    return asyncio.run(run(args, landmarks, None))


if __name__ == "__main__":
    sys.exit(main())
