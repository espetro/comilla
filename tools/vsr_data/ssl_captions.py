# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy>=2,<3"]
# ///
"""Caption backfill for the unlabeled SSL pool.

The English fetch contract keeps caption text when it exists, even on SSL rows. The SSL
miner is caption-free on purpose: a caption request would slow the crop lane down and
put more requests on YouTube during the run that matters. So captions are a second,
slower pass over the same videos, run after a wave lands.

`fetch` walks the pool's videos, asks YouTube for the English caption track subs-only,
and writes one sidecar row per video:

    video_id, caption_kind (subs|auto), caption_sha256, cues, text path, retrieved_utc

`attach` copies caption_kind and caption_sha256 onto the pool manifest rows of the
videos that have a track. It takes the pool lock, so it cannot race a live miner.

    uv run tools/vsr_data/ssl_captions.py fetch --pool POOL --work WORK [--limit 50]
    uv run tools/vsr_data/ssl_captions.py attach --pool POOL

A bot check stops the lane instead of being retried: the whole client is being refused,
and hammering it would put the mining seats at risk too.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crop_video as cv  # noqa: E402
import youtube_fetch as yf  # noqa: E402

SIDECAR = "captions-youtube.jsonl"
VIDEO_SIDECAR = "captions-by-video.jsonl"
CLIP_SIDECAR = "captions.jsonl"
MANIFEST = "pool_manifest.jsonl"
DEFAULT_POOL = Path("/Volumes/sddhub/agents/comilla-datasets/comilla-ssl-pool")
DEFAULT_SLEEP = (2.0, 4.0)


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


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pool_videos(pool: Path) -> list[str]:
    """Every video the pool has a clip from, in first-seen order."""
    seen: list[str] = []
    known: set[str] = set()
    for row in jsonl(pool / MANIFEST):
        vid = str(row.get("video_id") or "")
        if vid and vid not in known:
            known.add(vid)
            seen.append(vid)
    return seen


def fetch_one(video_id: str, work: Path, lang: str) -> dict:
    """Fetch the English caption track of one video. Returns the sidecar row."""
    row: dict = {"video_id": video_id, "retrieved_utc":
                 datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    info_path = work / "info" / f"{video_id}.json"
    try:
        info, _ = yf.video_info_youtube(video_id, info_path)
    except yf.Blocked as blocked:
        row["status"] = blocked.kind
        row["reason"] = str(blocked)
        row["fatal"] = True
        return row
    except Exception as exc:  # noqa: BLE001 - the row records why, the lane continues
        row["status"] = "failed"
        row["reason"] = f"info: {exc}"[:300]
        return row
    track = yf.pick_caption_track(info, lang)
    if not track:
        row["status"] = "no_track"
        row["reason"] = f"no {lang} caption track"
        return row
    kind, fmt = track
    try:
        cues, filename = yf.fetch_cues(yf.watch_urls(video_id), work, video_id, kind, fmt, lang)
    except yf.Blocked as blocked:
        row["status"] = blocked.kind
        row["reason"] = str(blocked)
        row["fatal"] = True
        return row
    except Exception as exc:  # noqa: BLE001
        row["status"] = "failed"
        row["reason"] = f"captions: {exc}"[:300]
        return row
    caption_file = work / "captions" / filename
    raw = caption_file.read_bytes() if caption_file.is_file() else b""
    text = " ".join(cue.text for cue in cues)
    text_path = work / "text" / f"{video_id}.en.txt"
    text_path.parent.mkdir(parents=True, exist_ok=True)
    text_path.write_text(text, encoding="utf-8")
    row.update({
        "status": "ok",
        "caption_kind": kind,
        "caption_format": fmt,
        "caption_file": str(caption_file),
        "caption_sha256": sha256_bytes(raw),
        "caption_text_sha256": sha256_bytes(text.encode("utf-8")),
        "caption_text_path": str(text_path),
        "caption_chars": len(text),
        "cues": len(cues),
    })
    return row


def cmd_corpus(args: argparse.Namespace) -> int:
    """Rebuild the corpus-transcript caption sidecar from the candidate files.

    The YouTube-Commons candidate files already carry a transcript per video.
    That text is the caption for the pool rows of that video: it needs no
    request to YouTube, so it costs the mining lane nothing. The sidecar is
    derived data, so it is rewritten from scratch on every run.
    """
    pool = args.pool.resolve()
    wanted = set(pool_videos(pool))
    found: dict[str, dict] = {}
    for source in sorted(args.corpus_dir.glob(args.corpus_glob)):
        for row in jsonl(source):
            vid = str(row.get("video_id") or "")
            if not vid or vid not in wanted or vid in found:
                continue
            text = str(row.get("text") or "")
            if not text.strip():
                continue
            text_path = pool / "captions" / f"{vid}.txt"
            text_path.parent.mkdir(parents=True, exist_ok=True)
            text_path.write_text(text, encoding="utf-8")
            found[vid] = {
                "video_id": vid,
                "caption_kind": "corpus-transcript",
                "caption_sha256": sha256_bytes(text.encode("utf-8")),
                "caption_chars": len(text),
                "caption_source": str(source),
                "caption_text_path": str(text_path),
                "caption_language": row.get("transcription_language") or row.get("original_language"),
                "channel_id": row.get("channel_id"),
                "license": row.get("license"),
                "has_cue_timings": False,
            }
    out = pool / VIDEO_SIDECAR
    cv.atomic_jsonl(out, [found[vid] for vid in sorted(found)])
    print(f"corpus captions: {len(found)}/{len(wanted)} pool videos have a transcript", flush=True)
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    pool = args.pool.resolve()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    (work / "info").mkdir(exist_ok=True)
    (work / "captions").mkdir(exist_ok=True)
    (work / "text").mkdir(exist_ok=True)
    sidecar = pool / SIDECAR
    known = {str(r.get("video_id")) for r in jsonl(sidecar)}
    videos = [v for v in pool_videos(pool) if v not in known]
    if args.shard:
        index, _, count = args.shard.partition("/")
        videos = [v for i, v in enumerate(videos) if i % int(count) == int(index)]
    if args.limit:
        videos = videos[:args.limit]
    print(f"caption backfill: {len(videos)} videos to try", flush=True)
    rng = random.Random(args.seed)
    done = 0
    for video_id in videos:
        row = fetch_one(video_id, work, args.lang)
        cv.append_jsonl(sidecar, row)
        done += 1
        print(f"{done}/{len(videos)} {video_id} {row.get('status')} "
              f"{row.get('caption_kind') or ''} {row.get('reason') or ''}", flush=True)
        if row.get("fatal"):
            print(f"lane stopped: {row.get('reason')}", file=sys.stderr, flush=True)
            return 3
        if args.max_minutes and time.monotonic() - args.started > args.max_minutes * 60:
            print(f"time budget spent after {done} videos", flush=True)
            return 0
        time.sleep(rng.uniform(*args.sleep))
    return 0


def caption_index(pool: Path) -> dict[str, dict]:
    """Caption metadata per video, from every sidecar the pool carries.

    The corpus lane writes one row per video (captions-by-video.jsonl) and one row
    per clip (captions.jsonl). The YouTube lane writes cue-timed tracks
    (captions-youtube.jsonl). A cue-timed track wins over a corpus transcript
    because it carries timings a pseudo-labeller can align against.
    """
    index: dict[str, dict] = {}
    for row in jsonl(pool / VIDEO_SIDECAR):
        vid = str(row.get("video_id") or "")
        if vid:
            index[vid] = row
    for row in jsonl(pool / CLIP_SIDECAR):
        vid = str(row.get("video_id") or "")
        if not vid or vid in index:
            continue
        index[vid] = {
            "video_id": vid,
            "caption_kind": row.get("caption_kind"),
            "caption_sha256": row.get("caption_sha256"),
            "caption_chars": row.get("caption_chars"),
            "caption_source": row.get("caption_source"),
            "has_cue_timings": row.get("has_cue_timings"),
        }
    for row in jsonl(pool / SIDECAR):
        vid = str(row.get("video_id") or "")
        if not vid or row.get("status") != "ok":
            continue
        index[vid] = {
            "video_id": vid,
            "caption_kind": row.get("caption_kind"),
            "caption_sha256": row.get("caption_sha256"),
            "caption_chars": row.get("caption_chars"),
            "caption_source": row.get("caption_file"),
            "caption_text_path": row.get("caption_text_path"),
            "has_cue_timings": True,
        }
    return index


def cmd_attach(args: argparse.Namespace) -> int:
    """Copy caption_kind and caption_sha256 onto the pool manifest rows."""
    pool = args.pool.resolve()
    captions = caption_index(pool)
    if not captions:
        print("no caption sidecar rows", flush=True)
        return 0
    lock = pool / ".lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        rows = list(jsonl(pool / MANIFEST))
        touched = 0
        for row in rows:
            cap = captions.get(str(row.get("video_id") or ""))
            if not cap:
                continue
            if row.get("caption_kind") == cap.get("caption_kind") and \
                    row.get("caption_sha256") == cap.get("caption_sha256") and \
                    row.get("caption_text_path") == cap.get("caption_text_path"):
                continue
            row["caption_kind"] = cap.get("caption_kind")
            row["caption_sha256"] = cap.get("caption_sha256")
            row["caption_chars"] = cap.get("caption_chars")
            row["caption_source"] = cap.get("caption_source")
            row["caption_text_path"] = cap.get("caption_text_path")
            row["has_cue_timings"] = bool(cap.get("has_cue_timings"))
            touched += 1
        if touched:
            cv.atomic_jsonl(pool / MANIFEST, rows)
    print(f"attached captions to {touched} pool rows", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="fetch caption tracks for pool videos")
    fetch.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    fetch.add_argument("--work", type=Path,
                       default=Path("/Volumes/sddhub/agents/tmp/vsr-en-ssl-captions"))
    fetch.add_argument("--lang", default="en")
    fetch.add_argument("--limit", type=int, default=0, help="max videos this pass")
    fetch.add_argument("--shard", default="", help="I/N: take every Nth pending video")
    fetch.add_argument("--sleep", type=float, nargs=2, default=list(DEFAULT_SLEEP))
    fetch.add_argument("--max-minutes", type=float, default=0)
    fetch.add_argument("--seed", type=int, default=0)

    attach = sub.add_parser("attach", help="copy caption metadata onto pool rows")
    attach.add_argument("--pool", type=Path, default=DEFAULT_POOL)

    corpus = sub.add_parser("corpus", help="rebuild the corpus-transcript caption sidecar")
    corpus.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    corpus.add_argument("--corpus-dir", type=Path,
                        default=Path("/Volumes/sddhub/agents/tmp/comilla-yt-bulk"))
    corpus.add_argument("--corpus-glob", default="ranked-*.jsonl")

    args = parser.parse_args(argv)
    args.started = time.monotonic()
    args.sleep = tuple(args.sleep) if hasattr(args, "sleep") else DEFAULT_SLEEP
    if args.command == "fetch":
        return cmd_fetch(args)
    if args.command == "corpus":
        return cmd_corpus(args)
    return cmd_attach(args)


if __name__ == "__main__":
    raise SystemExit(main())
