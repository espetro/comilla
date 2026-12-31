# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Durable fetch -> crop -> STT harvest with an audit ledger.

    uv run tools/vsr_data/harvest_queue.py add    WORK candidates.jsonl
    uv run tools/vsr_data/harvest_queue.py run    WORK --lang es --asr-bin B --model M
    uv run tools/vsr_data/harvest_queue.py report WORK

WORK/harvest.sqlite holds the queue and an append-only event table, so a killed run
resumes where it stopped and every drop has a recorded reason. One thread fetches (one
YouTube client, paced by youtube_fetch's jitter) while another crops and transcribes.
A failed video is retried with exponential backoff. A bot check or 429 pauses all
fetching, doubling each time, and the run gives up after --max-blocks in a row.
Run it as a coordinate job.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import youtube_fetch as yf

REPO = Path(__file__).resolve().parents[2]

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  video_id TEXT PRIMARY KEY, row TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'pending',
  attempts INTEGER NOT NULL DEFAULT 0, not_before REAL NOT NULL DEFAULT 0, manifest TEXT);
CREATE TABLE IF NOT EXISTS events (
  ts REAL NOT NULL, video_id TEXT, clip_id TEXT, stage TEXT NOT NULL,
  outcome TEXT NOT NULL, reason TEXT, seconds REAL, detail TEXT);
"""

# Small closed-class word lists: enough to tell which language a transcript came out in.
FUNCTION_WORDS = {
    "en": set("the and is of to you that it we this for are with have what not so on be my".split()),
    "es": set("de que la el en y a los se no un una es por con para lo las como pero".split()),
}


def spoken_language(text: str) -> str:
    words = re.findall(r"[^\W\d_]+", text.lower())
    counts = {lang: sum(w in known for w in words) for lang, known in FUNCTION_WORDS.items()}
    best = max(counts, key=lambda lang: counts[lang])
    return best if list(counts.values()).count(counts[best]) == 1 else "unclear"


def diagnose(row: dict) -> str:
    """Why an asr_validate verdict row did not pass, in one label."""
    if row["verdict"] == "pass":
        return "ok"
    reasons = row.get("reasons") or []
    if row["verdict"] == "no_media":
        return "no_media"
    if "no_speech" in reasons:
        return "no_speech"
    if "boundary" in reasons:
        return "boundary_words"
    if reasons == ["annotation_in_caption"]:
        return "annotation_in_caption"
    heard = spoken_language(row.get("asr_text", ""))
    wanted = row.get("language", "en")
    if wanted in FUNCTION_WORDS and heard not in (wanted, "unclear"):
        written = spoken_language(row.get("caption", ""))
        return "asr_language_drift" if written == wanted else "caption_other_language"
    if row.get("asr_words", 0) < 0.6 * row.get("caption_words", 0):
        return "asr_heard_much_less"
    return "word_differences_large" if row["verdict"] == "reject" else "word_differences_small"


class Ledger:
    """Queue plus event log. One connection per thread."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.db = sqlite3.connect(path, timeout=60, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)

    def event(self, stage: str, outcome: str, *, video_id=None, clip_id=None, reason=None,
              seconds=None, detail=None) -> None:
        self.db.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?,?)",
                        (time.time(), video_id, clip_id, stage, outcome, reason, seconds,
                         json.dumps(detail, ensure_ascii=False) if detail else None))

    def add(self, rows: list[dict]) -> int:
        before = self.db.total_changes
        for row in rows:
            if row.get("video_id"):
                self.db.execute("INSERT OR IGNORE INTO jobs (video_id, row) VALUES (?,?)",
                                (str(row["video_id"]), json.dumps(row, ensure_ascii=False)))
        return self.db.total_changes - before

    def claim(self, now: float) -> dict | None:
        found = self.db.execute("SELECT video_id, row FROM jobs WHERE state='pending' AND "
                                "not_before<=? ORDER BY rowid LIMIT 1", (now,)).fetchone()
        if not found:
            return None
        self.db.execute("UPDATE jobs SET state='fetching' WHERE video_id=?", (found[0],))
        return json.loads(found[1])

    def release(self, video_id: str) -> None:
        self.db.execute("UPDATE jobs SET state='pending' WHERE video_id=?", (video_id,))

    def settle_fetch(self, report: dict, *, now: float, max_attempts: int, backoff_s: float) -> None:
        video_id, manifest = str(report["video_id"]), report.pop("manifest", [])
        seconds = sum((report.get("timings_s") or {}).values())
        self.event("fetch", report["status"], video_id=video_id,
                   reason=report.get("reason"), seconds=seconds, detail=report)
        if report["status"] == "done":
            self.db.execute("UPDATE jobs SET state='fetched', manifest=? WHERE video_id=?",
                            (json.dumps(manifest, ensure_ascii=False), video_id))
        elif report["status"] == "skipped":
            self.db.execute("UPDATE jobs SET state='skipped' WHERE video_id=?", (video_id,))
        else:
            attempts = self.db.execute("SELECT attempts FROM jobs WHERE video_id=?",
                                       (video_id,)).fetchone()[0] + 1
            state = "failed" if attempts >= max_attempts else "pending"
            self.db.execute("UPDATE jobs SET state=?, attempts=?, not_before=? WHERE video_id=?",
                            (state, attempts, now + backoff_s * 2 ** (attempts - 1), video_id))

    def count(self, *states: str) -> int:
        marks = ",".join("?" * len(states))
        return self.db.execute(f"SELECT COUNT(*) FROM jobs WHERE state IN ({marks})",
                               states).fetchone()[0]


def fetch_loop(args, stop: threading.Event, status: dict) -> None:
    ledger, rng, blocks = Ledger(args.work / "harvest.sqlite"), random.Random(), 0
    fetch_args = argparse.Namespace(
        lang=args.lang, allow_original_mismatch=False, min_s=yf.DEFAULT_MIN_S,
        max_s=yf.DEFAULT_MAX_S, sleep=args.sleep, windows_per_video=args.windows_per_video,
        format="b[height<=480]/b", split="train", cache_dir=args.cache_dir,
        face_prefilter=args.face_prefilter, model_cache=args.model_cache)
    while not stop.is_set() and time.time() < args.deadline:
        if shutil.disk_usage(args.work).free < args.min_free_gib * 2**30:
            ledger.event("fetch", "stopped", reason="low disk")
            status["code"] = 75
            break
        row = ledger.claim(time.time())
        if row is None:
            if not ledger.count("pending"):
                break
            stop.wait(5)  # every pending video is backing off
            continue
        try:
            report = yf.fetch_row(row, args.work, fetch_args, rng)
        except yf.Blocked as error:
            ledger.release(str(row["video_id"]))
            blocks += 1
            pause = args.block_cooldown * 2 ** (blocks - 1)
            ledger.event("fetch", "blocked", video_id=str(row["video_id"]), reason=error.kind,
                         seconds=pause, detail={"message": str(error), "consecutive": blocks})
            if blocks >= args.max_blocks:
                ledger.event("fetch", "stopped", reason=f"{blocks} blocks in a row")
                status["code"] = 75
                break
            stop.wait(min(pause, max(0, args.deadline - time.time())))
            continue
        except Exception as error:  # noqa: BLE001 - one bad video must not end the run
            report = {"video_id": row["video_id"], "status": "failed",
                      "reason": f"{type(error).__name__}: {error}"[:300]}
        blocks = 0
        ledger.settle_fetch(report, now=time.time(), max_attempts=args.max_attempts,
                            backoff_s=args.backoff)
    status.setdefault("code", 0)


def run_tool(ledger: Ledger, stage: str, command: list[str]) -> int:
    """Run a sibling tool, keeping its full output on disk and its outcome in the ledger."""
    log = ledger.path.parent / f"{stage}.log"
    started = time.monotonic()
    with log.open("a", encoding="utf-8") as sink:
        sink.write(f"$ {' '.join(command)}\n")
        sink.flush()
        code = subprocess.run(command, cwd=REPO, stdout=sink, stderr=sink, check=False).returncode
    ledger.event(stage, "batch", reason=f"exit {code}", seconds=time.monotonic() - started,
                 detail={"log": str(log)})
    return code


def jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def process_batch(ledger: Ledger, args) -> int:
    """Crop and transcribe every fetched video. Returns how many videos it settled."""
    jobs = ledger.db.execute("SELECT video_id, manifest FROM jobs WHERE state='fetched'").fetchall()
    if not jobs:
        return 0
    rows = [row for _, manifest in jobs for row in json.loads(manifest)]
    data, batch = args.work / "data", args.work / "crop-batch.jsonl"
    batch.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                     encoding="utf-8")
    (data / "skipped.jsonl").unlink(missing_ok=True)
    code = run_tool(ledger, "crop", ["uv", "run", "tools/vsr_data/crop_video.py",
                                     str(batch), str(data),
                                     "--model-cache", str(args.model_cache)])
    accepted = {r["clip_id"]: r for r in jsonl(data / "manifest.jsonl")}
    skipped = {r["clip_id"]: r["reason"] for r in jsonl(data / "skipped.jsonl")}
    # crop_video exits 1 when nothing was ever accepted; that is a result, not a crash.
    if code and not all(r["clip_id"] in accepted or r["clip_id"] in skipped for r in rows):
        ledger.event("crop", "stopped", reason=f"crop_video exit {code}, batch kept for retry")
        return -1
    for row in rows:
        clip_id = row["clip_id"]
        ledger.event("crop", "accepted" if clip_id in accepted else "rejected",
                     video_id=row["video_id"], clip_id=clip_id, reason=skipped.get(clip_id))
        (args.work / row["video_path"]).unlink(missing_ok=True)

    new = [r["clip_id"] for r in rows if r["clip_id"] in accepted]
    if new:
        verdicts = args.work / "stt.jsonl"
        if run_tool(ledger, "stt", ["uv", "run", "tools/vsr_data/asr_validate.py", str(data),
                                    "--out", str(verdicts), "--resume",
                                    "--asr-bin", str(args.asr_bin), "--model", str(args.model)]):
            ledger.event("stt", "stopped", reason="asr_validate failed, batch kept for retry")
            return -1
        checked = {r["clip_id"]: r for r in jsonl(verdicts)}
        for clip_id in new:
            row = checked.get(clip_id, {"verdict": "no_media"})
            ledger.event("stt", row["verdict"], video_id=row.get("video_id"), clip_id=clip_id,
                         reason=diagnose(row), detail={k: row.get(k) for k in (
                             "core_mismatch", "mismatch", "caption_words", "asr_words",
                             "caption_kind", "caption", "asr_text", "asr_model")})
    ledger.db.executemany("UPDATE jobs SET state='done' WHERE video_id=?",
                          [(video_id,) for video_id, _ in jobs])
    return len(jobs)


def run(args) -> int:
    args.work = args.work.resolve()
    args.asr_bin, args.model = args.asr_bin.resolve(), args.model.resolve()
    args.model_cache = args.model_cache.resolve()
    ledger = Ledger(args.work / "harvest.sqlite")
    ledger.db.execute("UPDATE jobs SET state='pending' WHERE state='fetching'")  # killed mid-fetch
    stop = threading.Event()
    status: dict[str, int] = {}  # stays empty if the fetch thread crashes
    fetcher = threading.Thread(target=fetch_loop, args=(args, stop, status), daemon=True)
    fetcher.start()
    try:
        while True:
            alive = fetcher.is_alive()
            if not alive or ledger.count("fetched") >= args.batch_videos:
                if process_batch(ledger, args) < 0:
                    return 1
                if not alive:
                    break
            time.sleep(2)
    finally:
        stop.set()
    print(report_text(ledger))
    return status.get("code", 1)


def report_text(ledger: Ledger) -> str:
    lines = ["queue: " + json.dumps(dict(ledger.db.execute(
        "SELECT state, COUNT(*) FROM jobs GROUP BY state ORDER BY state")))]
    totals: dict[tuple[str, str, str], list[float]] = {}
    for stage, outcome, reason, seconds in ledger.db.execute(
            "SELECT stage, outcome, COALESCE(reason, ''), COALESCE(seconds, 0) FROM events"):
        # Reasons carry per-item numbers and ids; group them by shape.
        entry = totals.setdefault((stage, outcome, re.sub(r"\d+(\.\d+)?", "N", reason)[:110]), [0, 0])
        entry[0] += 1
        entry[1] += seconds
    for (stage, outcome, reason), (count, seconds) in sorted(
            totals.items(), key=lambda item: (item[0][0], -item[1][0])):
        lines.append(f"{stage:6} {outcome:9} {count:6.0f} {seconds:9.0f}s  {reason}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add")
    add.add_argument("work", type=Path)
    add.add_argument("candidates", type=Path, nargs="+")
    report = sub.add_parser("report")
    report.add_argument("work", type=Path)
    go = sub.add_parser("run")
    go.add_argument("work", type=Path)
    go.add_argument("--lang", required=True)
    go.add_argument("--asr-bin", type=Path, required=True)
    go.add_argument("--model", type=Path, required=True)
    go.add_argument("--cache-dir", type=Path)
    go.add_argument("--model-cache", type=Path, default=Path.home() / ".cache" / "comilla",
                    help="crop_video.py's face model cache")
    go.add_argument("--face-prefilter", type=float, default=None, metavar="THRESHOLD",
                    help="skip fetching a video when every candidate window's storyboard "
                         "exactly-one-face fraction is below THRESHOLD")
    go.add_argument("--windows-per-video", type=int, default=3)
    go.add_argument("--sleep", type=float, nargs=2, default=list(yf.DEFAULT_SLEEP))
    go.add_argument("--batch-videos", type=int, default=15)
    go.add_argument("--max-attempts", type=int, default=3)
    go.add_argument("--backoff", type=float, default=300, help="first retry delay, seconds")
    go.add_argument("--block-cooldown", type=float, default=900, help="first pause, seconds")
    go.add_argument("--max-blocks", type=int, default=3)
    go.add_argument("--max-seconds", type=float, default=8 * 3600)
    go.add_argument("--min-free-gib", type=float, default=5.0)
    args = parser.parse_args(argv)

    if args.command == "add":
        ledger = Ledger(args.work / "harvest.sqlite")
        rows = [row for path in args.candidates for row in jsonl(path)]
        print(f"added {ledger.add(rows)} of {len(rows)} candidates")
        return 0
    if args.command == "report":
        print(report_text(Ledger(args.work / "harvest.sqlite")))
        return 0
    if args.sleep[0] < 4 or args.sleep[1] < args.sleep[0]:
        parser.error("keep YouTube pacing at --sleep >= 4 seconds, with MIN <= MAX")
    args.deadline = time.time() + args.max_seconds
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
