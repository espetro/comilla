# /// script
# requires-python = "==3.12.*"
# dependencies = ["mediapipe==1.5.0", "numpy>=2,<3", "sentencepiece>=0.2,<0.3"]
# ///
"""Caption-free harvesting of unlabeled (mouth video, audio) pairs for SSL pretraining.

    uv run tools/vsr_data/ssl_pool.py sources DATA_ROOT BULK_DIR sources.jsonl
    uv run tools/vsr_data/ssl_pool.py candidates ranked.jsonl BULK_DIR new.jsonl
    uv run tools/vsr_data/ssl_pool.py mine sources.jsonl [POOL_DIR] [--shard 0/3]
    uv run tools/vsr_data/ssl_pool.py transcripts sources.jsonl [POOL_DIR]   # backfill

A video is cut wherever one large enough face is continuously on screen, probed at a
fixed interval, at most 16 s per segment. Segments go through crop_video.py's 96x96 crop
and 16 kHz wav extraction. Clip rows carry no transcript: they are unlabeled=true and live
in pool_manifest.jsonl, a name the labeled tools never read. Each YouTube video's timed
caption track is kept beside them in transcripts/<video_id>.json. Contract: README.md.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crop_video as cv  # noqa: E402
import youtube_fetch as yf  # noqa: E402
from bulk_wave import free_gib, jsonl  # noqa: E402
from register import REGISTER, corpus_statuses, dataset_name, is_accepted  # noqa: E402

# Internal disk: the pool is kept data and outgrows the external volume.
DEFAULT_POOL = Path.home() / "comilla-datasets" / "comilla-ssl-pool"
MANIFEST = "pool_manifest.jsonl"
REPORT = "videos.jsonl"
TRANSCRIPTS = "transcripts"
PROBE_S = 0.5
MIN_EYE_PX = 20.0  # eye-centre distance in source pixels; smaller faces upscale badly
MIN_SEGMENT_S = 2.0
MAX_SEGMENT_S = 15.9  # keeps the 25 fps resample within auto_avsr's 400 frames
MAX_FRAMES = 400
MIN_CORRELATION = 0.6  # between consecutive probes' colour histograms; below is a shot change


@dataclass(frozen=True)
class Probe:
    """One sampled frame: when, whether exactly one large face shows, and whether the
    picture changed shot since the previous probe."""

    time: float
    face: bool
    cut: bool = False


def segments(probes: list[Probe], *, min_s: float = MIN_SEGMENT_S,
             max_s: float = MAX_SEGMENT_S) -> list[tuple[float, float]]:
    """(start, end) spans of continuous face presence.

    A span runs from its first to its last probe with a face, so it never reaches into
    time that was not seen to hold one. A missing face or a shot change ends it. Spans over
    max_s are cut into equal parts; spans under min_s are dropped.
    """
    spans: list[list[float]] = []
    open_span = False
    for probe in probes:
        if not probe.face:
            open_span = False
        elif open_span and not probe.cut:
            spans[-1][1] = probe.time
        else:
            spans.append([probe.time, probe.time])
            open_span = True
    out = []
    for start, end in spans:
        length = end - start
        if length < min_s:
            continue
        parts = math.ceil(length / max_s - 1e-9)
        step = length / parts
        out.extend((start + i * step, start + (i + 1) * step) for i in range(parts))
    return out


def overlap_seconds(spans: list[tuple[float, float]], others: list[tuple[float, float]]) -> float:
    """Seconds of `spans` (disjoint) covered by the union of `others`."""
    merged: list[list[float]] = []
    for start, end in sorted(others):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return sum(max(0.0, min(b, d) - max(a, c)) for a, b in spans for c, d in merged)


def jumped(previous: np.ndarray, current: np.ndarray) -> bool:
    """True when the face moved or resized too much between probes to be the same shot."""
    eyes = [np.linalg.norm(points[1] - points[0]) for points in (previous, current)]
    moved = np.linalg.norm(current[2] - previous[2])
    return bool(moved > 2.0 * max(eyes) or max(eyes) > 1.6 * min(eyes))


def probe_video(path: Path, landmarks, interval: float = PROBE_S,
                min_eye: float = MIN_EYE_PX) -> list[Probe]:
    import cv2

    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not capture.isOpened() or not 1 <= fps <= 240:
        capture.release()
        raise cv.Skip("cannot open video or read its frame rate")
    probes, index, due = [], 0, 0.0
    histogram = anchors = None
    try:
        while capture.grab():
            now = index / fps
            index += 1
            if now + 1e-6 < due:
                continue
            due += interval
            ok, frame = capture.retrieve()
            if not ok:
                probes.append(Probe(now, False))
                histogram = anchors = None
                continue
            hsv = cv2.cvtColor(cv2.resize(frame, (64, 36)), cv2.COLOR_BGR2HSV)
            current = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256])
            cv2.normalize(current, current)
            face = landmarks(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if face is not None and np.linalg.norm(face[1] - face[0]) < min_eye:
                face = None
            cut = histogram is not None and cv2.compareHist(
                histogram, current, cv2.HISTCMP_CORREL) < MIN_CORRELATION
            if face is not None and anchors is not None:
                cut = cut or jumped(anchors, face)
            probes.append(Probe(now, face is not None, cut))
            histogram, anchors = current, face
    finally:
        capture.release()
    return probes


def cut_segment(source: Path, target: Path, start: float, end: float) -> None:
    """Near-lossless temporary section with PCM audio, so the labeled chain can read it."""
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-i", str(source),
                    "-t", f"{end - start:.3f}", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "12", "-c:a", "pcm_s16le", str(target)], check=True)


def mine_video(row: dict, source: Path, pool: Path, landmarks, *, min_coverage: float = 0.9,
               work: Path | None = None) -> tuple[list[dict], dict]:
    """Segments one full video into the pool. Returns (manifest rows, report)."""
    dataset = dataset_name(row["provenance_id"])
    folder = pool / dataset / f"{dataset}_ssl_video"
    spans = segments(probe_video(source, landmarks))
    rows, kept, rejected = [], [], {}
    pool.mkdir(parents=True, exist_ok=True)
    scratch = work or pool
    scratch.mkdir(parents=True, exist_ok=True)
    temp = scratch / f".segment-{row['video_id']}.mkv"
    try:
        for index, (start, end) in enumerate(spans, 1):
            clip_id = f"{row['speaker_id']}-{row['video_id']}-ssl{index:04d}"
            video = folder / f"{clip_id}.mp4"
            try:
                cut_segment(source, temp, start, end)
                crops, coverage, offset = cv.crop_clip(temp, landmarks, min_coverage, MAX_FRAMES)
                cv.write_audio(temp, video.with_suffix(".wav"), offset, len(crops) / 25)
                cv.write_video(video, crops)
            except (cv.Skip, subprocess.CalledProcessError, OSError) as reason:
                video.with_suffix(".wav").unlink(missing_ok=True)
                key = "face lost" if str(reason).startswith("face lost") else (
                    "low coverage" if "one face found" in str(reason) else type(reason).__name__)
                rejected[key] = rejected.get(key, 0) + 1
                continue
            first = start + offset
            kept.append((first, first + len(crops) / 25))
            rows.append({
                "clip_id": clip_id,
                "video_path": video.relative_to(pool).as_posix(),
                "unlabeled": True,
                "video_id": row["video_id"],
                "speaker_id": row["speaker_id"],
                "license": row["license"],
                "provenance_id": row["provenance_id"],
                "section": [round(first, 2), round(first + len(crops) / 25, 2)],
                "frames": len(crops),
                "face_coverage": round(coverage, 4),
                "audio": "wav",
            })
    finally:
        temp.unlink(missing_ok=True)
    labeled = [tuple(span) for span in row.get("labeled", [])]
    seconds = sum(r["frames"] for r in rows) / 25
    report = {
        "video_id": row["video_id"],
        "status": "done",
        "duration_s": cv.media_duration(source),
        "pool_s": round(seconds, 2),
        "labeled_s": round(sum(b - a for a, b in labeled), 2),
        "overlap_s": round(overlap_seconds(kept, labeled), 2),
        "segments": len(rows),
        "rejected": rejected,
    }
    return rows, report


def usable(row: dict, statuses: dict[str, str]) -> str | None:
    """Why this source row may not be mined, or None."""
    for field in ("video_id", "speaker_id", "license", "provenance_id"):
        if not isinstance(row.get(field), str) or not row[field]:
            return f"missing {field}"
    if not yf.SAFE_ID.fullmatch(row["speaker_id"]) or "/" in row["video_id"] or "\\" in row["video_id"]:
        return "unsafe id"
    status = statuses.get(row["provenance_id"])
    if status is None or not is_accepted(status):
        return "provenance is not accepted"
    if row["provenance_id"] == yf.PROVENANCE_ID and not yf.license_ok(row):
        return "license is not Creative Commons"
    return None


def download(video_id: str, work: Path) -> Path | None:
    work.mkdir(parents=True, exist_ok=True)
    done = yf.run_ytdlp(["-f", "b[height<=480]/b", "--max-filesize", "400M",
                         "-o", str(work / "%(id)s.%(ext)s"),
                         f"https://www.youtube.com/watch?v={video_id}"], timeout=900)
    matches = [p for p in work.glob("*") if p.name.startswith(f"{video_id}.")
               and p.suffix in (".mp4", ".mkv", ".webm")]
    if done.returncode or not matches:
        print(done.stderr.strip()[-300:], file=sys.stderr)
        return None
    return matches[0]


def transcript_path(pool: Path, video_id: str) -> Path:
    return pool / TRANSCRIPTS / f"{video_id}.json"


def save_transcript(row: dict, pool: Path, work: Path, lang: str) -> str:
    """Keeps a video's timed captions. Returns "subs", "auto" or "none" (no track in that
    language, recorded so it is not asked again). Raises yf.Blocked, or RuntimeError for a
    failure worth retrying."""
    path = transcript_path(pool, row["video_id"])
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))["caption_kind"] or "none"
    work.mkdir(parents=True, exist_ok=True)
    url = f"https://www.youtube.com/watch?v={row['video_id']}"
    with tempfile.TemporaryDirectory(dir=work) as temp:
        info_path = Path(temp) / "info.json"
        time.sleep(random.uniform(*yf.DEFAULT_SLEEP))
        track = yf.pick_caption_track(yf.video_info(url, info_path), lang)
        cues, kind = [], None
        if track:
            kind = track[0]
            time.sleep(random.uniform(*yf.DEFAULT_SLEEP))
            cues, _ = yf.fetch_cues(["--load-info-json", str(info_path)], Path(temp),
                                    row["video_id"], kind, track[1], lang)
    document = {**{k: row[k] for k in ("video_id", "speaker_id", "license", "provenance_id")},
                "language": lang, "caption_kind": kind,  # "auto" is YouTube ASR
                "cues": [[round(c.start, 3), round(c.end, 3), c.text] for c in cues]}
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f".{os.getpid()}.tmp")
    partial.write_text(json.dumps(document, ensure_ascii=False) + "\n", encoding="utf-8")
    partial.replace(path)
    return kind or "none"


def try_transcript(row: dict, pool: Path, work: Path, lang: str) -> tuple[str, bool]:
    """(outcome, blocked). A missing transcript never discards the mined clips."""
    try:
        return save_transcript(row, pool, work, lang), False
    except yf.Blocked as error:
        print(f"transcript {row['video_id']}: {error}", file=sys.stderr)
        return "failed", True
    except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as error:
        print(f"transcript {row['video_id']}: {error}", file=sys.stderr)
        return "failed", False


@contextlib.contextmanager
def locked(pool: Path):
    """Exclusive hold on the pool's manifest and report, shared by all miners."""
    with (pool / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def record(pool: Path, new: list[dict], report: dict) -> list[dict]:
    """Writes one video's rows and report, keeping what other miners wrote meanwhile.
    Rows of the same video are replaced. Returns all reports."""
    with locked(pool):
        rows = [r for r in jsonl(pool / MANIFEST) if r["video_id"] != report["video_id"]]
        cv.atomic_jsonl(pool / MANIFEST, rows + new)
        reports = jsonl(pool / REPORT) + [report]
        cv.atomic_jsonl(pool / REPORT, reports)
    return reports


def shard(text: str) -> tuple[int, int]:
    index, _, count = text.partition("/")
    if not (index.isdigit() and count.isdigit() and int(index) < int(count)):
        raise argparse.ArgumentTypeError("expected I/N with 0 <= I < N")
    return int(index), int(count)


def mine(args: argparse.Namespace) -> int:
    pool = args.pool.resolve()
    pool.mkdir(parents=True, exist_ok=True)
    work = (args.work or pool / "downloads").resolve()
    statuses = corpus_statuses(args.register)
    landmarks = cv.Landmarks(cv.model_path(args.model_cache))
    with locked(pool):
        reports = jsonl(pool / REPORT)
    seen = {r["video_id"] for r in reports if r["status"] == "done"}
    index, count = args.shard
    failures, attempted = 0, 0
    deadline = time.monotonic() + args.max_minutes * 60
    for row in jsonl(args.sources)[index::count]:
        if attempted >= args.max_videos or time.monotonic() > deadline:
            break
        reason = usable(row, statuses)
        if reason:
            print(f"skip {row.get('video_id')}: {reason}", file=sys.stderr)
            continue
        if row["video_id"] in seen:
            continue
        if free_gib(pool) < args.min_free_gib:
            print(f"disk pause: under {args.min_free_gib} GiB free at {pool}", file=sys.stderr)
            return 75
        attempted += 1
        local = row.get("video_path")
        if local:
            source = args.sources.parent / local
        else:
            time.sleep(random.uniform(*yf.DEFAULT_SLEEP))
            source = download(row["video_id"], work)
        report = {"video_id": row["video_id"], "status": "failed"}
        new = []
        try:
            if source is not None and source.is_file():
                new, report = mine_video(row, source, pool, landmarks, work=work)
        except (cv.Skip, subprocess.CalledProcessError) as error:
            report["reason"] = str(error)[:200]
        finally:
            if not local:  # only ever delete what this run downloaded
                for partial in work.glob("*"):
                    if partial.name.startswith(f"{row['video_id']}."):
                        partial.unlink()
        failures = failures + 1 if source is None else 0
        blocked = False
        if report["status"] == "done" and row["provenance_id"] == yf.PROVENANCE_ID:
            report["transcript"], blocked = try_transcript(
                row, pool, work, row.get("language") or args.lang)
        reports = record(pool, new, report)
        print(json.dumps(report), file=sys.stderr, flush=True)
        if failures >= 5:
            print("5 downloads failed in a row (rate limit?); stopping", file=sys.stderr)
            return 75
        if blocked:
            print("YouTube refused the caption fetch; stopping", file=sys.stderr)
            return 75
    print(json.dumps(summary(reports)))
    return 0


def transcripts(args: argparse.Namespace) -> int:
    """Fetches the missing transcripts of videos already mined into the pool."""
    pool = args.pool.resolve()
    work = (args.work or pool / "downloads").resolve()
    statuses = corpus_statuses(args.register)
    done = {r["video_id"] for r in jsonl(pool / REPORT) if r["status"] == "done"}
    pending = [r for r in jsonl(args.sources)
               if r.get("video_id") in done and not usable(r, statuses)
               and r["provenance_id"] == yf.PROVENANCE_ID
               and not transcript_path(pool, r["video_id"]).is_file()]
    outcomes: dict[str, int] = {}
    failures, code = 0, 0
    deadline = time.monotonic() + args.max_minutes * 60
    for row in pending[:args.max_videos]:
        if time.monotonic() > deadline:
            break
        outcome, blocked = try_transcript(row, pool, work, row.get("language") or args.lang)
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        failures = failures + 1 if outcome == "failed" else 0
        if blocked or failures >= 5:
            code = 75
            break
    print(json.dumps({"pending": len(pending), "fetched": outcomes}))
    return code


def summary(reports: list[dict]) -> dict:
    """Yield over mined videos. "gained" excludes time the labeled clips already cover."""
    done = [r for r in reports if r["status"] == "done" and r.get("duration_s")]
    hours = {key: sum(r[key] for r in done) / 3600
             for key in ("duration_s", "pool_s", "labeled_s", "overlap_s")}
    video = hours["duration_s"]
    gained = hours["pool_s"] - hours["overlap_s"]
    return {"videos": len(done), "failed": len(reports) - len(done),
            "video_hours": round(video, 3), "pool_hours": round(hours["pool_s"], 3),
            "labeled_hours": round(hours["labeled_s"], 3), "gained_hours": round(gained, 3),
            "pool_per_video_hour": round(hours["pool_s"] / video, 3) if video else 0,
            "gained_per_video_hour": round(gained / video, 3) if video else 0}


def sources(args: argparse.Namespace) -> int:
    """Videos whose captions already yielded labeled clips, in a seeded random order."""
    found: dict[str, dict] = {}
    for manifest in sorted(args.data_root.glob("*/manifest.jsonl")):
        for clip in jsonl(manifest):
            if not clip.get("video_id") or not clip.get("section"):
                continue
            row = found.setdefault(clip["video_id"], {
                **{k: clip[k] for k in ("video_id", "speaker_id", "license", "provenance_id")},
                "labeled": {}})
            if clip.get("language"):
                row["language"] = clip["language"]
            start = clip["section"][0]
            row["labeled"][clip["clip_id"]] = [start, round(start + clip["frames"] / 25, 2)]
    durations = {r["video_id"]: r.get("duration_s")
                 for report in sorted(args.bulk.glob("*/fetch_report.jsonl")) for r in jsonl(report)}
    rows = [{**row, "labeled": sorted(row["labeled"].values())}
            for video, row in sorted(found.items())
            if 0 < (durations.get(video) or 0) <= args.max_duration]
    random.Random(args.seed).shuffle(rows)
    cv.atomic_jsonl(args.out, rows)
    print(f"{len(rows)} of {len(found)} labeled videos are at most {args.max_duration:.0f} s -> {args.out}")
    return 0 if rows else 1


def speaker_of(row: dict) -> str:
    return yf.slug(row.get("channel_id") or row.get("channel") or str(row.get("video_id", "")))


def new_sources(candidates: list[dict], used: set[str], limit: int,
                prefer: frozenset[str] = frozenset()) -> list[dict]:
    """Source rows for CC, English candidates that no fetch run has touched. Channels in
    `prefer` come first, otherwise the given order holds."""
    rows = []
    for row in sorted(candidates, key=lambda r: speaker_of(r) not in prefer):
        video = str(row.get("video_id", ""))
        if len(rows) >= limit:
            break
        if (not yf.SAFE_ID.fullmatch(video) and not video.startswith(("-", "_"))) or video in used \
                or not yf.license_ok(row) or not yf.language_ok(row, "en"):
            continue
        used.add(video)
        rows.append({"video_id": video,
                     "speaker_id": speaker_of(row),
                     "license": row["license"], "provenance_id": yf.PROVENANCE_ID,
                     "language": "en", "labeled": []})
    return rows


def candidates(args: argparse.Namespace) -> int:
    used = {r["video_id"] for report in args.bulk.glob("*/fetch_report.jsonl") for r in jsonl(report)}
    used |= {r["video_id"] for r in jsonl(args.pool / REPORT)}
    prefer = frozenset(r["speaker_id"] for r in jsonl(args.pool / MANIFEST))
    rows = new_sources(jsonl(args.candidates), used, args.limit, prefer)
    cv.atomic_jsonl(args.out, rows)
    print(f"{len(rows)} new candidates -> {args.out}")
    return 0 if rows else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("sources", help="list already-harvested videos to re-mine")
    p.add_argument("data_root", type=Path, help="labeled batches: */manifest.jsonl")
    p.add_argument("bulk", type=Path, help="fetch work dirs: */fetch_report.jsonl (durations)")
    p.add_argument("out", type=Path)
    p.add_argument("--max-duration", type=float, default=1200.0)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(run=sources)
    p = commands.add_parser("candidates", help="list candidates no fetch run has touched")
    p.add_argument("candidates", type=Path, help="JSONL of YouTube-Commons rows")
    p.add_argument("bulk", type=Path, help="fetch work dirs whose videos are excluded")
    p.add_argument("out", type=Path)
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--pool", type=Path, default=DEFAULT_POOL,
                   help="skip its videos and put channels that yielded clips first")
    p.set_defaults(run=candidates)
    p = commands.add_parser("mine", help="segment videos into the unlabeled pool")
    p.add_argument("sources", type=Path, help="JSONL; rows with video_path are not downloaded")
    p.add_argument("pool", type=Path, nargs="?", default=DEFAULT_POOL)
    p.add_argument("--work", type=Path,
                   help="downloads and temporary sections; default POOL_DIR/downloads")
    p.add_argument("--shard", type=shard, default=(0, 1),
                   help="I/N: mine every N-th source from I, so N miners can share a pool")
    p.add_argument("--max-videos", type=int, default=10)
    p.add_argument("--max-minutes", type=float, default=60.0, help="start no video after this")
    p.add_argument("--min-free-gib", type=float, default=5.0)
    p.add_argument("--model-cache", type=Path, default=Path.home() / ".cache" / "comilla")
    p.add_argument("--register", type=Path, default=REGISTER)
    p.add_argument("--lang", default="en", help="caption language for rows that name none")
    p.set_defaults(run=mine)
    p = commands.add_parser("transcripts", help="backfill captions for videos already mined")
    p.add_argument("sources", type=Path)
    p.add_argument("pool", type=Path, nargs="?", default=DEFAULT_POOL)
    p.add_argument("--work", type=Path, help="temporary files; default POOL_DIR/downloads")
    p.add_argument("--lang", default="en", help="caption language for rows that name none")
    p.add_argument("--max-videos", type=int, default=50)
    p.add_argument("--max-minutes", type=float, default=60.0, help="start no video after this")
    p.add_argument("--register", type=Path, default=REGISTER)
    p.set_defaults(run=transcripts)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
