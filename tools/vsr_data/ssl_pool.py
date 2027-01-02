# /// script
# requires-python = "==3.12.*"
# dependencies = ["mediapipe==1.5.0", "numpy>=2,<3", "sentencepiece>=0.2,<0.3"]
# ///
"""Caption-free harvesting of unlabeled (mouth video, audio) pairs for SSL pretraining.

    uv run tools/vsr_data/ssl_pool.py sources DATA_ROOT BULK_DIR sources.jsonl
    uv run tools/vsr_data/ssl_pool.py candidates ranked.jsonl BULK_DIR new.jsonl
    uv run tools/vsr_data/ssl_pool.py mine sources.jsonl [POOL_DIR] [--shard 0/3]

A video is cut wherever one large enough face is continuously on screen, probed at a
fixed interval, at most 16 s per segment. Segments go through crop_video.py's 96x96 crop
and 16 kHz FLAC extraction. The pool has no transcripts: rows carry unlabeled=true and live
in pool_manifest.jsonl, a name the labeled tools never read. Contract: README.md.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
import multiprocessing
import os
import random
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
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
PROBE_S = 0.5
MIN_EYE_PX = 20.0  # eye-centre distance in source pixels; smaller faces upscale badly
MIN_SEGMENT_S = 2.0
MAX_SEGMENT_S = 15.9  # keeps the 25 fps resample within auto_avsr's 400 frames
MAX_FRAMES = 400
MIN_CORRELATION = 0.6  # between consecutive probes' colour histograms; below is a shot change
EMPTY_ABORT_S = 90.0  # stop probing when the first 90 s have no talking face
MAX_CROP_WORKERS = 4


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
            if now >= EMPTY_ABORT_S and not any(p.face for p in probes):
                break
    finally:
        capture.release()
    return probes


def crop_segment(source: Path, video: Path, span: tuple[float, float], landmarks,
                 min_coverage: float) -> tuple[float, int, float] | str:
    """Writes one segment's AV1 and FLAC. Returns (first second, frames, coverage), or why
    the segment was rejected."""
    try:
        result = cv.crop_clip_measure(source, landmarks, min_coverage, MAX_FRAMES, section=span)
        crops = result.crops
        cv.write_audio(source, cv.preferred_audio_path(video), result.start, len(crops) / 25)
        cv.write_video(video, crops)
    except (cv.Skip, subprocess.CalledProcessError, OSError) as reason:
        video.with_suffix(".flac").unlink(missing_ok=True)
        video.with_suffix(".wav").unlink(missing_ok=True)
        return "face lost" if str(reason).startswith("face lost") else (
            "low coverage" if "one face found" in str(reason) else type(reason).__name__)
    return result.start, len(crops), result.coverage


_worker_landmarks = None  # one MediaPipe instance per crop worker process


def _start_crop_worker(model: str) -> None:
    global _worker_landmarks
    # Ctrl-C is the miner's to handle: a worker interrupted while it holds the job queue's
    # lock hangs the pool. A killed miner cannot shut the pool down, so workers watch it.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    threading.Thread(target=_exit_with_parent, daemon=True).start()
    _worker_landmarks = cv.Landmarks(Path(model))


def _exit_with_parent() -> None:
    parent = multiprocessing.parent_process()
    if parent is not None:
        parent.join()
        os._exit(1)


def _crop_in_worker(job: tuple[Path, Path, tuple[float, float], float]):
    source, video, span, min_coverage = job
    return crop_segment(source, video, span, _worker_landmarks, min_coverage)


def crop_pool(workers: int, model: Path) -> ProcessPoolExecutor:
    """Crop workers. Spawned, because a forked MediaPipe graph is not safe to use."""
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=_start_crop_worker, initargs=(str(model),))


def crop_workers(text: str) -> int:
    if not (text.isdigit() and 1 <= int(text) <= MAX_CROP_WORKERS):
        raise argparse.ArgumentTypeError(f"expected 1 to {MAX_CROP_WORKERS}")
    return int(text)


def _interrupt_once(signum, frame) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    raise KeyboardInterrupt


def mine_video(row: dict, source: Path, pool: Path, landmarks, *, min_coverage: float = 0.9,
               work: Path | None = None,
               spans: list[tuple[float, float]] | None = None,
               executor: ProcessPoolExecutor | None = None) -> tuple[list[dict], dict]:
    """Segments one full video into the pool. Returns (manifest rows, report).

    `spans` from an earlier probe of the same file skips probing here. With an
    executor from crop_pool the segments are cropped concurrently; rows and
    rejections are still collected in segment order.
    """
    dataset = dataset_name(row["provenance_id"])
    folder = pool / dataset / f"{dataset}_ssl_video"
    if spans is None:
        spans = segments(probe_video(source, landmarks))
    rows, kept, rejected = [], [], {}
    pool.mkdir(parents=True, exist_ok=True)
    ids = [f"{row['speaker_id']}-{row['video_id']}-ssl{index:04d}"
           for index in range(1, len(spans) + 1)]
    videos = [folder / f"{clip_id}.mp4" for clip_id in ids]
    if executor is None:
        outcomes = (crop_segment(source, video, span, landmarks, min_coverage)
                    for video, span in zip(videos, spans))
    else:
        outcomes = executor.map(_crop_in_worker, [(source, video, span, min_coverage)
                                                  for video, span in zip(videos, spans)])
    for clip_id, video, outcome in zip(ids, videos, outcomes):
        if isinstance(outcome, str):
            rejected[outcome] = rejected.get(outcome, 0) + 1
            continue
        first, frames, coverage = outcome
        kept.append((first, first + frames / 25))
        rows.append({
            "clip_id": clip_id,
            "video_path": video.relative_to(pool).as_posix(),
            "unlabeled": True,
            "video_id": row["video_id"],
            "speaker_id": row["speaker_id"],
            "license": row["license"],
            "provenance_id": row["provenance_id"],
            "section": [round(first, 2), round(first + frames / 25, 2)],
            "frames": frames,
            "face_coverage": round(coverage, 4),
            "audio": "flac",
        })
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


BOTCHECK_FETCH = (
    "confirm you are not a bot",
    "confirm you're not a bot",
    "helps protect our community",
    "http error 429",
    "too many requests",
    "rate limit",
    "rate-limit",
    "pass cookies",
    "exporting youtube cookies",
    "how-do-i-pass-cookies",
)
UNAVAILABLE_FETCH = (
    "video unavailable",
    "video is unavailable",
    "private video",
    "video is private",
    "has been removed",
    "no longer available",
    "has been terminated",
    # The video is there, the media is not. A 404 on the media and a format the
    # video does not have are both dead ends for this video, and a seat that
    # counts them as lane failures stops on the same video over and over.
    "http error 404",
    "requested format is not available",
)
# A per-video access gate. The video exists, this account cannot open it, and no
# cookie changes that. yt-dlp prints the same cookie hint for these as for a real
# bot check, so they have to be recognised before the bot check patterns or one
# age-gated video looks like a rate limit and stops the lane.
RESTRICTED_FETCH = (
    "confirm your age",
    "inappropriate for some users",
    "age-restricted",
    "members on level",
    "join this channel to get access",
    "members-only content",
    "not available in your country",
)
# Fetch kinds that will never succeed without cookies, so they are terminal and
# must not be mined again.
TERMINAL_FETCH = ("unavailable", "restricted")


@dataclass(frozen=True)
class FetchResult:
    source: Path | None
    kind: str | None = None  # botcheck, unavailable, restricted or transient when source is None
    error: str = ""


def fetch_failure_kind(error: str) -> str:
    """Classify a yt-dlp failure well enough to protect the lane and skip dead videos.

    Private videos are dead, not a lane threat; the cookie-hint text yt-dlp appends to
    every auth-gated error must not flip them into botcheck. A per-video access gate
    (age, members-only, geo) is dead in the same way and is checked first, because
    yt-dlp hands it the same cookie hint a real bot check gets.
    """
    text = error.lower()
    if any(part in text for part in RESTRICTED_FETCH):
        return "restricted"
    if any(part in text for part in UNAVAILABLE_FETCH):
        return "unavailable"
    if any(part in text for part in BOTCHECK_FETCH):
        return "botcheck"
    return "transient"


def download_result(video_id: str, work: Path) -> FetchResult:
    """Download one video through the configured watch URLs, classifying the failure."""
    work.mkdir(parents=True, exist_ok=True)
    kinds, last_error = [], ""
    for i, url in enumerate(yf.watch_urls(video_id)):
        if i:
            time.sleep(random.uniform(*yf.DEFAULT_SLEEP))
        done = yf.run_ytdlp(["-f", "b[height<=480]/bv[height<=480]+ba/b/bv+ba",
                             "--max-filesize", "400M",
                             "-o", str(work / "%(id)s.%(ext)s"), url], timeout=900)
        matches = [p for p in work.glob("*") if p.name.startswith(f"{video_id}.")
                   and p.suffix in (".mp4", ".mkv", ".webm")]
        if not done.returncode and matches:
            return FetchResult(matches[0])
        full_error = (done.stderr or "").strip()
        # Use the first ERROR line for classification — it contains the real reason
        # without the appended cookie-hint boilerplate. error_line never returns an
        # empty string, it falls back to "no error output", so test the raw stderr:
        # yt-dlp that said nothing at all is one video with no reason attached, not
        # a lane threat, and it must not stop the seat the way a rate limit does.
        err = yf.error_line(full_error)
        if full_error:
            last_error = err
            kinds.append(fetch_failure_kind(full_error))
        else:
            # yt-dlp said nothing at all. That is not a lane threat, it is one
            # video that produced no file and no reason, so it must not stop the
            # seat the way a rate limit does.
            last_error = "silent fetch, no error output"
            kinds.append("silent")
        print(f"fetch miss {url}: {err if full_error else last_error}", file=sys.stderr)
    if last_error:
        print(last_error, file=sys.stderr)
    # A bot check is the lane-threat signal even when another frontend also reports the
    # video as unavailable. Unavailable is terminal only when no bot check was seen.
    kind = ("botcheck" if "botcheck" in kinds else
            "unavailable" if "unavailable" in kinds else
            "restricted" if "restricted" in kinds else
            "silent" if "silent" in kinds else
            "transient" if kinds else None)
    return FetchResult(None, kind, last_error)


def download(video_id: str, work: Path) -> Path | None:
    return download_result(video_id, work).source


def lane_failure(source: Path | None, local: bool, fetch: FetchResult | None) -> bool:
    """Whether this video counts against the lane.

    A per-video gate (age, members-only, geo, dead account) says nothing about the
    lane, so it must not stop the seat the way a rate limit does. A silent fetch,
    where yt-dlp said nothing at all, is the same case: one video, no reason,
    no lane threat.
    """
    if source is None and not local and fetch is not None:
        return fetch.kind not in TERMINAL_FETCH and fetch.kind != "silent"
    return source is None and not local


def terminal_failure(report: dict) -> bool:
    """A video that will never download again, so it is never mined again."""
    return report.get("status") == "failed" and report.get("fetch") in TERMINAL_FETCH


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


def volume_mount(path: Path) -> Path | None:
    """The /Volumes/<name> mount containing path, or None for internal-disk paths."""
    parts = path.resolve().parts
    if len(parts) >= 3 and parts[0] == "/" and parts[1] == "Volumes":
        return Path(parts[0]) / parts[1] / parts[2]
    return None


def require_volumes(*paths: Path) -> None:
    """Refuse to write into an empty /Volumes mount point after a drive drops out."""
    mounts = {mount for path in paths if (mount := volume_mount(path)) is not None}
    for mount in sorted(mounts):
        if not os.path.ismount(mount):
            raise cv.Skip(f"volume not mounted: {mount}")


def log_drop(work: Path, report: dict, new: list[dict]) -> None:
    """Appends to work/skipped.jsonl when a video, or some of its segments, gave nothing."""
    drop = {
        "video_id": report["video_id"],
        "status": report.get("status"),
        "reason": report.get("reason") or (
            "no_face_segments" if report.get("status") == "done" and not new else
            "rejected_segments" if report.get("rejected") else None),
        "rejected": report.get("rejected") or {},
        "segments": report.get("segments", len(new)),
    }
    if drop["reason"]:
        cv.append_jsonl(work / "skipped.jsonl", drop)


def shard(text: str) -> tuple[int, int]:
    index, _, count = text.partition("/")
    if not (index.isdigit() and count.isdigit() and int(index) < int(count)):
        raise argparse.ArgumentTypeError("expected I/N with 0 <= I < N")
    return int(index), int(count)


def mine_budget_hit(attempted: int, max_videos: int, started: float, max_minutes: float,
                    now: float | None = None) -> bool:
    """True when this process should not start another video. 0 means that bound is off."""
    if max_videos > 0 and attempted >= max_videos:
        return True
    if max_minutes > 0 and (now if now is not None else time.monotonic()) >= started + max_minutes * 60:
        return True
    return False


def mine(args: argparse.Namespace) -> int:
    pool = args.pool.resolve()
    pool.mkdir(parents=True, exist_ok=True)
    work = (args.work or pool / "downloads").resolve()
    statuses = corpus_statuses(args.register)
    model = cv.model_path(args.model_cache)
    landmarks = cv.Landmarks(model)
    if args.crop_workers > 1:
        # A second Ctrl-C (uv forwards one on top of the terminal's) would cut the pool's
        # shutdown short and leave this process waiting on idle workers for good.
        signal.signal(signal.SIGINT, _interrupt_once)
    with (crop_pool(args.crop_workers, model) if args.crop_workers > 1
          else contextlib.nullcontext()) as executor:
        return mine_sources(args, pool, work, statuses, landmarks, executor)


def mine_sources(args: argparse.Namespace, pool: Path, work: Path, statuses: dict[str, str],
                 landmarks, executor: ProcessPoolExecutor | None) -> int:
    with locked(pool):
        reports = jsonl(pool / REPORT)
    latest = {}
    for report in reports:
        latest[report["video_id"]] = report
    seen = {video for video, report in latest.items() if report["status"] == "done"}
    terminal = {video for video, report in latest.items() if terminal_failure(report)}
    index, count = args.shard
    failures, attempted = 0, 0
    started = time.monotonic()
    for row in jsonl(args.sources)[index::count]:
        if mine_budget_hit(attempted, args.max_videos, started, args.max_minutes):
            break
        reason = usable(row, statuses)
        if reason:
            print(f"skip {row.get('video_id')}: {reason}", file=sys.stderr)
            continue
        if row["video_id"] in seen or (row["video_id"] in terminal and not args.retry_terminal):
            continue
        try:
            require_volumes(pool, work)
        except cv.Skip as error:
            print(f"disk pause: {error}", file=sys.stderr)
            return 75
        if free_gib(pool) < args.min_free_gib:
            print(f"disk pause: under {args.min_free_gib} GiB free at {pool}", file=sys.stderr)
            return 75
        attempted += 1
        local = row.get("video_path")
        fetch = None
        if local:
            source = args.sources.parent / local
        else:
            time.sleep(random.uniform(*yf.DEFAULT_SLEEP))
            fetch = download_result(row["video_id"], work)
            source = fetch.source
        report = {"video_id": row["video_id"], "status": "failed"}
        if fetch is not None and fetch.kind:
            report["fetch"] = fetch.kind
            report["reason"] = f"fetch {fetch.kind}: {fetch.error}"[:200]
        new = []
        try:
            if source is not None and source.is_file():
                new, report = mine_video(row, source, pool, landmarks, work=work,
                                         executor=executor)
        except (cv.Skip, subprocess.CalledProcessError) as error:
            report["reason"] = str(error)[:200]
        finally:
            if not local:  # only ever delete what this run downloaded
                for partial in work.glob("*"):
                    if partial.name.startswith(f"{row['video_id']}."):
                        partial.unlink()
        # A per-video gate (age, members-only, geo) is dead for this lane but says
        # nothing about the lane, so it must not stop the seat like a rate limit does.
        failed_lane = lane_failure(source, bool(local), fetch)
        if source is not None and source.is_file():
            failures = 0
        elif failed_lane:
            failures += 1
        reports = record(pool, new, report)
        log_drop(work, report, new)
        print(json.dumps(report), file=sys.stderr, flush=True)
        if failures >= args.max_fetch_failures:
            print(f"{args.max_fetch_failures} downloads failed in a row (rate limit?); stopping",
                  file=sys.stderr)
            return 75
    print(json.dumps(summary(reports)))
    return 0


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
        if limit > 0 and len(rows) >= limit:
            break
        if (not yf.SAFE_ID.fullmatch(video) and not video.startswith(("-", "_"))) or video in used \
                or not yf.license_ok(row) or not yf.language_ok(row, "en"):
            continue
        used.add(video)
        rows.append({"video_id": video,
                     "speaker_id": speaker_of(row),
                     "license": row["license"], "provenance_id": yf.PROVENANCE_ID, "labeled": []})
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
    p.add_argument("--limit", type=int, default=500,
                   help="new unused ids to write; 0 means all unused")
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
    p.add_argument("--max-videos", type=int, default=500,
                   help="videos this process may start; 0 means no count cap")
    p.add_argument("--max-minutes", type=float, default=720.0,
                   help="minutes after which no new video is started; 0 means no time cap")
    p.add_argument("--crop-workers", type=crop_workers, default=1,
                   help=f"processes cropping one video's segments, up to {MAX_CROP_WORKERS}; "
                        "1 crops serially")
    p.add_argument("--max-fetch-failures", type=int, default=5,
                   help="consecutive botcheck/transient fetch failures before exiting 75")
    p.add_argument("--retry-terminal", action="store_true",
                   help="try again videos whose latest fetch failure was terminal unavailable")
    p.add_argument("--min-free-gib", type=float, default=5.0)
    p.add_argument("--model-cache", type=Path, default=Path.home() / ".cache" / "comilla")
    p.add_argument("--register", type=Path, default=REGISTER)
    p.set_defaults(run=mine)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
