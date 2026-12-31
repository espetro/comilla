# /// script
# requires-python = ">=3.11"
# dependencies = ["mediapipe==1.5.0", "numpy>=2,<3"]
# ///
"""YouTube-Commons pilot fetcher: corpus row -> caption timings -> section download -> manifest.

    uv run tools/vsr_data/youtube_fetch.py candidates.jsonl WORK_DIR [--lang en]

Input rows are JSONL with the YouTube-Commons fields that matter: video_id, license,
transcription_language, original_language, channel_id, title, text. The network path
(yt-dlp subs-only metadata, caption download, --download-sections video) is exercised by
hand on a pilot scale only; unit tests cover the parsing and selection logic offline.
Sections land in WORK_DIR/videos and manifest rows in WORK_DIR/manifest.jsonl, which
crop_video.py consumes unchanged. Temp videos are the caller's job to delete after cropping.

Bulk mode: point candidates at candidate_filter.py output (extra vsr_* fields are
ignored) and raise --max-videos. Report and manifest rows are appended per video, so an
interrupted run resumes with --resume (optionally --retry-failed) instead of restarting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
REGISTER = REPO / "docs" / "provenance-register.md"
PROVENANCE_ID = "YouTube-Commons"

# Crop contract limits: crop_video skips clips over --max-frames (600) and auto_avsr
# refuses segments over 400 frames (16 s at 25 fps). Windows stay well under both.
DEFAULT_MIN_S = 5.0
DEFAULT_MAX_S = 14.0
DEFAULT_LEAD_S = 0.3  # padding around the caption span so words are not clipped
# A line's last word can run slightly past the next line's start time. Measured on 99 sections:
# 0 s loses the last word in ASR far more often, 0.05 s recovers most without extra words.
TAIL_OVERLAP_S = 0.05
DEFAULT_SLEEP = (4.0, 8.0)  # jittered seconds between yt-dlp invocations
# Frontends that still speak watch?v= ids. Direct youtube.com first; the rest are
# fallbacks when Google bot-checks this egress. Override instances with env.
INVIDIOUS = os.environ.get("COMILLA_INVIDIOUS", "https://yewtu.be")
PIPED = os.environ.get("COMILLA_PIPED", "https://piped.video")


def watch_urls(video_id: str) -> list[str]:
    """Candidate watch URLs for one YouTube id. First success wins at fetch time."""
    bases = [
        "https://www.youtube.com",
        INVIDIOUS.rstrip("/"),
        PIPED.rstrip("/"),
    ]
    seen, urls = set(), []
    for base in bases:
        url = f"{base}/watch?v={video_id}"
        if url not in seen:
            seen.add(url)
            urls.append(url)
    return urls

CC_LICENSE = re.compile(r"creative commons", re.IGNORECASE)
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


@dataclass(frozen=True)
class Cue:
    """One caption event: seconds on the video timeline plus its text."""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Window:
    """A downloadable section: [start, end] seconds and the transcript inside it."""

    start: float
    end: float
    text: str


def clean_text(text: str) -> str:
    return " ".join(text.replace("\n", " ").split())


# --- caption parsing -------------------------------------------------------------------------

def parse_json3(raw: str) -> list[Cue]:
    """YouTube's json3 caption format: timed events with utf8 segments."""
    doc = json.loads(raw)
    cues = []
    for event in doc.get("events", []):
        segs = event.get("segs")
        start_ms = event.get("tStartMs")
        duration = event.get("dDurationMs")
        if not segs or start_ms is None or not duration:
            continue
        text = clean_text("".join(seg.get("utf8", "") for seg in segs))
        if text:
            cues.append(Cue(start_ms / 1000, (start_ms + duration) / 1000, text))
    return cues


_CUE_TIMING = re.compile(
    r"(\d+):(\d+):(\d+)[.,](\d+)\s*-->\s*(\d+):(\d+):(\d+)[.,](\d+)")
_TAG = re.compile(r"<[^>]+>")


def _stamp(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")[:3]) / 1000


def parse_vtt(raw: str) -> list[Cue]:
    """WebVTT cues. YouTube auto-caption VTT repeats rolling text across cues, so this
    parser is best-effort: prefer json3 (parse_json3) whenever the extractor offers it."""
    cues = []
    for block in re.split(r"\n\s*\n", raw):
        match = _CUE_TIMING.search(block)
        if not match:
            continue
        h1, m1, s1, ms1, h2, m2, s2, ms2 = match.groups()
        body = _TAG.sub("", block[match.end():])
        text = clean_text(body)
        if text:
            cues.append(Cue(_stamp(h1, m1, s1, ms1), _stamp(h2, m2, s2, ms2), text))
    return cues


def parse_cues(raw: str, fmt: str) -> list[Cue]:
    return parse_json3(raw) if fmt == "json3" else parse_vtt(raw)


# --- window selection ------------------------------------------------------------------------

def windows_from_cues(cues: list[Cue], *, min_s: float = DEFAULT_MIN_S,
                      max_s: float = DEFAULT_MAX_S, lead_s: float = DEFAULT_LEAD_S,
                      max_gap: float = 0.8) -> list[Window]:
    """Group cues into continuous-speech spans, then cut each span into sections of at
    most max_s seconds. Returns spans of at least min_s seconds, longest first.

    A window stops at the neighbouring lines (bar TAIL_OVERLAP_S). Auto captions roll: a cue
    stays on screen while the next line is already being spoken, so each cue ends where
    the next one starts. The lead and trailing pad only use the silence between cues,
    which also covers manual captions, whose cues do not overlap."""
    ordered = _end_at_next_start(sorted(cues, key=lambda c: c.start))
    spans: list[list[int]] = []
    for index, cue in enumerate(ordered):
        if spans and cue.start - ordered[spans[-1][-1]].end <= max_gap \
                and cue.end - ordered[spans[-1][0]].start <= max_s:
            spans[-1].append(index)
        else:
            spans.append([index])
    windows = []
    for span in spans:
        first, last = ordered[span[0]], ordered[span[-1]]
        start, end = first.start - lead_s, last.end + lead_s
        if span[0] > 0:
            start = max(start, min(first.start, ordered[span[0] - 1].end))
        if span[-1] + 1 < len(ordered):
            end = min(end, max(last.end, ordered[span[-1] + 1].start + TAIL_OVERLAP_S))
        start = max(0.0, start)
        if end - start < min_s:
            continue
        text = clean_text(" ".join(ordered[i].text for i in span))
        windows.append(Window(start, end, text))
    return sorted(windows, key=lambda w: len(w.text), reverse=True)


def _end_at_next_start(ordered: list[Cue]) -> list[Cue]:
    """Clamp each cue's end to the next later start. Cues that start together (two manual
    lines on screen at once) share that limit instead of clamping each other to nothing."""
    clamped: list[Cue] = []
    limit = later = float("inf")
    for cue in reversed(ordered):
        if cue.start < later:
            limit, later = later, cue.start
        clamped.append(replace(cue, end=min(cue.end, limit)))
    return clamped[::-1]


# --- row and caption-track selection -----------------------------------------------------------

def license_ok(row: dict) -> bool:
    return bool(CC_LICENSE.search(str(row.get("license", ""))))


def language_ok(row: dict, lang: str, *, strict_original: bool = True) -> bool:
    """The corpus mixes original and machine-translated transcripts with no explicit flag.
    For the pilot require both language fields to name the spoken language."""
    if str(row.get("transcription_language", "")).lower() != lang:
        return False
    if strict_original and str(row.get("original_language", "")).lower() != lang:
        return False
    return True


def pick_caption_track(info: dict, lang: str) -> tuple[str, str] | None:
    """Choose (kind, fmt) for the wanted language from a yt-dlp -J document. Manual
    subtitles beat automatic captions; json3 beats vtt for clean timings."""
    for kind, table in (("subs", info.get("subtitles") or {}),
                        ("auto", info.get("automatic_captions") or {})):
        if lang not in table:
            continue
        formats = [f.get("ext") for f in table[lang]]
        for wanted in ("json3", "vtt", "srv3", "ttml"):
            if wanted in formats:
                return kind, wanted
    return None


# --- yt-dlp runner ------------------------------------------------------------------------------

def js_runtime_args() -> list[str]:
    """Without a JS runtime yt-dlp's YouTube extractor misses formats (verified: combined
    formats only appear with --js-runtimes). Prefer deno, then node."""
    for runtime in ("deno", "node"):
        if shutil.which(runtime):
            return ["--js-runtimes", runtime]
    return []


def run_ytdlp(args: list[str], timeout: int = 600) -> subprocess.CompletedProcess:
    cmd = ["yt-dlp", "--no-playlist", *js_runtime_args(), *args]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def sleep_between(rng: random.Random, bounds: tuple[float, float]) -> None:
    time.sleep(rng.uniform(*bounds))


# googlevideo URLs inside an info document expire after about six hours.
INFO_TTL_S = 5 * 3600

# YouTube refusing this client, not this video. Retrying at once only prolongs it.
BLOCK_PATTERNS = (("bot_check", re.compile(r"confirm you.re not a bot|protect our community", re.I)),
                  ("rate_limited", re.compile(r"HTTP Error 429|Too Many Requests|rate.limit", re.I)))


class Blocked(RuntimeError):
    """The whole client is being refused; the video was not tried and stays pending."""

    def __init__(self, kind: str, message: str):
        super().__init__(f"{kind}: {message}")
        self.kind = kind


def error_line(stderr: str | None) -> str:
    """The yt-dlp line that says what happened, not a guess about it."""
    lines = [line.strip() for line in (stderr or "").splitlines() if line.strip()]
    errors = [line for line in lines if line.startswith("ERROR")]
    return (errors or lines or ["no error output"])[-1][:300]


def raise_if_blocked(stderr: str | None) -> None:
    for kind, pattern in BLOCK_PATTERNS:
        if pattern.search(stderr or ""):
            raise Blocked(kind, error_line(stderr))


def video_info(url: str, path: Path) -> dict:
    """`yt-dlp -J`, cached at `path` so captions, sections and retries reuse one extraction."""
    if path.is_file() and time.time() - path.stat().st_mtime < INFO_TTL_S:
        return json.loads(path.read_text(encoding="utf-8"))
    done = run_ytdlp(["-J", url])
    if done.returncode != 0:
        raise_if_blocked(done.stderr)
        raise RuntimeError(f"yt-dlp -J failed: {error_line(done.stderr)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(done.stdout, encoding="utf-8")
    return json.loads(done.stdout)


def video_info_any(video_id: str, path: Path) -> tuple[dict, str]:
    """Try youtube.com then Invidious/Piped. Returns (info, url used)."""
    last: Exception | None = None
    for url in watch_urls(video_id):
        try:
            return video_info(url, path), url
        except Blocked as error:
            last = error
        except RuntimeError as error:
            last = error
    raise last or RuntimeError(f"yt-dlp -J failed for {video_id}")


def fetch_cues(source: list[str], work: Path, vid: str, kind: str, fmt: str,
               lang: str) -> tuple[list[Cue], str]:
    """Download the caption track subs-only into work/captions and parse it. Caption
    files accumulate across videos, so the lookup is scoped to this video id."""
    cap_dir = work / "captions"
    cap_dir.mkdir(parents=True, exist_ok=True)
    done = run_ytdlp([
        "--skip-download",
        "--write-subs" if kind == "subs" else "--write-auto-subs",
        "--sub-langs", lang,
        "--sub-format", f"{fmt}/vtt/best",
        "-o", str(cap_dir / "%(id)s.%(ext)s"),
        *source])
    if done.returncode != 0:
        raise_if_blocked(done.stderr)
        raise RuntimeError(f"caption fetch failed: {error_line(done.stderr)}")
    files = sorted(cap_dir.glob(f"{vid}.*.{fmt}")) or sorted(cap_dir.glob(f"{vid}.*.vtt"))
    if not files:
        raise RuntimeError("no caption file written")
    raw = files[-1].read_text(encoding="utf-8", errors="replace")
    return parse_cues(raw, fmt if files[-1].suffix == f".{fmt}" else "vtt"), files[-1].name


def download_section(url: str, video_dir: Path, start: float, end: float,
                     fmt: str, clip_name: str,
                     info_path: Path | None = None) -> Path | None:
    video_dir.mkdir(parents=True, exist_ok=True)
    out = video_dir / f"{clip_name}.%(ext)s"
    done = run_ytdlp([
        *(["--load-info-json", str(info_path)] if info_path else []),
        "--download-sections", f"*{start:.2f}-{end:.2f}",
        "-f", fmt,
        "--merge-output-format", "mp4",
        "-o", str(out),
        url])
    if done.returncode != 0:
        raise_if_blocked(done.stderr)
        return None
    matches = sorted(p for p in video_dir.glob(f"{clip_name}.*") if p.suffix in (".mp4", ".mkv", ".webm"))
    return matches[-1] if matches else None


def cache_path(cache: Path, vid: str, start: float, end: float, fmt: str) -> Path:
    key = hashlib.sha256(fmt.encode()).hexdigest()[:8]
    return cache / vid[:2] / f"{vid}_{start:.2f}_{end:.2f}_{key}.mp4"


def link_or_copy(source: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.unlink(missing_ok=True)
    try:
        os.link(source, dest)
    except OSError:  # another volume
        shutil.copyfile(source, dest)


def download_sections(source: list[str], video_dir: Path, sections: list[tuple[str, float, float]],
                      fmt: str) -> tuple[dict[str, Path], str]:
    """All of one video's sections in a single yt-dlp run: {clip_id: file}, plus stderr."""
    video_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=video_dir) as tmp:
        ranges = [arg for _, start, end in sections
                  for arg in ("--download-sections", f"*{start:.2f}-{end:.2f}")]
        done = run_ytdlp([*ranges, "-f", fmt, "--merge-output-format", "mp4",
                          "-o", str(Path(tmp) / "%(section_start)s.%(ext)s"), *source])
        raise_if_blocked(done.stderr)
        found = {}
        # A failed section does not discard the ones that did arrive.
        for path in Path(tmp).iterdir():
            if path.suffix not in (".mp4", ".mkv", ".webm"):
                continue
            for clip_id, start, _ in sections:
                if abs(float(path.stem) - start) < 0.006:
                    found[clip_id] = video_dir / f"{clip_id}{path.suffix}"
                    path.replace(found[clip_id])
    return found, done.stderr or ""


# --- storyboard face prefilter -----------------------------------------------------------------

def _storyboard_format(info: dict) -> dict | None:
    """The most detailed storyboard sheet: format order in the info document is not
    guaranteed, and tiny tiles (e.g. 48x27) defeat face detection, so pick the
    largest tile area."""
    candidates = [f for f in info.get("formats") or []
                  if str(f.get("format_id", "")).startswith("sb") and f.get("fragments")]
    if not candidates:
        return None
    return max(candidates,
               key=lambda f: int(f.get("width") or 0) * int(f.get("height") or 0))


def storyboard_tiles(info: dict, windows: list[Window]) -> tuple[list[tuple[float, Any]], float] | None:
    """(timestamp, BGR tile) pairs plus the tile step in seconds, drawn from the
    video's storyboard sprite sheets and limited to fragments overlapping the given
    windows. None when the video has no usable storyboard. Tile timestamps follow
    the sheet layout: one tile every 1/fps seconds inside each fragment."""
    sb = _storyboard_format(info)
    if sb is None:
        return None
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    tile_w, tile_h = int(sb["width"]), int(sb["height"])
    rows, cols = int(sb["rows"]), int(sb["columns"])
    step = 1.0 / float(sb["fps"])
    spans = [(w.start - step / 2, w.end + step / 2) for w in windows]
    tiles: list[tuple[float, Any]] = []
    start = 0.0
    for frag in sb["fragments"]:
        duration = frag.get("duration") or step * rows * cols
        if any(a < start + duration and b > start for a, b in spans):
            try:
                data = urllib.request.urlopen(frag["url"], timeout=30).read()
                sheet = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            except Exception:
                sheet = None
            if sheet is not None:
                for i in range(rows * cols):
                    y, x = divmod(i, cols)
                    tile = sheet[y * tile_h:(y + 1) * tile_h, x * tile_w:(x + 1) * tile_w]
                    if tile.shape[:2] == (tile_h, tile_w):
                        tiles.append((start + i * step, tile))
        start += duration
    return (tiles, step) if tiles else None


_FACE_COUNTER = None


def _face_counter(model_cache: Path):
    """Lazy MediaPipe face counter, built once per process: f(rgb) -> face count."""
    global _FACE_COUNTER
    if _FACE_COUNTER is not None:
        return _FACE_COUNTER
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from crop_video import model_path

    landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path(model_cache))),
        num_faces=2))

    def count_faces(rgb) -> int:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        return len(landmarker.detect(image).face_landmarks)

    _FACE_COUNTER = count_faces
    return count_faces


def storyboard_face_scores(info: dict, windows: list[Window],
                           model_cache: Path) -> dict[int, float | None]:
    """Per-window fraction of storyboard tiles showing exactly one face, matching the
    crop contract's single-face rule. A score of None means 'no evidence' (no
    storyboard, no tiles inside the window, detector unavailable) and the caller must
    keep the window. Tiles count when their timestamp falls inside the window widened
    by half a tile step."""
    gathered = storyboard_tiles(info, windows)
    if gathered is None:
        return {i: None for i in range(len(windows))}
    tiles, step = gathered
    try:
        count_faces = _face_counter(model_cache)
        import cv2
    except Exception:
        return {i: None for i in range(len(windows))}
    hits: dict[float, bool] = {}
    for t, tile in tiles:
        big = cv2.resize(tile, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(big, cv2.COLOR_BGR2RGB)
        hits[t] = count_faces(rgb) == 1
    scores: dict[int, float | None] = {}
    for index, window in enumerate(windows):
        inside = [hits[t] for t, _tile in tiles
                  if window.start - step / 2 <= t <= window.end + step / 2]
        scores[index] = sum(inside) / len(inside) if inside else None
    return scores


def prefilter_skip(scores: dict[int, float | None], threshold: float) -> bool:
    """True only when EVERY window has a score below the threshold. Unscored windows
    (no storyboard evidence) and empty score maps always mean 'do not skip'."""
    return bool(scores) and all(s is not None and s < threshold for s in scores.values())


# --- driver -------------------------------------------------------------------------------------

def slug(text: str) -> str:
    folded = re.sub(r"[^A-Za-z0-9._-]+", "-", str(text)).strip("-.")
    return (folded or "unknown")[:80]


def fetch_row(row: dict, work: Path, args, rng: random.Random) -> dict:
    """One corpus row -> manifest rows + downloaded section videos. Returns a report."""
    report: dict[str, Any] = {"video_id": row.get("video_id"), "title": row.get("title"),
              "channel": row.get("channel"), "clips": 0, "status": "pending"}
    vid = str(row.get("video_id", ""))
    if not vid or not SAFE_ID.fullmatch(vid):
        report.update(status="skipped", reason="bad video_id")
        return report
    if not license_ok(row):
        report.update(status="skipped", reason="license is not Creative Commons")
        return report
    if not language_ok(row, args.lang, strict_original=not args.allow_original_mismatch):
        report.update(status="skipped", reason="language fields do not match")
        return report
    info_path = work / "info" / f"{vid}.json"
    timings: dict[str, float] = {}
    report["timings_s"] = timings
    mark = time.monotonic()

    def lap(name: str) -> None:
        nonlocal mark
        timings[name] = round(time.monotonic() - mark, 1)
        mark = time.monotonic()

    try:
        info, url = video_info_any(vid, info_path)
        lap("info")
        report["duration_s"] = info.get("duration")
        track = pick_caption_track(info, args.lang)
        if track is None:
            report.update(status="skipped", reason=f"no {args.lang} caption track")
            return report
        kind, fmt = track
        source = ["--load-info-json", str(info_path)]
        sleep_between(rng, args.sleep)
        try:
            cues, cap_name = fetch_cues(source, work, vid, kind, fmt, args.lang)
        except Blocked:
            raise
        except RuntimeError:  # stale cached URLs: extract again
            sleep_between(rng, args.sleep)
            cues, cap_name = fetch_cues([url], work, vid, kind, fmt, args.lang)
        lap("captions")
        report["caption_file"] = cap_name
        windows = windows_from_cues(cues, min_s=args.min_s, max_s=args.max_s)
        report["windows_found"] = len(windows)
        if not windows:
            report.update(status="skipped", reason="no usable caption window")
            return report
        speaker = slug(row.get("channel_id") or row.get("channel") or vid)
        chosen = windows[: args.windows_per_video]
        face_prefilter = getattr(args, "face_prefilter", None)
        if face_prefilter is not None:
            scores = storyboard_face_scores(
                info, chosen,
                getattr(args, "model_cache", Path.home() / ".cache" / "comilla"))
            # Video-level skip only: a video is dropped when EVERY window scored
            # below the threshold. Unscored windows (no storyboard evidence) keep
            # the video, and kept videos download all their windows, so the filter
            # can only skip on positive proof that no window has a face.
            skip = prefilter_skip(scores, face_prefilter)
            report["prefilter"] = {
                "threshold": face_prefilter,
                "windows": len(chosen),
                "kept": 0 if skip else len(chosen),
                "dropped": len(chosen) if skip else 0,
                "unscored": sum(1 for s in scores.values() if s is None),
                "scores": [round(s, 3) if s is not None else None
                           for s in scores.values()]}
            lap("prefilter")
            if skip:
                report.update(status="skipped",
                              reason="storyboard face prefilter: no window above threshold")
                return report
        wanted = {f"{speaker}-{vid}-{i}": w
                  for i, w in enumerate(chosen, 1)}
        video_dir, cache = work / "videos", getattr(args, "cache_dir", None)
        videos: dict[str, Path] = {}
        for clip_id, window in wanted.items():
            hit = cache and cache_path(cache, vid, window.start, window.end, args.format)
            if hit and hit.is_file():
                videos[clip_id] = video_dir / f"{clip_id}.mp4"
                link_or_copy(hit, videos[clip_id])
        report["cache_hits"] = len(videos)
        errors = ""
        attempts = [(source, args.format), ([url], "b")]
        for attempt_source, attempt_format in attempts:
            missing = [(c, w.start, w.end) for c, w in wanted.items() if c not in videos]
            if not missing:
                break
            sleep_between(rng, args.sleep)
            found, errors = download_sections(attempt_source, video_dir, missing, attempt_format)
            videos.update(found)
            if cache:
                for clip_id, path in found.items():
                    window = wanted[clip_id]
                    link_or_copy(path, cache_path(cache, vid, window.start, window.end, args.format))
        lap("sections")
        for clip_id, window in wanted.items():
            video = videos.get(clip_id)
            if video is None:
                report.setdefault("failed_sections", []).append(
                    {"start": round(window.start, 2), "end": round(window.end, 2),
                     "error": error_line(errors)})
                continue
            manifest_row = {
                "video_path": f"videos/{video.name}",
                "transcript": window.text,
                "language": args.lang,
                "speaker_id": speaker,
                "license": str(row.get("license", "")),
                "provenance_id": PROVENANCE_ID,
                "split": args.split,
                "clip_id": clip_id,
                "video_id": vid,
                "section": [round(window.start, 2), round(window.end, 2)],
                "caption_kind": kind,  # "subs" is uploader-provided, "auto" is YouTube ASR
            }
            report["clips"] += 1
            report.setdefault("manifest", []).append(manifest_row)
        report["status"] = "done" if report["clips"] else "failed"
        if report["status"] == "failed":
            report["reason"] = f"all section downloads failed: {error_line(errors)}"
    except subprocess.TimeoutExpired:
        report.update(status="failed", reason="yt-dlp timeout")
    except Blocked:
        raise
    except RuntimeError as error:
        report.update(status="failed", reason=str(error)[:300])
    return report


def load_candidates(path: Path, limit: int | None) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            row = json.loads(line)
            if row.get("video_id"):
                rows.append(row)
        if limit is not None and len(rows) >= limit:
            break
    return rows


def load_report_statuses(path: Path) -> dict[str, str]:
    """video_id -> status from an existing fetch_report.jsonl (resume support)."""
    statuses: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                row = json.loads(line)
                if row.get("video_id"):
                    statuses[str(row["video_id"])] = str(row.get("status", ""))
    return statuses


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("candidates", type=Path, help="JSONL of YouTube-Commons rows")
    parser.add_argument("work", type=Path, help="output dir for videos/, captions/, manifest.jsonl")
    parser.add_argument("--lang", default="en")
    parser.add_argument("--max-videos", type=int, default=12)
    parser.add_argument("--windows-per-video", type=int, default=1)
    parser.add_argument("--min-s", type=float, default=DEFAULT_MIN_S)
    parser.add_argument("--max-s", type=float, default=DEFAULT_MAX_S)
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--format", default="b[height<=480]/b",
                        help="yt-dlp -f selector; combined formats let --download-sections range")
    parser.add_argument("--face-prefilter", type=float, default=None, metavar="THRESHOLD",
                        help="skip the whole video when every candidate window's "
                             "storyboard exactly-one-face fraction is below THRESHOLD; "
                             "unscorable windows always keep the video. Requires the "
                             "face_landmarker model cache")
    parser.add_argument("--model-cache", type=Path,
                        default=Path.home() / ".cache" / "comilla",
                        help="face_landmarker.task cache for --face-prefilter")
    parser.add_argument("--sleep", type=float, nargs=2, default=list(DEFAULT_SLEEP),
                        metavar=("MIN", "MAX"), help="jittered sleep range between yt-dlp calls")
    parser.add_argument("--cache-dir", type=Path,
                        help="keep every downloaded section here and reuse it on a later request")
    parser.add_argument("--allow-original-mismatch", action="store_true",
                        help="accept rows whose original_language differs from transcription_language")
    parser.add_argument("--resume", action="store_true",
                        help="continue an interrupted run: skip video_ids already in "
                             "WORK_DIR/fetch_report.jsonl and append to its outputs")
    parser.add_argument("--retry-failed", action="store_true",
                        help="with --resume, reprocess videos whose last status was failed")
    parser.add_argument("--dry-run", action="store_true",
                        help="validate rows and report what would be fetched; no network")
    args = parser.parse_args(argv)

    if not shutil.which("yt-dlp"):
        raise SystemExit("yt-dlp not on PATH")
    work = args.work
    manifest_path = work / "manifest.jsonl"
    report_path = work / "fetch_report.jsonl"
    has_output = manifest_path.exists() or report_path.exists()
    if has_output and not args.resume:
        raise SystemExit(f"{work} already has fetch output; pick a fresh work dir or pass --resume")
    if args.dry_run:
        done = load_report_statuses(report_path) if args.resume else {}
        skip = {vid for vid, st in done.items()
                if st in ("done", "skipped") or (st == "failed" and not args.retry_failed)}
        for row in load_candidates(args.candidates, None):
            vid = str(row.get("video_id", ""))
            if vid in skip:
                continue
            print(json.dumps({"video_id": vid, "resumed": vid in done,
                              "license_ok": license_ok(row),
                              "language_ok": language_ok(row, args.lang,
                                                         strict_original=not args.allow_original_mismatch)}))
        return 0
    rows = load_candidates(args.candidates, None)
    if not rows:
        raise SystemExit("no candidate rows")
    done = load_report_statuses(report_path) if args.resume else {}
    skip = {vid for vid, st in done.items()
            if st in ("done", "skipped") or (st == "failed" and not args.retry_failed)}
    pending = [r for r in rows
               if str(r.get("video_id", "")) not in skip][: args.max_videos]
    if not pending:
        print("nothing to fetch: every candidate already has a report row", file=sys.stderr)
        return 0
    work.mkdir(parents=True, exist_ok=True)
    rng = random.Random()
    new_rows = 0
    # Reports and manifest rows are appended per video so an interrupted or
    # killed run (a coordinate job hitting --max-runtime) loses at most the
    # in-flight video; --resume picks up from fetch_report.jsonl.
    with report_path.open("a", encoding="utf-8") as report_file, \
            manifest_path.open("a", encoding="utf-8") as manifest_file:
        for row in pending:
            try:
                report = fetch_row(row, work, args, rng)
            except Blocked as error:
                print(f"youtube_fetch: stopping, {error}", file=sys.stderr)
                return 75
            manifest_rows = report.pop("manifest", [])
            report_file.write(json.dumps(report, ensure_ascii=False) + "\n")
            report_file.flush()
            for manifest_row in manifest_rows:
                manifest_file.write(json.dumps(manifest_row, ensure_ascii=False) + "\n")
            manifest_file.flush()
            new_rows += len(manifest_rows)
            print(json.dumps({k: report[k] for k in ("video_id", "status", "clips") if k in report}),
                  file=sys.stderr)
    prior = sum(1 for _ in manifest_path.open(encoding="utf-8")) - new_rows
    total = prior + new_rows
    print(f"{new_rows} new manifest rows ({total} total), {len(pending)} videos -> {work}")
    return 0 if total else 1


if __name__ == "__main__":
    sys.exit(main())
