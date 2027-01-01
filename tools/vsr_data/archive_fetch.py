# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Internet Archive pilot fetcher: item metadata -> SubRip timings -> source download -> manifest.

    uv run tools/vsr_data/archive_fetch.py candidates.jsonl WORK_DIR [--lang en]

Input rows are JSONL with archive.org fields: identifier (required), licenseurl,
title, language. licenseurl must pass permissive_license() (CC0/PDM/CC-BY family;
NC/SA/ND rejected). Per item the fetcher reads the metadata API, picks the smallest
playable video file (prefers .ogv, then .mp4), picks a SubRip/VTT caption (prefers
non-ASR files; *.asr.* captions are still used but flagged caption_kind "auto"),
parses cues with the YouTube fetcher's parser, downloads the whole source to
WORK_DIR/downloads/ and appends one manifest row per window with
`video_kind: "source"`; crop_video.py decodes each window straight from that
file, so no H.264/AAC section intermediate is written. archive_wave.py deletes a
source once all its rows are settled; a standalone run keeps it.

Only a source above --max-source-mb (or --no-whole-file) is cut into
WORK_DIR/videos/ over HTTP range requests (`video_kind: "section"`).

Provenance caveat: licenseurl is uploader-asserted. Rows are emitted for review;
the register gate still decides whether crop_video.py accepts them.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from youtube_fetch import parse_vtt, windows_from_cues  # noqa: E402

PROVENANCE_DEFAULT = "Internet Archive permissive uploads"
PROVENANCE_GOV = "Internet Archive gov.us film collections"
GOV_COLLECTIONS = {"us_congress", "usgovfilms", "usgov", "fedflix", "nasa"}
IA_DOWNLOAD = "https://archive.org/download"
IA_METADATA = "https://archive.org/metadata"
USER_AGENT = "comilla-vsr-data/0.1 (provenance research; contact via repo)"
DEFAULT_SLEEP = (0.5, 1.5)  # jittered seconds between archive.org items

SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
VIDEO_EXT = (".ogv", ".mp4", ".mkv", ".avi")
SUB_EXT = (".srt", ".vtt")
# *.auto.srt is the yt-dlp-style name for machine captions; *.en.srt on gov.* items
# is the committee's unofficial (human) transcript and stays "subs".
ASR_MARK = re.compile(r"\.asr\.|_asr|\.auto\.|auto-?caption", re.IGNORECASE)
# permissive_license: CC0, public-domain marks, CC BY any version. Everything else,
# including CC BY-SA and every NC/ND variant, fails.
PERMISSIVE_LICENSE = re.compile(
    r"publicdomain/(?:zero|mark)|licenses/publicdomain/|licenses/by/\d", re.IGNORECASE)


def http_json(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def permissive_license(licenseurl: str) -> bool:
    return bool(PERMISSIVE_LICENSE.search(str(licenseurl or "")))


def item_files(metadata: dict) -> list[dict]:
    return [f for f in metadata.get("files", []) if isinstance(f, dict)]


DERIVATIVE_MARK = re.compile(r"\.asf\.|_512kb|\.ff[_.]|_small|-small", re.IGNORECASE)


def pick_video(files: list[dict]) -> dict | None:
    """Main encode wins: h264 .mp4 first, then .ogv, smallest within a class.

    gov.* items ship several encodes of the same hearing; .asf.* and _512kb
    files are low-quality derivatives, and their ogv Theora track was found
    corrupt (2 frames over a 2 h programme) while the h264 mp4 is healthy.
    """
    videos = []
    for f in files:
        name = str(f.get("name", ""))
        lower = name.lower()
        if lower.endswith(VIDEO_EXT) and f.get("size") \
                and "/" not in name and not DERIVATIVE_MARK.search(name):
            videos.append((0 if lower.endswith(".mp4") else 1, int(f["size"]), f))
    if not videos:
        return None
    videos.sort(key=lambda t: (t[0], t[1]))
    return videos[0][2]


def pick_subtitle(files: list[dict]) -> dict | None:
    """Prefer a non-ASR SubRip/VTT; fall back to the smallest .asr. file."""
    subs = [f for f in files
            if str(f.get("name", "")).lower().endswith(SUB_EXT) and f.get("size")]
    if not subs:
        return None
    clean = [f for f in subs if not ASR_MARK.search(str(f.get("name", "")))]
    pool = clean or subs
    pool.sort(key=lambda f: int(f.get("size") or 0))
    return pool[0]


def caption_kind(name: str) -> str:
    """Matches the YouTube fetcher's vocabulary: "subs" = human-provided captions,
    "auto" = machine-generated. dataset_manifest.py holds back "auto" references."""
    return "auto" if ASR_MARK.search(name) else "subs"


def fetch_text(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8", errors="replace")


def cut_section(video_url: str, start: float, end: float, out: Path) -> bool:
    """ffmpeg range-fetches only the needed pages for ogg/mp4 over HTTP, or cuts
    a local file when video_url is a path. Ogg has no seek index, so HTTP cuts
    degenerate to a from-start scan; prefer --whole-file for anything but huge
    sources."""
    duration = max(0.5, end - start)
    done = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y",
         "-ss", f"{start:.2f}", "-t", f"{duration:.2f}", "-i", video_url,
         # gov.* encodes can carry a bogus 1000 fps timebase with duplicated
         # frames; crop_video rejects fps > 240 and would decode 33x too many.
         "-vf", "fps=25",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
         "-c:a", "aac", "-movflags", "+faststart", str(out)],
        capture_output=True, text=True, timeout=600)
    return done.returncode == 0 and out.is_file() and out.stat().st_size > 0


def download_source(url: str, dest: Path, timeout: int = 3600,
                   parts: int = 6) -> bool:
    """Download url to dest. archive.org throttles each connection to a few
    hundred KB/s but allows ~6 MB/s aggregate, so the file is split into
    parallel HTTP range parts and concatenated. Falls back to one stream when
    the server will not honour ranges."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(
        ["curl", "-sfIL", "-A", USER_AGENT, url], capture_output=True, text=True,
        timeout=120)
    final_url = url
    length = 0
    for line in head.stdout.splitlines():
        if line.lower().startswith("location:"):
            final_url = line.split(":", 1)[1].strip()
        elif line.lower().startswith("content-length:"):
            try:
                length = int(line.split(":", 1)[1].strip())
            except ValueError:
                length = 0
    if head.returncode != 0 or not length:
        return _download_single(final_url, dest, timeout)
    if parts <= 1 or length < 8 * 1024 * 1024:
        return _download_single(final_url, dest, timeout)
    chunk = (length + parts - 1) // parts
    part_paths = [dest.with_name(f".{dest.name}.part{i}") for i in range(parts)]
    procs = []
    try:
        for index, part in enumerate(part_paths):
            start = index * chunk
            end = min(length, start + chunk) - 1
            if start > end:
                part.touch()
                continue
            procs.append(subprocess.Popen(
                ["curl", "-sfL", "-A", USER_AGENT, "-r", f"{start}-{end}",
                 "-o", str(part), final_url],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        deadline = time.monotonic() + timeout
        for proc in procs:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or proc.wait(timeout=remaining) != 0:
                for other in procs:
                    other.kill()
                return False
        with dest.open("wb") as out:
            for part in part_paths:
                if not part.is_file():
                    return False
                with part.open("rb") as chunk_file:
                    shutil.copyfileobj(chunk_file, out, length=1024 * 1024)
                part.unlink()
        return dest.stat().st_size == length
    except (subprocess.TimeoutExpired, OSError):
        for proc in procs:
            proc.kill()
        return False
    finally:
        for part in part_paths:
            part.unlink(missing_ok=True)


def _download_single(url: str, dest: Path, timeout: int) -> bool:
    done = subprocess.run(
        ["curl", "-fL", "-C", "-", "--retry", "3", "--retry-delay", "5",
         "-A", USER_AGENT, "-o", str(dest), url],
        capture_output=True, text=True, timeout=timeout)
    return done.returncode == 0 and dest.is_file() and dest.stat().st_size > 0


class DiskPause(RuntimeError):
    """Downloading the next source would eat into --min-free-gib."""


def slug(text: str) -> str:
    folded = re.sub(r"[^A-Za-z0-9._-]+", "-", str(text)).strip("-.")
    return (folded or "unknown")[:60]


def fetch_item(row: dict, work: Path, args) -> dict:
    report: dict[str, Any] = {"identifier": row.get("identifier"), "title": row.get("title"),
              "clips": 0, "status": "pending"}
    ident = str(row.get("identifier", ""))
    if not SAFE_ID.fullmatch(ident):
        report.update(status="skipped", reason="bad identifier")
        return report
    licenseurl = str(row.get("licenseurl") or "")
    if not permissive_license(licenseurl):
        report.update(status="skipped", reason="licenseurl is not CC0/PDM/CC-BY")
        return report
    try:
        metadata = http_json(f"{IA_METADATA}/{ident}")
    except Exception as exc:  # noqa: BLE001 - network errors become report rows
        report.update(status="failed", reason=f"metadata fetch: {exc}"[:200])
        return report
    meta_license = str(metadata.get("metadata", {}).get("licenseurl") or licenseurl)
    if not permissive_license(meta_license):
        report.update(status="skipped",
                      reason=f"item licenseurl {meta_license!r} is not permissive")
        return report
    files = item_files(metadata)
    video = pick_video(files)
    sub = pick_subtitle(files)
    if video is None or sub is None:
        report.update(status="skipped",
                      reason="no playable video or no SubRip/VTT caption file")
        return report
    report["video_file"] = video["name"]
    report["caption_file"] = sub["name"]
    report["caption_kind"] = caption_kind(str(sub["name"]))
    try:
        raw = fetch_text(f"{IA_DOWNLOAD}/{ident}/{sub['name']}")
        cues = parse_vtt(raw)
    except Exception as exc:  # noqa: BLE001
        report.update(status="failed", reason=f"caption fetch/parse: {exc}"[:200])
        return report
    windows = windows_from_cues(cues, min_s=args.min_s, max_s=args.max_s)
    # gov.* ASR captions sometimes emit one cue per minute; such a window would
    # download minutes of video and still fail crop_video's frame cap. Drop it.
    windows = [w for w in windows if w.end - w.start <= args.max_window_s]
    if not windows:
        report.update(status="skipped", reason="no usable caption window")
        return report
    meta = metadata.get("metadata", {})
    collection = meta.get("collection")
    collections = {str(c) for c in collection} if isinstance(collection, list) else {
        str(collection)} if collection else set()
    speaker = slug(row.get("speaker") or (sorted(collections)[0] if collections else ident))
    provenance = str(row.get("provenance_id") or
                     (PROVENANCE_GOV if ident.startswith("gov.") or collections & GOV_COLLECTIONS
                      else PROVENANCE_DEFAULT))
    video_url = f"{IA_DOWNLOAD}/{ident}/{video['name']}"
    work.mkdir(parents=True, exist_ok=True)
    video_dir = work / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    source_bytes = int(video.get("size") or 0)
    whole = (args.whole_file and source_bytes
             and source_bytes <= args.max_source_mb * 1024 * 1024)
    local_source = None
    if whole:
        suffix = Path(str(video["name"])).suffix or ".bin"
        local_source = work / "downloads" / f"{ident}{suffix}"
        if not (local_source.is_file() and local_source.stat().st_size == source_bytes):
            free = shutil.disk_usage(work).free
            if args.min_free_gib > 0 and free - source_bytes < args.min_free_gib * 1024 ** 3:
                raise DiskPause(f"disk pause: {free / 1024 ** 3:.2f} GiB free at {work}, "
                                f"{ident} needs {source_bytes / 1024 ** 3:.2f} GiB above the "
                                f"{args.min_free_gib:.2f} GiB reserve")
            if not download_source(video_url, local_source):
                local_source.unlink(missing_ok=True)
                report.update(status="failed", reason="whole-file source download failed")
                return report
    report["source_download"] = "whole" if whole else "range"
    for index, window in enumerate(windows[: args.windows_per_item], 1):
        clip_id = f"{speaker}-{ident}-{index}"
        if local_source is not None:
            video_path = f"downloads/{local_source.name}"
        else:
            out = video_dir / f"{clip_id}.mp4"
            if not cut_section(video_url, window.start, window.end, out):
                report.setdefault("failed_sections", []).append(
                    {"start": round(window.start, 2), "end": round(window.end, 2)})
                continue
            video_path = f"videos/{out.name}"
        manifest_row = {
            "video_path": video_path,
            "video_kind": "source" if local_source is not None else "section",
            "transcript": window.text,
            "language": args.lang,
            "speaker_id": speaker,
            "license": meta_license,
            "provenance_id": provenance,
            "split": args.split,
            "clip_id": clip_id,
            "video_id": ident,
            "section": [round(window.start, 2), round(window.end, 2)],
            "caption_kind": report["caption_kind"],
            "source_file": video["name"],
        }
        report["clips"] += 1
        report.setdefault("manifest", []).append(manifest_row)
    report["status"] = "done" if report["clips"] else "failed"
    if report["status"] == "failed":
        report["reason"] = "all section downloads failed"
    return report


def load_candidates(path: Path, limit: int | None) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            row = json.loads(line)
            if row.get("identifier"):
                rows.append(row)
        if limit is not None and len(rows) >= limit:
            break
    return rows


def load_report_statuses(path: Path) -> dict[str, str]:
    """identifier -> status from an existing fetch_report.jsonl (resume support)."""
    statuses: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                row = json.loads(line)
                if row.get("identifier"):
                    statuses[str(row["identifier"])] = str(row.get("status", ""))
    return statuses


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("candidates", type=Path, help="JSONL of archive.org rows")
    parser.add_argument("work", type=Path, help="output dir for videos/, manifest.jsonl")
    parser.add_argument("--lang", default="en")
    parser.add_argument("--max-items", type=int, default=8)
    parser.add_argument("--windows-per-item", type=int, default=1)
    parser.add_argument("--min-s", type=float, default=5.0)
    parser.add_argument("--max-s", type=float, default=14.0)
    parser.add_argument("--max-window-s", type=float, default=20.0,
                        help="drop caption windows longer than this; they cannot crop")
    parser.add_argument("--whole-file", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="download the whole source video and let crop_video.py read "
                             "the sections from it (default); HTTP range cuts degenerate "
                             "to a from-start scan on ogg and crawl on mp4")
    parser.add_argument("--max-source-mb", type=float, default=1536.0,
                        help="whole-file downloads above this many MiB fall back to "
                             "per-section HTTP range cuts")
    parser.add_argument("--min-free-gib", type=float, default=0.0,
                        help="exit 75 before a download that would leave less than this free")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--sleep", type=float, nargs=2, default=list(DEFAULT_SLEEP),
                        metavar=("MIN", "MAX"), help="jittered sleep range between items")
    parser.add_argument("--resume", action="store_true",
                        help="continue an interrupted run: skip identifiers already in "
                             "WORK_DIR/fetch_report.jsonl and append to its outputs")
    parser.add_argument("--retry-failed", action="store_true",
                        help="with --resume, reprocess items whose last status was failed")
    parser.add_argument("--dry-run", action="store_true",
                        help="validate rows and report what would be fetched; no network")
    args = parser.parse_args(argv)

    rows = load_candidates(args.candidates, None)
    if not rows:
        raise SystemExit("no candidate rows")
    work = args.work
    manifest_path = work / "manifest.jsonl"
    report_path = work / "fetch_report.jsonl"
    has_output = manifest_path.exists() or report_path.exists()
    if has_output and not args.resume:
        raise SystemExit(f"{work} already has fetch output; pick a fresh work dir or pass --resume")
    if args.dry_run:
        done = load_report_statuses(report_path) if args.resume else {}
        skip = {i for i, st in done.items()
                if st in ("done", "skipped") or (st == "failed" and not args.retry_failed)}
        for row in rows[: args.max_items]:
            ident = str(row.get("identifier", ""))
            if ident in skip:
                continue
            print(json.dumps({"identifier": ident, "resumed": ident in done,
                              "licenseurl_ok": permissive_license(str(row.get("licenseurl", "")))}))
        return 0
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not on PATH")
    done = load_report_statuses(report_path) if args.resume else {}
    skip = {i for i, st in done.items()
            if st in ("done", "skipped") or (st == "failed" and not args.retry_failed)}
    pending = [r for r in rows
               if str(r.get("identifier", "")) not in skip][: args.max_items]
    if not pending:
        print("nothing to fetch: every candidate already has a report row", file=sys.stderr)
        return 0
    work.mkdir(parents=True, exist_ok=True)
    rng = random.Random()
    new_rows = 0
    # Manifest rows are written before the item's report row, so a killed run
    # repeats the in-flight item on --resume instead of losing its rows; the
    # clip_id check keeps that repeat from duplicating them.
    written = {json.loads(line)["clip_id"]
               for line in manifest_path.read_text(encoding="utf-8").split("\n")
               if line.strip()} if manifest_path.exists() else set()
    paused = False
    with report_path.open("a", encoding="utf-8") as report_file, \
            manifest_path.open("a", encoding="utf-8") as manifest_file:
        for row in pending:
            if args.sleep[1] > 0:
                time.sleep(rng.uniform(*args.sleep))
            try:
                report = fetch_item(row, work, args)
            except DiskPause as pause:
                print(str(pause), file=sys.stderr)
                paused = True
                break
            manifest_rows = [r for r in report.pop("manifest", [])
                             if r["clip_id"] not in written]
            for manifest_row in manifest_rows:
                manifest_file.write(json.dumps(manifest_row, ensure_ascii=False) + "\n")
                written.add(manifest_row["clip_id"])
            manifest_file.flush()
            report_file.write(json.dumps(report, ensure_ascii=False) + "\n")
            report_file.flush()
            new_rows += len(manifest_rows)
            print(json.dumps({k: report[k] for k in ("identifier", "status", "clips")
                              if k in report}), file=sys.stderr)
    total = sum(1 for _ in manifest_path.open(encoding="utf-8"))
    print(f"{new_rows} new manifest rows ({total} total), {len(pending)} items -> {work}")
    if paused:
        return 75
    return 0 if total else 1


if __name__ == "__main__":
    sys.exit(main())
