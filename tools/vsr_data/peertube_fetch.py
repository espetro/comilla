# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""PeerTube unlabeled-pool fetcher: instance API -> license/heuristic filter -> download -> manifest.

    uv run tools/vsr_data/peertube_fetch.py INSTANCES WORK_DIR [--max-videos 20]

INSTANCES is a text file with one PeerTube base URL per line (``https://framatube.org``);
JSONL rows with an ``instance`` key work too. For each instance, one at a time and in
order, the fetcher pages ``/api/v1/videos?sort=-publishedAt`` (public, unauthenticated),
keeps videos whose per-video ``licence.label`` is permissive — exactly ``Attribution``
(CC BY), ``CC0``, ``Public domain`` or ``Free of known copyright restrictions``; every
NC/SA/ND/ARR/unknown label and every other ``Attribution - ...`` variant is rejected —
then ranks survivors on title/description/channel/category heuristics borrowed from
candidate_filter.py (PeerTube has no transcripts and no durations proxy problem: the
API carries ``duration`` directly).

Downloads go through the video's ``fileUrl`` rows (direct progressive or fragmented-HLS
MP4 on the origin's media host), smallest file with audio+video first, capped by
--max-duration-s and
--max-filesize-mb. One instance is processed at a time with jittered sleeps between
API pages and downloads; the run pauses with exit 75 when WORK_DIR's volume has under
--min-free-gib free (5 GiB default, same gate as bulk_wave.py).

Output rows land in WORK_DIR/manifest.jsonl in the crop_video.py field shape, but with
``transcript: ""`` and ``caption_kind: "unlabeled"``: PeerTube carries no captions, so
pseudo_label.py must run the ASR pass and write manifest.pseudo.jsonl before
crop_video.py sees the batch. fetch_report.jsonl is the resumability ledger, keyed by
``instance|uuid``; --resume skips reported videos, --retry-failed reprocesses failures.

Provenance caveat: licence labels are uploader-asserted. Rows carry
``provenance_id`` ``PeerTube`` (a candidate register row) until per-instance review
promotes it; crop_video.py refuses them until then, which is the intended gate.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import candidate_filter as cf  # noqa: E402
from youtube_fetch import SAFE_ID  # noqa: E402

PROVENANCE_ID = "PeerTube"
USER_AGENT = "comilla-vsr-data/0.1 (provenance research; contact via repo)"
DEFAULT_SLEEP = (4.0, 8.0)
DEFAULT_MIN_FREE_GIB = 5.0

# PeerTube licence labels come in two dialects: the built-in list ("Attribution",
# "Public domain", ...) and Creative-Commons strings ("CC BY 4.0", "CC0 1.0",
# "CC BY-NC-SA 4.0"). Whitelist is exact/prefix match after the reject scan:
# "Attribution - Share Alike" and "CC BY-SA" contain the word Attribution/CC BY but
# are SA/NC/ND and must never pass.
LICENSE_PASS = {
    "attribution": "CC BY (PeerTube 'Attribution')",
    "cc0": "CC0",
    "public domain": "public domain",
    "free of known copyright restrictions": "public domain (free of known restrictions)",
}
REJECT_MARK = re.compile(r"non ?commercial|share ?alike|no ?deriv|all rights reserved|"
                         r"^unknown$|\bNC\b|\bSA\b|\bND\b", re.IGNORECASE)
CC0_LABEL = re.compile(r"^cc0\b", re.IGNORECASE)
CC_BY_LABEL = re.compile(r"^cc[ -]?by(\s|$)", re.IGNORECASE)

# Category ids mirror YouTube's list; talking-head formats cluster in these.
CATEGORY_POSITIVE = {"education", "science & technology", "news & politics",
                     "howto & style"}
MIN_DURATION_S = 30.0


def http_json(url: str, timeout: int = 60) -> dict | list:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def license_ok(label: str) -> str | None:
    """Mapped license string when the PeerTube label passes, else None."""
    text = str(label or "").strip()
    if not text or REJECT_MARK.search(text):
        return None
    low = text.lower()
    if low in LICENSE_PASS:
        return LICENSE_PASS[low]
    if CC0_LABEL.match(text):
        return "CC0"
    if CC_BY_LABEL.match(text):
        return "CC BY"
    if "public domain" in low or "free of known copyright" in low:
        return "public domain"
    return None


def slug(text: str, limit: int = 60) -> str:
    folded = re.sub(r"[^A-Za-z0-9._-]+", "-", str(text)).strip("-.")
    return (folded or "unknown")[:limit]


def score_video(video: dict) -> tuple[float, list[str]] | None:
    """Talking-head likelihood from what the API knows. None = hard-gated out."""
    channel = video.get("channel") or {}
    category = video.get("category") or {}
    haystack = " ".join(str(video.get(k) or "") for k in ("name", "description"))
    context = f"{haystack} {channel.get('displayName') or channel.get('name') or ''} " \
              f"{category.get('label') or ''}"
    if cf.hard_visual_negative({"title": haystack, "channel": context}):
        return None
    score = 0.5
    reasons: list[str] = []
    for hit in cf._keyword_hits(haystack, cf.POSITIVE):
        score += 0.08
        reasons.append(f"title:+{hit.strip()}")
    for hit in cf._keyword_hits(haystack, cf.NEGATIVE):
        score -= 0.12
        reasons.append(f"title:-{hit.strip()}")
    channel_name = str(channel.get("displayName") or channel.get("name") or "")
    for hit in cf._keyword_hits(channel_name, cf.POSITIVE):
        score += 0.04
        reasons.append(f"channel:+{hit.strip()}")
    for hit in cf._keyword_hits(channel_name, cf.NEGATIVE):
        score -= 0.06
        reasons.append(f"channel:-{hit.strip()}")
    cat = str(category.get("label") or "").lower()
    if cat in CATEGORY_POSITIVE:
        score += 0.05
        reasons.append(f"category:+{cat}")
    try:
        duration = float(video.get("duration") or 0)
    except (TypeError, ValueError):
        duration = 0.0
    if 120 <= duration <= 7200:
        score += 0.05
        reasons.append("talk-length duration")
    elif duration and (duration < MIN_DURATION_S or duration > 14400):
        score -= 0.15
        reasons.append("duration outside talk range")
    return min(1.0, max(0.0, score)), reasons


def list_videos(instance: str, pages: int, count: int, search: str | None,
                sleep: tuple[float, float], rng: random.Random) -> list[dict]:
    """Page the public video list newest-first. One instance at a time by caller."""
    base = instance.rstrip("/")
    videos: list[dict] = []
    for page in range(pages):
        params = f"sort=-publishedAt&count={count}&skip={page * count}"
        if search:
            params += f"&search={urllib.parse.quote(search)}"
        data = http_json(f"{base}/api/v1/videos?{params}")
        batch = data.get("data", []) if isinstance(data, dict) else []
        videos.extend(v for v in batch if isinstance(v, dict))
        total = int(data.get("total", 0)) if isinstance(data, dict) else 0
        if not batch or len(videos) >= total:
            break
        if page + 1 < pages:
            time.sleep(rng.uniform(*sleep))
    return videos


def video_detail(instance: str, uuid: str) -> dict | None:
    base = instance.rstrip("/")
    try:
        data = http_json(f"{base}/api/v1/videos/{uuid}", timeout=60)
    except Exception:  # noqa: BLE001 - network errors become report rows upstream
        return None
    return data if isinstance(data, dict) else None


def detail_files(detail: dict) -> list[dict]:
    """Progressive and fragmented-HLS file rows exposed by one video detail."""
    files = [f for f in (detail.get("files") or []) if isinstance(f, dict)]
    for playlist in detail.get("streamingPlaylists") or []:
        if isinstance(playlist, dict):
            files.extend(f for f in (playlist.get("files") or []) if isinstance(f, dict))
    return files


def pick_file(files: list[dict], max_height: int) -> dict | None:
    """Smallest MP4 with audio+video, preferring <= max_height."""
    usable = [f for f in files
              if isinstance(f, dict) and f.get("fileUrl") and f.get("hasAudio")
              and f.get("hasVideo") and f.get("size")]
    if not usable:
        return None
    def height(f: dict) -> int:
        res = f.get("resolution") or {}
        return int(res.get("height") or res.get("id") or f.get("height") or 0)
    low = [f for f in usable if 0 < height(f) <= max_height]
    pool = low or usable
    return min(pool, key=lambda f: int(f.get("size") or 0))


def free_gib(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / (1024 ** 3)


def download(url: str, dest: Path, timeout: int = 900) -> int:
    """Streamed plain-HTTP download; returns bytes written."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    written = 0
    partial = dest.with_suffix(dest.suffix + ".partial")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, \
                partial.open("wb") as sink:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                sink.write(chunk)
                written += len(chunk)
        partial.replace(dest)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    return written


def fetch_video(video: dict, detail: dict, instance: str, work: Path, args) -> dict[str, Any]:
    """Download one license-passing candidate and emit its manifest row."""
    uuid = str(video.get("uuid") or video.get("shortUUID") or video.get("id"))
    report: dict[str, Any] = {"video_id": uuid, "instance": instance, "title": video.get("name"),
              "status": "pending"}
    if not SAFE_ID.fullmatch(uuid):
        report.update(status="skipped", reason="unsafe uuid")
        return report
    licence_label = str((video.get("licence") or {}).get("label")
                        or (detail.get("licence") or {}).get("label") or "")
    mapped = license_ok(licence_label)
    if mapped is None:
        report.update(status="skipped", reason=f"licence {licence_label!r} not permissive")
        return report
    try:
        duration = float(video.get("duration") or detail.get("duration") or 0)
    except (TypeError, ValueError):
        duration = 0.0
    if duration and (duration < args.min_duration_s or duration > args.max_duration_s):
        report.update(status="skipped",
                      reason=f"duration {duration:.0f}s outside bounds")
        return report
    lang = str((video.get("language") or {}).get("id")
               or (detail.get("language") or {}).get("id") or "")
    if args.lang != "any" and lang != args.lang:
        report.update(status="skipped", reason=f"language {lang!r} != {args.lang!r}")
        return report
    channel = video.get("channel") or detail.get("channel") or {}
    speaker = slug(f"{channel.get('displayName') or channel.get('name') or 'unknown'}-"
                   f"{(channel.get('host') or instance).split('//')[-1].split('/')[0]}")
    score = score_video(video)
    files = detail_files(detail)
    chosen = pick_file(files, args.max_height)
    if chosen is None:
        report.update(status="skipped", reason="no MP4 file with audio+video")
        return report
    size = int(chosen.get("size") or 0)
    if size > args.max_filesize_mb * 1024 * 1024:
        report.update(status="skipped",
                      reason=f"file {size / 2**20:.0f} MiB over --max-filesize-mb")
        return report
    available = free_gib(work)
    if available < args.min_free_gib:
        raise DiskPause(f"disk pause: {available:.2f} GiB free at {work}, "
                        f"need {args.min_free_gib:.2f}")
    video_dir = work / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    name = f"{speaker}-{uuid}.mp4"
    dest = video_dir / name
    # fileUrl is the direct media URL; on federated items it can 404, so fall back
    # to the instance's own download endpoint before giving up.
    urls = [str(chosen["fileUrl"])]
    if chosen.get("fileDownloadUrl"):
        urls.append(str(chosen["fileDownloadUrl"]))
    written = 0
    last_error: Exception | None = None
    for url in urls:
        try:
            written = download(url, dest)
            break
        except Exception as exc:  # noqa: BLE001 - try the next mirror
            last_error = exc
            dest.unlink(missing_ok=True)
    if not written:
        report.update(status="failed",
                      reason=f"download: {last_error}"[:200])
        return report
    res = chosen.get("resolution") or {}
    report.update(status="done", bytes=written, file_mb=round(written / 2**20, 1),
                  resolution=res.get("label"), duration_s=round(duration, 1),
                  license=mapped, licence_label=licence_label,
                  caption_languages=video.get("captionLanguages"))
    manifest_row = {
        "video_path": f"videos/{dest.name}",
        "transcript": "",
        "language": lang or args.lang,
        "speaker_id": speaker,
        "license": mapped,
        "provenance_id": PROVENANCE_ID,
        "split": args.split,
        "clip_id": f"{speaker}-{uuid}",
        "video_id": uuid,
        "instance": instance,
        "video_url": video.get("url") or f"{instance}/videos/watch/{uuid}",
        "section": [0.0, round(duration, 2)],
        "caption_kind": "unlabeled",
        "label_source": "pending-asr",
        "licence_label": licence_label,
        "duration_s": round(duration, 1),
        "vsr_score": round(score[0], 4) if score else None,
        "vsr_reasons": score[1] if score else [],
    }
    report["manifest"] = [manifest_row]
    report["clips"] = 1
    return report


class DiskPause(Exception):
    pass


def load_instances(path: Path) -> list[str]:
    instances = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("{"):
            row = json.loads(line)
            line = str(row.get("instance") or "")
        line = line.rstrip("/")
        if line.startswith("http") and line not in instances:
            instances.append(line)
    return instances


def load_report_statuses(path: Path) -> dict[str, str]:
    statuses: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                row = json.loads(line)
                if row.get("video_id") and row.get("instance"):
                    statuses[f"{row['instance']}|{row['video_id']}"] = str(row.get("status", ""))
    return statuses


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("instances", type=Path, help="file: one instance base URL per line")
    parser.add_argument("work", type=Path, help="output dir for videos/, manifest.jsonl")
    parser.add_argument("--max-videos", type=int, default=20,
                        help="total downloads across all instances")
    parser.add_argument("--pages", type=int, default=3,
                        help="list pages per instance (count=100 each)")
    parser.add_argument("--count", type=int, default=100, help="videos per API page")
    parser.add_argument("--search", default=None, help="optional PeerTube search filter")
    parser.add_argument("--lang", default="en", help="required language id, or 'any'")
    parser.add_argument("--min-duration-s", type=float, default=MIN_DURATION_S)
    parser.add_argument("--max-duration-s", type=float, default=7200.0)
    parser.add_argument("--max-height", type=int, default=480,
                        help="prefer files at or under this height")
    parser.add_argument("--max-filesize-mb", type=float, default=2048.0)
    parser.add_argument("--min-score", type=float, default=0.0,
                        help="drop candidates below this vsr_score")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--sleep", type=float, nargs=2, default=list(DEFAULT_SLEEP),
                        metavar=("MIN", "MAX"), help="jittered sleep between API/download calls")
    parser.add_argument("--min-free-gib", type=float, default=DEFAULT_MIN_FREE_GIB)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--only", type=Path, default=None,
                        help="JSONL of video_id (or uuid) values; skip everything else")
    parser.add_argument("--dry-run", action="store_true",
                        help="list filtered candidates; no downloads")
    args = parser.parse_args(argv)

    instances = load_instances(args.instances)
    if not instances:
        raise SystemExit("no instance URLs in instances file")
    work = args.work
    manifest_path = work / "manifest.jsonl"
    report_path = work / "fetch_report.jsonl"
    has_output = manifest_path.exists() or report_path.exists()
    if has_output and not args.resume:
        raise SystemExit(f"{work} already has fetch output; pick a fresh work dir or --resume")
    done = load_report_statuses(report_path) if args.resume else {}
    skip = {k for k, st in done.items()
            if st in ("done", "skipped") or (st == "failed" and not args.retry_failed)}
    only: set[str] | None = None
    if args.only is not None:
        only = set()
        for row in args.only.read_text(encoding="utf-8").splitlines():
            line = row.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("{"):
                data = json.loads(line)
                only.add(str(data.get("video_id") or data.get("uuid") or ""))
            else:
                only.add(line)
        only.discard("")

    rng = random.Random()
    fetched = 0
    if args.dry_run:
        seen_uuids: set[str] = set()
        for instance in instances:
            videos = list_videos(instance, args.pages, args.count, args.search,
                                 tuple(args.sleep), rng)
            print(f"{instance}: {len(videos)} listed", file=sys.stderr)
            for video in videos:
                uuid = str(video.get("uuid") or video.get("shortUUID")
                           or video.get("id") or "")
                if uuid in seen_uuids:
                    continue  # federation mirrors the same video on many instances
                seen_uuids.add(uuid)
                if only is not None and uuid not in only:
                    continue
                licence_label = str((video.get("licence") or {}).get("label") or "")
                mapped = license_ok(licence_label)
                lang = str((video.get("language") or {}).get("id") or "")
                try:
                    duration = float(video.get("duration") or 0)
                except (TypeError, ValueError):
                    duration = 0.0
                scored = score_video(video)
                print(json.dumps({
                    "key": f"{instance}|{uuid}", "title": video.get("name"),
                    "licence": licence_label, "license_ok": bool(mapped),
                    "mapped_license": mapped, "language": lang,
                    "duration_s": duration,
                    "vsr_score": round(scored[0], 4) if scored else None,
                    "vsr_reasons": scored[1] if scored else [],
                    "hard_gated": scored is None}))
        return 0
    work.mkdir(parents=True, exist_ok=True)
    seen_uuids: set[str] = set()
    try:
        require = free_gib(work)
        if require < args.min_free_gib:
            raise DiskPause(f"disk pause: {require:.2f} GiB free at {work}, "
                            f"need {args.min_free_gib:.2f}")
        with report_path.open("a", encoding="utf-8") as report_file, \
                manifest_path.open("a", encoding="utf-8") as manifest_file:
            for instance in instances:
                if fetched >= args.max_videos:
                    break
                videos = list_videos(instance, args.pages, args.count, args.search,
                                     tuple(args.sleep), rng)
                print(f"{instance}: {len(videos)} listed", file=sys.stderr, flush=True)
                for video in videos:
                    if fetched >= args.max_videos:
                        break
                    uuid = str(video.get("uuid") or video.get("shortUUID")
                               or video.get("id") or "")
                    if uuid in seen_uuids:
                        continue  # federation mirrors the same video on many instances
                    seen_uuids.add(uuid)
                    if only is not None and uuid not in only:
                        continue
                    key = f"{instance}|{uuid}"
                    if key in skip:
                        continue
                    licence_label = str((video.get("licence") or {}).get("label") or "")
                    mapped = license_ok(licence_label)
                    lang = str((video.get("language") or {}).get("id") or "")
                    try:
                        duration = float(video.get("duration") or 0)
                    except (TypeError, ValueError):
                        duration = 0.0
                    scored = score_video(video)
                    if mapped is None or scored is None \
                            or scored[0] < args.min_score \
                            or (args.lang != "any" and lang != args.lang) \
                            or not (args.min_duration_s <= duration <= args.max_duration_s):
                        # Cheap pre-filter: no detail fetch for rows that cannot pass.
                        reason = ("licence" if mapped is None else
                                  "heuristic gate" if scored is None else
                                  "score" if scored[0] < args.min_score else
                                  "language" if args.lang != "any" and lang != args.lang
                                  else "duration")
                        report: dict[str, Any] = {"video_id": uuid, "instance": instance,
                                                  "title": video.get("name"), "status": "skipped",
                                                  "reason": f"pre-filter: {reason}"}
                        report_file.write(json.dumps(report, ensure_ascii=False) + "\n")
                        report_file.flush()
                        skip.add(key)
                        continue
                    time.sleep(rng.uniform(*tuple(args.sleep)))
                    detail = video_detail(instance, uuid)
                    if detail is None:
                        report = {"video_id": uuid, "instance": instance,
                                  "title": video.get("name"), "status": "failed",
                                  "reason": "video detail fetch failed"}
                    else:
                        report = fetch_video(video, detail, instance, work, args)
                    manifest_rows = report.pop("manifest", [])
                    report_file.write(json.dumps(report, ensure_ascii=False) + "\n")
                    report_file.flush()
                    for row in manifest_rows:
                        manifest_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                    manifest_file.flush()
                    fetched += report.get("clips", 0)
                    print(json.dumps({k: report[k] for k in
                                      ("video_id", "instance", "status", "clips")
                                      if k in report}), file=sys.stderr, flush=True)
    except DiskPause as error:
        print(str(error), file=sys.stderr)
        return 75
    total = sum(1 for _ in manifest_path.open(encoding="utf-8")) \
        if manifest_path.exists() else 0
    print(f"{fetched} new manifest rows ({total} total) -> {work}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
