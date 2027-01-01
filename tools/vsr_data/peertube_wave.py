# /// script
# requires-python = "==3.12.*"
# dependencies = []
# ///
"""PeerTube SSL wave planner: catalog scans -> disjoint ssl_pool mine sources.

    uv run tools/vsr_data/peertube_wave.py plan SCANS.jsonl OUT_DIR [--seats 1] [--per-seat 20]
    uv run tools/vsr_data/peertube_wave.py sources MANIFEST.jsonl OUT.jsonl
    uv run tools/vsr_data/peertube_wave.py emit OUT_DIR [--pool POOL]

`plan` reads instance/query scan JSONL (peertube_fetch --dry-run lines, catalog
dumps, or rows that already carry license/language fields), drops federated
duplicate uuids, rejects non-permissive licences and the wrong language, and
writes OUT_DIR/sources-seatM.jsonl. Those files are catalog shards: they keep
`license`, `provenance_id` (`PeerTube`), `instance` and `speaker_id` so a later
fetch plus `sources` can feed `ssl_pool.py mine`. `emit` prints coordinate
enqueue commands for those shards and never starts a harvest.

Exclusion sources, all read-only: the pool's videos.jsonl, every
vsr-en-peertube*/fetch_report.jsonl under the tmp work root, and any existing
sources-*.jsonl under that root (queued waves count as in-flight). Two planners
must not write the same OUT_DIR: claim OUT_DIR/.plan.lock with O_EXCL first.

PeerTube register rows stay candidate/staging. `ssl_pool.py mine` will skip them
until docs/provenance-register.md is promoted; this tool does not promote them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import peertube_fetch as pf  # noqa: E402
from bulk_wave import jsonl  # noqa: E402
from youtube_fetch import SAFE_ID  # noqa: E402

REPORT = "videos.jsonl"
PROVENANCE_ID = pf.PROVENANCE_ID
DEFAULT_POOL = Path("/Volumes/sddhub/agents/comilla-datasets/comilla-ssl-pool")
DEFAULT_TMP = Path("/Volumes/sddhub/agents/tmp")
FETCH_GLOBS = ("vsr-en-peertube*/**/fetch_report.jsonl", "vsr-en-peertube-ssl-*/**/fetch_report.jsonl")
WAVE_GLOBS = ("vsr-en-peertube*/sources*.jsonl",)


def video_uuid(row: dict) -> str:
    key = str(row.get("key") or "")
    if "|" in key and not row.get("video_id") and not row.get("uuid"):
        return key.split("|", 1)[1]
    return str(row.get("video_id") or row.get("uuid") or row.get("shortUUID") or row.get("id") or "")


def instance_of(row: dict) -> str:
    key = str(row.get("key") or "")
    if "|" in key and not row.get("instance"):
        return key.split("|", 1)[0].rstrip("/")
    return str(row.get("instance") or "").rstrip("/")


def language_of(row: dict) -> str:
    lang = row.get("language")
    if isinstance(lang, dict):
        return str(lang.get("id") or "")
    return str(lang or "")


def licence_label_of(row: dict) -> str:
    if row.get("licence_label"):
        return str(row["licence_label"])
    if row.get("licence"):
        licence = row["licence"]
        if isinstance(licence, dict):
            return str(licence.get("label") or "")
        return str(licence)
    return str(row.get("license") or "")


def mapped_license(row: dict) -> str | None:
    if row.get("mapped_license"):
        return str(row["mapped_license"]) or None
    if row.get("license_ok") is False:
        return None
    if row.get("license") and not isinstance(row.get("licence"), dict):
        mapped = pf.license_ok(str(row["license"]))
        if mapped:
            return mapped
        # Already-mapped fetch rows ("CC BY (PeerTube 'Attribution')") pass through.
        if "CC BY" in str(row["license"]) or str(row["license"]).startswith("CC0") \
                or "public domain" in str(row["license"]).lower():
            return str(row["license"])
    return pf.license_ok(licence_label_of(row))


def duration_of(row: dict) -> float:
    try:
        return float(row.get("duration_s") or row.get("duration") or 0)
    except (TypeError, ValueError):
        return 0.0


def download_meta(detail: dict) -> dict:
    """Offline download metadata from a video-detail payload (progressive or HLS)."""
    progressive = [f for f in (detail.get("files") or []) if isinstance(f, dict)]
    hls = []
    for playlist in detail.get("streamingPlaylists") or []:
        if isinstance(playlist, dict):
            hls.extend(f for f in (playlist.get("files") or []) if isinstance(f, dict))
    files = pf.detail_files(detail)
    chosen = pf.pick_file(files, 480)
    if chosen is None:
        return {"download_kind": None}
    kind = "progressive" if any(chosen is item for item in progressive) else "fragmented-hls"
    res = chosen.get("resolution") or {}
    return {
        "download_kind": kind,
        "file_url": chosen.get("fileUrl"),
        "file_download_url": chosen.get("fileDownloadUrl"),
        "file_size": int(chosen.get("size") or 0),
        "resolution": res.get("label") or res.get("height") or res.get("id"),
    }


def speaker_of(row: dict, instance: str = "") -> str:
    if row.get("speaker_id"):
        return pf.slug(str(row["speaker_id"]))
    channel = row.get("channel") or {}
    if isinstance(channel, dict):
        host = str(channel.get("host") or instance or "unknown")
        name = str(channel.get("displayName") or channel.get("name") or "unknown")
        return pf.slug(f"{name}-{host.split('//')[-1].split('/')[0]}")
    return pf.slug(str(channel or instance or video_uuid(row) or "unknown"))


def scan_row(row: dict, *, lang: str = "en", min_duration_s: float = pf.MIN_DURATION_S,
             max_duration_s: float = 7200.0, min_score: float = 0.0) -> dict | None:
    """A catalog row the wave may plan, or None when licence/language/heuristic fail."""
    uuid = video_uuid(row)
    instance = instance_of(row)
    if not uuid or not SAFE_ID.fullmatch(uuid) or not instance.startswith("http"):
        return None
    mapped = mapped_license(row)
    if mapped is None:
        return None
    language = language_of(row)
    if lang != "any" and language != lang:
        return None
    duration = duration_of(row)
    if duration and not (min_duration_s <= duration <= max_duration_s):
        return None
    if row.get("hard_gated"):
        return None
    score = row.get("vsr_score")
    reasons = row.get("vsr_reasons") or []
    if score is None and ("name" in row or "description" in row or "category" in row):
        scored = pf.score_video(row)
        if scored is None:
            return None
        score, reasons = scored
    if score is not None and float(score) < min_score:
        return None
    out = {
        "video_id": uuid,
        "instance": instance,
        "speaker_id": speaker_of(row, instance),
        "license": mapped,
        "licence_label": licence_label_of(row),
        "provenance_id": PROVENANCE_ID,
        "language": language or lang,
        "duration_s": round(duration, 1) if duration else 0.0,
        "labeled": [],
        "title": row.get("title") or row.get("name"),
        "video_url": row.get("video_url") or row.get("url")
                     or f"{instance}/videos/watch/{uuid}",
    }
    if score is not None:
        out["vsr_score"] = round(float(score), 4)
        out["vsr_reasons"] = list(reasons)
    if row.get("file_url") or row.get("download_kind"):
        out["download_kind"] = row.get("download_kind")
        out["file_url"] = row.get("file_url")
        out["file_size"] = row.get("file_size")
        out["resolution"] = row.get("resolution")
    elif row.get("files") or row.get("streamingPlaylists"):
        out.update({k: v for k, v in download_meta(row).items() if v is not None})
    return out


def dedupe_scans(rows: list[dict], *, lang: str = "en", min_score: float = 0.0) -> list[dict]:
    """First uuid wins: federation repeats the same video on many instances."""
    seen: set[str] = set()
    out: list[dict] = []
    for row in rows:
        candidate = scan_row(row, lang=lang, min_score=min_score)
        if candidate is None or candidate["video_id"] in seen:
            continue
        seen.add(candidate["video_id"])
        out.append(candidate)
    return out


def mine_row(row: dict) -> dict:
    """ssl_pool.py mine fields, plus PeerTube fetch keys. No video_path until sources()."""
    return {
        "video_id": row["video_id"],
        "speaker_id": row["speaker_id"],
        "license": row["license"],
        "provenance_id": row.get("provenance_id") or PROVENANCE_ID,
        "labeled": row.get("labeled") or [],
        "instance": row["instance"],
        "video_url": row.get("video_url") or f"{row['instance']}/videos/watch/{row['video_id']}",
        "licence_label": row.get("licence_label") or "",
        "language": row.get("language") or "en",
        "duration_s": row.get("duration_s") or 0.0,
    }


def sources_from_manifest(rows: list[dict]) -> list[dict]:
    """Turn peertube_fetch manifest rows into local-file mine sources."""
    out, seen = [], set()
    for row in rows:
        uuid = video_uuid(row)
        if not uuid or uuid in seen:
            continue
        path = row.get("video_path")
        if not path:
            continue
        mapped = mapped_license(row)
        if mapped is None:
            continue
        seen.add(uuid)
        item = mine_row({**row, "license": mapped, "video_id": uuid})
        item["video_path"] = path
        out.append(item)
    return out


def load_used(pool: Path, work_root: Path) -> set[str]:
    used = {r["video_id"] for r in jsonl(pool / REPORT) if r.get("video_id")}
    for pattern in FETCH_GLOBS:
        for report in sorted(work_root.glob(pattern)):
            used |= {r["video_id"] for r in jsonl(report) if r.get("video_id")}
    for pattern in WAVE_GLOBS:
        for sources in sorted(work_root.glob(pattern)):
            used |= {r["video_id"] for r in jsonl(sources) if r.get("video_id")}
    return used


def plan(candidates: list[dict], used: set[str], seats: int, per_seat: int) -> list[list[dict]]:
    stream = []
    limit = seats * per_seat if per_seat > 0 else 0
    for row in candidates:
        if limit > 0 and len(stream) >= limit:
            break
        video = row["video_id"]
        if video in used:
            continue
        used.add(video)
        stream.append(mine_row(row))
    return [stream[index::seats] for index in range(seats)]


def cmd_plan(args: argparse.Namespace) -> int:
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    claim = out_dir / ".plan.lock"
    try:
        fd = claim.open("x")
    except FileExistsError:
        print(f"another planner holds {claim}", file=sys.stderr)
        return 75
    with fd:
        used = load_used(args.pool, args.work_root)
        already = len(used)
        scans = dedupe_scans(jsonl(args.scans), lang=args.lang, min_score=args.min_score)
        shards = plan(scans, used, args.seats, args.per_seat)
        for index, shard in enumerate(shards):
            seat = out_dir / f"sources-seat{index}.jsonl"
            seat.write_text("".join(json.dumps(r) + "\n" for r in shard))
            print(f"seat {index}: {len(shard)} sources -> {seat}")
        print(f"excluded {already} used/in-flight ids; catalog kept {len(scans)}")
    return 0


def cmd_sources(args: argparse.Namespace) -> int:
    rows = sources_from_manifest(jsonl(args.manifest))
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} mine sources -> {args.out}")
    return 0 if rows else 1


def cmd_emit(args: argparse.Namespace) -> int:
    out_dir: Path = args.out_dir
    seats = sorted(out_dir.glob("sources-seat*.jsonl"))
    if not seats:
        print(f"no sources-seat*.jsonl under {out_dir}", file=sys.stderr)
        return 1
    for seat in seats:
        with seat.open() as handle:
            n = sum(1 for _ in handle)
        work = out_dir / f"work-{seat.stem}"
        mine_sources = out_dir / f"mine-{seat.stem}.jsonl"
        name = f"{out_dir.name}-{seat.stem}"
        print(f"coordinate enqueue --lane batch --repo {name} --max-runtime {args.max_runtime} -- "
              f"uv run tools/vsr_data/peertube_fetch.py {seat} {work} "
              f"--only {seat} --max-videos {n} --lang {args.lang} --resume")
        print(f"# {n} catalog videos; PeerTube HTTP, do not take a YouTube fetch seat")
        print(f"# after fetch: uv run tools/vsr_data/peertube_wave.py sources {work}/manifest.jsonl {mine_sources}")
        print(f"coordinate enqueue --lane batch --slot cpu-crop --repo {name}-mine "
              f"--max-runtime {args.max_runtime} -- "
              f"uv run tools/vsr_data/ssl_pool.py mine {mine_sources} {args.pool} "
              f"--work {work}/ssl-work --max-videos 0 --max-minutes {args.max_minutes} "
              f"--min-free-gib 8")
        print("# mine skips PeerTube until the register row is promoted from candidate")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("plan", help="write disjoint wave source shards")
    p.add_argument("scans", type=Path, help="instance/query scan JSONL")
    p.add_argument("out_dir", type=Path, help="wave dir; gets sources-seatM.jsonl")
    p.add_argument("--seats", type=int, default=1, help="disjoint shards to write")
    p.add_argument("--per-seat", type=int, default=20, help="sources per seat; 0 = all")
    p.add_argument("--lang", default="en")
    p.add_argument("--min-score", type=float, default=0.0)
    p.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    p.add_argument("--work-root", type=Path, default=DEFAULT_TMP)
    p.set_defaults(run=cmd_plan)
    p = commands.add_parser("sources", help="manifest.jsonl -> mine JSONL with video_path")
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.set_defaults(run=cmd_sources)
    p = commands.add_parser("emit", help="print coordinate enqueue commands (never runs them)")
    p.add_argument("out_dir", type=Path)
    p.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    p.add_argument("--lang", default="en")
    p.add_argument("--max-minutes", type=float, default=720.0)
    p.add_argument("--max-runtime", type=int, default=14400)
    p.set_defaults(run=cmd_emit)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
