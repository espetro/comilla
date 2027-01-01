# /// script
# requires-python = "==3.12.*"
# dependencies = []
# ///
"""Source-wave planner for the English SSL harvest.

    uv run tools/vsr_data/ssl_wave.py plan CANDIDATES.jsonl OUT_DIR [--seats 2] [--per-seat 500]
    uv run tools/vsr_data/ssl_wave.py emit OUT_DIR [--pool POOL] [--work-root DIR]

`plan` writes OUT_DIR/wave-N/sources-seatM.jsonl: disjoint shards of the ranked
YouTube-Commons candidates, excluding ids any fetch run or miner has already
touched (completed *and* in-flight, per ~/rules/harvest.md). Rows become
ssl_pool.py mine source rows. `emit` prints the safe `coordinate enqueue`
commands for a bounded number of yt-fetch seats; it never starts jobs itself.

Exclusion sources, all read-only: the shared pool's videos.jsonl (every miner
appends under a flock), english-used-ids.jsonl (hours_en.py's ledger of all
fetch-touched ids), every vsr-en*/fetch_report.jsonl under the tmp work root,
and any existing sources-*.jsonl wave files under the same root (a queued
wave's files count as in-flight). Two planners must not write waves from the
same candidate file concurrently: claim OUT_DIR/.plan.lock with O_EXCL first.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bulk_wave import jsonl  # noqa: E402

REPORT = "videos.jsonl"  # ssl_pool.py's report name, mirrored to stay import-light
MANIFEST = "pool_manifest.jsonl"


def new_source_rows(candidates: list[dict], used: set[str], limit: int,
                    prefer: frozenset[str]) -> list[dict]:
    """Source rows for CC, English candidates no fetch run has touched. Same filter
    as ssl_pool.new_sources, without importing ssl_pool (numpy/mediapipe)."""
    from youtube_fetch import SAFE_ID, license_ok, language_ok, PROVENANCE_ID

    def speaker_of(row: dict) -> str:
        from youtube_fetch import slug
        return slug(row.get("channel_id") or row.get("channel") or str(row.get("video_id", "")))

    rows = []
    for row in sorted(candidates, key=lambda r: speaker_of(r) not in prefer):
        video = str(row.get("video_id", ""))
        if limit > 0 and len(rows) >= limit:
            break
        if (not SAFE_ID.fullmatch(video) and not video.startswith(("-", "_"))) or video in used \
                or not license_ok(row) or not language_ok(row, "en"):
            continue
        used.add(video)
        rows.append({"video_id": video,
                     "speaker_id": speaker_of(row),
                     "license": row["license"], "provenance_id": PROVENANCE_ID, "labeled": []})
    return rows

DEFAULT_POOL = Path("/Volumes/sddhub/agents/comilla-datasets/comilla-ssl-pool")
DEFAULT_USED_IDS = DEFAULT_POOL.parent / "english-used-ids.jsonl"
DEFAULT_TMP = Path("/Volumes/sddhub/agents/tmp")
FETCH_GLOBS = ("comilla-yt-*/**/fetch_report.jsonl", "vsr-prefilter/**/fetch_report.jsonl",
               "vsr-en*/**/fetch_report.jsonl")


def load_used(pool: Path, used_ids: Path, work_root: Path) -> set[str]:
    """Every video id a fetch run or miner has touched: completed or in-flight."""
    used = {r["video_id"] for r in jsonl(pool / REPORT) if r.get("video_id")}
    if used_ids.is_file():
        used |= {r["video_id"] for r in jsonl(used_ids) if r.get("video_id")}
    for pattern in FETCH_GLOBS:
        for report in sorted(work_root.glob(pattern)):
            used |= {r["video_id"] for r in jsonl(report) if r.get("video_id")}
    # Queued/running waves: their source files list ids that are in-flight even
    # though no report row exists yet.
    for sources in sorted(work_root.glob("vsr-en-ssl-*/sources*.jsonl")):
        used |= {r["video_id"] for r in jsonl(sources) if r.get("video_id")}
    return used


def plan(candidates: list[dict], used: set[str], seats: int, per_seat: int,
         prefer: frozenset[str]) -> list[list[dict]]:
    """Disjoint source shards; shard M gets rows M, M+seats, ... of the stream."""
    stream = new_source_rows(candidates, used, seats * per_seat, prefer)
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
        used = load_used(args.pool, args.used_ids, args.work_root)
        candidates = jsonl(args.candidates)
        prefer = frozenset(r["speaker_id"] for r in jsonl(args.pool / MANIFEST))
        shards = plan(candidates, used, args.seats, args.per_seat, prefer)
        for index, shard in enumerate(shards):
            seat = out_dir / f"sources-seat{index}.jsonl"
            rows = [{"video_id": r["video_id"], "speaker_id": r["speaker_id"],
                     "license": r["license"], "provenance_id": r["provenance_id"],
                     "labeled": r.get("labeled", [])} for r in shard]
            seat.write_text("".join(json.dumps(r) + "\n" for r in rows))
            print(f"seat {index}: {len(rows)} sources -> {seat}")
        print(f"excluded {len(used)} used/in-flight ids")
    return 0


def cmd_emit(args: argparse.Namespace) -> int:
    out_dir: Path = args.out_dir
    for seat in sorted(out_dir.glob("sources-seat*.jsonl")):
        with seat.open() as handle:
            n = sum(1 for _ in handle)
        name = f"{out_dir.name}-{seat.stem}"
        print(f"coordinate enqueue --slot yt-fetch --lane batch "
              f"--repo {name} --max-runtime {args.max_runtime} -- "
              f"uv run tools/vsr_data/ssl_pool.py mine {seat} {args.pool} "
              f"--work {out_dir}/downloads --max-videos 0 --max-minutes {args.max_minutes} "
              f"--min-free-gib 8")
        print(f"# {n} videos; verify the lane is idle before enqueueing")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("plan", help="write disjoint wave source shards")
    p.add_argument("candidates", type=Path, help="ranked YouTube-Commons JSONL")
    p.add_argument("out_dir", type=Path, help="wave dir; gets sources-seatM.jsonl")
    p.add_argument("--seats", type=int, default=2, help="yt-fetch seats to plan for")
    p.add_argument("--per-seat", type=int, default=500, help="sources per seat; 0 = all")
    p.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    p.add_argument("--used-ids", type=Path, default=DEFAULT_USED_IDS)
    p.add_argument("--work-root", type=Path, default=DEFAULT_TMP)
    p.set_defaults(run=cmd_plan)
    p = commands.add_parser("emit", help="print coordinate enqueue commands (never runs them)")
    p.add_argument("out_dir", type=Path)
    p.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    p.add_argument("--max-minutes", type=float, default=720.0)
    p.add_argument("--max-runtime", type=int, default=50400)
    p.set_defaults(run=cmd_emit)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
