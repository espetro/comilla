# /// script
# requires-python = ">=3.11"
# ///
"""Per wave quality report: how many clips each stage kept, and why the rest were dropped.

    uv run tools/vsr_data/wave_report.py --wave /Volumes/sddhub/agents/tmp/vsr-en-ssl-w8

The English hours plan asks for a `quality-report.json` next to every wave
directory, with counts per stage and per reason. The wave directory holds the
seat source lists and the per seat `skipped.jsonl`; the clips themselves land
in the shared pool, so the report joins the two on `video_id`.

The report is regenerated from what is on disk. It never deletes or edits a
pool row or a ledger row.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

FPS = 25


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


def wave_sources(wave: Path) -> tuple[dict[str, str], list[str]]:
    """Video ids the wave claimed, and the seat names it ran."""
    owner: dict[str, str] = {}
    seats: list[str] = []
    for sources in sorted(wave.glob("sources*.jsonl")):
        seat = sources.stem.replace("sources-", "")
        seats.append(seat)
        for row in jsonl(sources):
            video = str(row.get("video_id") or "")
            if video:
                owner.setdefault(video, seat)
    return owner, seats


def wave_media(wave: Path) -> set[str]:
    """Ids of the media still on disk in the wave's download directories.

    The miner deletes a section once it is cropped, so this counts what is left,
    not what was fetched. It is a liveness check for the wave, not a fetch count.
    """
    found: set[str] = set()
    for directory in sorted(wave.glob("downloads*")):
        if not directory.is_dir():
            continue
        for media in directory.glob("*.mp4"):
            found.add(media.stem)
    return found


def stage_counts(wave: Path, pool: Path, owner: dict[str, str]) -> dict:
    """Counts per stage for the videos this wave claimed."""
    downloaded = wave_media(wave) & set(owner)
    clips = 0
    frames = 0
    captioned = 0
    caption_frames = 0
    videos: set[str] = set()
    for row in jsonl(pool / "pool_manifest.jsonl"):
        video = str(row.get("video_id") or "")
        if video not in owner:
            continue
        clips += 1
        n = int(row.get("frames") or 0)
        frames += n
        videos.add(video)
        if row.get("caption_kind"):
            captioned += 1
            caption_frames += n
    return {
        "queued_videos": len(owner),
        "media_on_disk": len(downloaded),
        "pooled_videos": len(videos),
        "pooled_clips": clips,
        "pooled_hours": round(frames / FPS / 3600, 4),
        "captioned_clips": captioned,
        "captioned_hours": round(caption_frames / FPS / 3600, 4),
    }


def drop_counts(wave: Path) -> tuple[dict, Counter]:
    """Rows the wave dropped, by reason, plus the rejected segment reasons."""
    reasons: Counter = Counter()
    rejected: Counter = Counter()
    dropped = 0
    for skipped in sorted(wave.glob("downloads*/skipped.jsonl")):
        for row in jsonl(skipped):
            dropped += 1
            reasons[str(row.get("reason") or "unknown")] += 1
            for name, count in (row.get("rejected") or {}).items():
                rejected[str(name)] += int(count)
    return {
        "dropped_rows": dropped,
        "by_reason": dict(reasons.most_common()),
        "rejected_segments": dict(rejected.most_common()),
    }, reasons


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wave", type=Path, required=True,
                   help="wave directory, for example /Volumes/sddhub/agents/tmp/vsr-en-ssl-w8")
    p.add_argument("--pool", type=Path,
                   default=Path("/Volumes/sddhub/agents/comilla-datasets/comilla-ssl-pool"))
    p.add_argument("--out", type=Path, default=None,
                   help="output path (default: <wave>/quality-report.json)")
    args = p.parse_args()
    wave = args.wave
    out = args.out or (wave / "quality-report.json")
    owner, seats = wave_sources(wave)
    stages = stage_counts(wave, args.pool, owner)
    drops, _ = drop_counts(wave)
    report = {
        "as_of": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wave": wave.name,
        "seats": seats,
        "stages": stages,
        "drops": drops,
        "note": "pooled rows are the clips of this wave's videos that reached the shared pool",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(out)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
