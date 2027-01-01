# /// script
# requires-python = ">=3.11"
# ///
"""Refresh English hour totals, crop fingerprints, and used video ids.

    uv run tools/vsr_data/hours_en.py
    uv run tools/vsr_data/hours_en.py --root /Volumes/sddhub/agents/comilla-datasets
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

FPS = 25
HOLD_OUT = frozenset({"s1", "s2", "s4", "s29"})
MILESTONES = (50, 100, 200, 300, 400)
BULK = Path("/Volumes/sddhub/agents/tmp")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonl(path: Path):
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        if line.strip():
            yield json.loads(line)


def dump_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.replace(path)


def dump_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def merge_spans(spans: list[tuple[float, float]]) -> list[list[float]]:
    """Union of overlapping or touching spans."""
    merged: list[list[float]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def overlap_seconds(spans: list[tuple[float, float]], others: list[tuple[float, float]]) -> float:
    """Seconds of `spans` covered by the union of `others`."""
    merged = merge_spans(others)
    return sum(max(0.0, min(b, d) - max(a, c)) for a, b in spans for c, d in merged)


def fingerprint_pool(pool: Path) -> tuple[list[dict], float, set[str], dict[str, list[tuple[float, float]]]]:
    previous = {r.get("clip_id"): r for r in jsonl(pool / "fingerprint.jsonl") if r.get("clip_id")}
    rows = []
    videos: set[str] = set()
    sections: dict[str, list[tuple[float, float]]] = defaultdict(list)
    seen_hash: set[str] = set()
    unique_frames = 0
    for row in jsonl(pool / "pool_manifest.jsonl"):
        crop = pool / str(row.get("video_path") or "")
        wav = next((crop.with_suffix(suffix) for suffix in (".flac", ".wav")
                    if crop.with_suffix(suffix).is_file()), crop.with_suffix(".flac"))
        old = previous.get(row.get("clip_id"))
        reuse = old if old and old.get("sha256_crop") and crop.is_file() else None
        digest = reuse["sha256_crop"] if reuse else (sha256_file(crop) if crop.is_file() else "")
        # Audio encoding may migrate independently of the crop bytes, so do not
        # reuse an old wav digest for a FLAC sibling.
        wav_digest = sha256_file(wav) if wav.is_file() else ""
        rec = {
            "clip_id": row.get("clip_id"),
            "video_id": row.get("video_id"),
            "section": row.get("section"),
            "frames": row.get("frames") or 0,
            "sha256_crop": digest,
            "sha256_audio": wav_digest,
            "source_fingerprint": "unavailable",
            "audio": row.get("audio"),
            "provenance_id": row.get("provenance_id"),
        }
        rows.append(rec)
        n = int(rec["frames"] or 0)
        if row.get("video_id"):
            videos.add(str(row["video_id"]))
            section = row.get("section")
            if section and len(section) == 2:
                sections[str(row["video_id"])].append((float(section[0]), float(section[1])))
        if digest and digest not in seen_hash:
            seen_hash.add(digest)
            unique_frames += n
        elif not digest:
            unique_frames += n
    hours = unique_frames / FPS / 3600
    dump_jsonl(pool / "fingerprint.jsonl", rows)
    return rows, hours, videos, sections


def crop_batch_hours(manifest: Path) -> tuple[float, int, set[str]]:
    """Accepted crop_video.py rows: unique by clip_id, hours from frames."""
    frames = 0
    clips = 0
    speakers: set[str] = set()
    seen: set[str] = set()
    for row in jsonl(manifest):
        cid = str(row.get("clip_id") or "")
        if not cid or cid in seen:
            continue
        seen.add(cid)
        clips += 1
        frames += int(row.get("frames") or 0)
        if row.get("speaker_id"):
            speakers.add(str(row["speaker_id"]))
    return frames / FPS / 3600, clips, speakers


def labeled_sections(bulk: Path) -> dict[str, list[tuple[float, float]]]:
    """Labeled clip spans per video, from the bulk manifests that fed v4."""
    sections: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for manifest in sorted(bulk.glob("comilla-yt-data/bulk-*/manifest.jsonl")):
        for row in jsonl(manifest):
            video = row.get("video_id")
            section = row.get("section")
            if video and section and len(section) == 2:
                sections[str(video)].append((float(section[0]), float(section[1])))
    return sections


def labeled_hours(manifest: Path) -> tuple[float, set[str], int]:
    data = json.loads(manifest.read_text())
    tot = data.get("totals") or {}
    hours = float(tot.get("hours") or 0)
    videos: set[str] = set()
    clips = 0
    for clip in data.get("clips") or []:
        clips += 1
        if clip.get("video_id"):
            videos.add(str(clip["video_id"]))
    return hours, videos, clips


def fingerprint_labeled(root: Path, manifest: Path, labeled_root: Path) -> tuple[list[dict], int]:
    """Crop and audio sha256 sidecar for the labeled v4 tree."""
    data = json.loads(manifest.read_text())
    sidecar = root / "comilla-vsr-autoavsr-v4" / "fingerprint.jsonl"
    previous = {r.get("clip_id"): r for r in jsonl(sidecar) if r.get("clip_id")}
    rows: list[dict] = []
    missing = 0
    for clip in data.get("clips") or []:
        clip_id = str(clip.get("id") or "")
        rel = str(clip.get("path") or "")
        crop = labeled_root / rel
        old = previous.get(clip_id)
        digest = ""
        if old and old.get("sha256_crop") and crop.is_file():
            digest = old["sha256_crop"]
        elif crop.is_file():
            digest = sha256_file(crop)
        elif clip.get("sha256"):
            digest = str(clip["sha256"])
        else:
            missing += 1
        audio_digest = ""
        for suffix in (".flac", ".wav"):
            sibling = crop.with_suffix(suffix)
            if sibling.is_file():
                audio_digest = sha256_file(sibling)
                break
        rows.append({
            "clip_id": clip_id,
            "video_id": clip.get("video_id"),
            "frames": clip.get("frames") or 0,
            "sha256_crop": digest,
            "sha256_audio": audio_digest,
            "source_fingerprint": "unavailable",
            "audio": "flac" if crop.with_suffix(".flac").is_file() else (
                "wav" if crop.with_suffix(".wav").is_file() else None),
            "provenance_id": clip.get("source"),
        })
    dump_jsonl(sidecar, rows)
    return rows, missing


def collect_used_ids(root: Path, extra_videos: set[str]) -> list[dict]:
    used: dict[str, dict] = {}
    for vid in extra_videos:
        used[vid] = {"video_id": vid, "status": "in-pool"}
    bulk = BULK
    for report in sorted(bulk.glob("comilla-yt-*/**/fetch_report.jsonl")):
        for row in jsonl(report):
            vid = str(row.get("video_id") or "")
            if not vid:
                continue
            rec = used.setdefault(vid, {"video_id": vid, "status": row.get("status")})
            rec.setdefault("reports", []).append(str(report))
            if row.get("status"):
                rec["status"] = row["status"]
    for report in sorted(bulk.glob("vsr-prefilter/**/fetch_report.jsonl")):
        for row in jsonl(report):
            vid = str(row.get("video_id") or "")
            if vid:
                used.setdefault(vid, {"video_id": vid, "status": row.get("status")})
    for report in sorted(bulk.glob("vsr-en*/**/fetch_report.jsonl")):
        for row in jsonl(report):
            vid = str(row.get("video_id") or "")
            if vid:
                used.setdefault(vid, {"video_id": vid, "status": row.get("status")})
    for report in sorted(bulk.glob("comilla-yt-bulk/**/fetch_report.jsonl")):
        for row in jsonl(report):
            vid = str(row.get("video_id") or "")
            if vid:
                used.setdefault(vid, {"video_id": vid, "status": row.get("status")})
    return sorted(used.values(), key=lambda r: r["video_id"])


def merge_drop_ledger(root: Path, bulk: Path = BULK) -> int:
    """Fold every wave's skipped.jsonl into the append-only drop ledger."""
    ledger = root / "english-drop-ledger.jsonl"
    known: set[tuple[str, str]] = set()
    for row in jsonl(ledger):
        known.add((str(row.get("video_id") or ""), str(row.get("reason") or "")))
    added = 0
    rows: list[dict] = []
    for skipped in sorted(bulk.glob("vsr-en-*/**/skipped.jsonl")):
        wave = skipped.parts[-3] if len(skipped.parts) >= 3 else skipped.parent.name
        for row in jsonl(skipped):
            video = str(row.get("video_id") or "")
            reason = str(row.get("reason") or "")
            if not video or not reason:
                continue
            if (video, reason) in known:
                continue
            known.add((video, reason))
            rows.append({
                "video_id": video,
                "reason": reason,
                "source_wave": wave,
                "source_file": str(skipped),
                "status": row.get("status"),
                "rejected": row.get("rejected") or {},
                "segments": row.get("segments"),
            })
            added += 1
    if rows:
        ledger.parent.mkdir(parents=True, exist_ok=True)
        with ledger.open("a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return added


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path,
                   default=Path("/Volumes/sddhub/agents/comilla-datasets"))
    p.add_argument("--labeled-root", type=Path,
                   default=BULK / "comilla-yt-data",
                   help="tree that holds the v4 labeled crops (bulk-s0/...)")
    p.add_argument("--bulk-root", type=Path, default=BULK,
                   help="root holding the harvest wave directories")
    args = p.parse_args()
    root: Path = args.root
    pool = root / "comilla-ssl-pool"
    v4 = root / "comilla-vsr-autoavsr-v4" / "dataset-manifest.json"

    _, ssl_hours, ssl_videos, ssl_sections = fingerprint_pool(pool)
    lab_hours, lab_videos, lab_clips = labeled_hours(v4) if v4.is_file() else (0.0, set(), 0)
    _, labeled_missing = fingerprint_labeled(root, v4, args.labeled_root) if v4.is_file() else ([], 0)
    grid_manifest = root / "comilla-vsr-grid" / "manifest.jsonl"
    ami_manifest = root / "comilla-vsr-ami" / "manifest.jsonl"
    grid_hours, grid_clips, grid_speakers = crop_batch_hours(grid_manifest)
    ami_hours, ami_clips, ami_speakers = crop_batch_hours(ami_manifest)
    if grid_speakers & HOLD_OUT:
        raise SystemExit(f"GRID hold-out speakers leaked into training crops: {sorted(grid_speakers & HOLD_OUT)}")
    overlap = ssl_videos & lab_videos
    bootstrap = grid_hours + ami_hours
    # Section-level merge: a labeled span that the SSL pool also covers is one
    # hour of audio, not two. Subtract only the shared seconds.
    lab_sections = labeled_sections(BULK)
    shared_seconds = 0.0
    for video in overlap:
        shared_seconds += overlap_seconds(ssl_sections.get(video, []), lab_sections.get(video, []))
    shared_hours = shared_seconds / 3600
    ssl_only = max(0.0, ssl_hours - shared_hours)
    pool_hours = round(ssl_only + lab_hours + bootstrap, 4)
    used = collect_used_ids(root, ssl_videos | lab_videos)
    dump_jsonl(root / "english-used-ids.jsonl", used)
    ledger_added = merge_drop_ledger(root, args.bulk_root)

    milestones = {str(n): pool_hours >= n for n in MILESTONES}
    summary = {
        "as_of": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pool_hours": pool_hours,
        "unlabeled_hours": round(ssl_hours, 4),
        "unlabeled_hours_unique": round(ssl_only, 4),
        "openvocab_labeled_hours": round(lab_hours, 4),
        "bootstrap_labeled_hours": round(bootstrap, 4),
        "synth_hours": 0.0,
        "videos_ssl": len(ssl_videos),
        "videos_labeled": len(lab_videos),
        "videos_overlap": len(overlap),
        "overlap_hours_shared": round(shared_hours, 4),
        "used_video_ids": len(used),
        "labeled_clips": lab_clips,
        "labeled_fingerprint_missing": labeled_missing,
        "grid_clips": grid_clips,
        "ami_clips": ami_clips,
        "eval_holdout_speakers": sorted(HOLD_OUT),
        "milestones": milestones,
        "by_source": {
            "youtube-commons-ssl": round(ssl_only, 4),
            "autoavsr-v4": round(lab_hours, 4),
            "grid": round(grid_hours, 4),
            "ami": round(ami_hours, 4),
            "archive-gov": 0.0,
            "peertube": 0.0,
            "synth": 0.0,
        },
        "drop_ledger_rows_added": ledger_added,
        "note": "pool_hours is ssl(unique, shared labeled spans removed)+v4+GRID+AMI",
    }
    dump_json(root / "hours-en.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
