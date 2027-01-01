# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Merge one remote SSL pool batch into the canonical pool, with media.

    uv run tools/vsr_data/pool_merge.py REMOTE_POOL POOL [--dry-run]
    uv run tools/vsr_data/pool_merge.py REMOTE_POOL batch.tar.gz --pack

REMOTE_POOL is a pool-shaped directory pulled back from another machine. Rows are
imported only when their clip media and same-stem audio exist. A video already present in
the target pool is not imported again; individual clip-id collisions are skipped. Reports
are appended after the imported rows so later miners treat the video as mined.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crop_video as cv  # noqa: E402
import ssl_pool  # noqa: E402
from bulk_wave import jsonl  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_relative(text: str) -> Path:
    """Pool-relative POSIX media path, rejecting traversal and host-specific paths."""
    if not text or "\\" in text:
        raise ValueError("unsafe media path")
    path = PurePosixPath(text)
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        raise ValueError("unsafe media path")
    if path.suffix != ".mp4":
        raise ValueError("pool video_path must be an mp4")
    return Path(*path.parts)


def copy_atomic(source: Path, dest: Path) -> str:
    """Copy unless an identical file is already there. Returns copied, present or conflict."""
    if dest.exists():
        if sha256(dest) == sha256(source):
            return "present"
        return "conflict"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    try:
        shutil.copy2(source, tmp)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return "copied"


def media_pair(row: dict) -> tuple[Path, str]:
    try:
        relative = safe_relative(str(row.get("video_path") or ""))
    except ValueError as exc:
        raise ValueError(f"{row.get('clip_id')}: {exc}") from exc
    suffix = ".wav" if row.get("audio") == "wav" else ".flac"
    return relative, suffix


def import_rows(rows: list[dict], source: Path, target: Path, *, dry_run: bool) -> tuple[list[dict], list[dict]]:
    """Copy media for rows and return (imported, skipped)."""
    imported, skipped = [], []
    for row in rows:
        clip_id = str(row.get("clip_id") or "")
        try:
            relative, audio_suffix = media_pair(row)
            video_src = source / relative
            audio_src = video_src.with_suffix(audio_suffix)
            if audio_suffix == ".flac" and not audio_src.is_file() and video_src.with_suffix(".wav").is_file():
                audio_suffix = ".wav"
                audio_src = video_src.with_suffix(".wav")
            if not video_src.is_file():
                raise ValueError("missing video media")
            if not audio_src.is_file():
                raise ValueError("missing audio media")
            if dry_run:
                states = ["dry"]
            else:
                states = [copy_atomic(video_src, target / relative),
                          copy_atomic(audio_src, target / relative.with_suffix(audio_suffix))]
            if "conflict" in states:
                raise ValueError("conflicting media already in target")
            imported.append(row)
        except (OSError, ValueError) as exc:
            skipped.append({"clip_id": clip_id, "video_id": row.get("video_id"),
                            "reason": str(exc)[:200]})
    return imported, skipped


def pack_pool(source: Path, tar_path: Path) -> dict:
    """Seal a pool-shaped remote batch for pull-back, without locks or temp files."""
    source = source.resolve()
    if not (source / ssl_pool.MANIFEST).is_file():
        raise SystemExit(f"{source} has no {ssl_pool.MANIFEST}")
    rows = jsonl(source / ssl_pool.MANIFEST)
    reports = jsonl(source / ssl_pool.REPORT)
    members = [ssl_pool.MANIFEST, ssl_pool.REPORT]
    media = []
    for row in rows:
        try:
            relative, audio_suffix = media_pair(row)
        except ValueError:
            continue
        for path in (relative, relative.with_suffix(audio_suffix)):
            if (source / path).is_file():
                media.append(path.as_posix())
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tar_path.with_name(f".{tar_path.name}.{os.getpid()}.tmp")
    try:
        with tarfile.open(tmp, "w:gz") as tar:
            for name in sorted(set(members + media)):
                tar.add(source / name, arcname=f"pool/{name}", recursive=False)
            meta = json.dumps({
                "kind": "ssl-pool-transfer-v1", "rows": len(rows), "reports": len(reports),
                "media_files": len(set(media)), "created_unix": int(time.time()),
                "source": str(source),
            }, sort_keys=True).encode()
            info = tarfile.TarInfo("pool/transfer.json")
            info.size = len(meta)
            import io
            tar.addfile(info, io.BytesIO(meta))
        tmp.replace(tar_path)
    finally:
        tmp.unlink(missing_ok=True)
    return {"tar": str(tar_path), "bytes": tar_path.stat().st_size,
            "rows": len(rows), "media_files": len(set(media))}


def merge_pool(source: Path, target: Path, *, dry_run: bool = False) -> dict:
    source, target = source.resolve(), target.resolve()
    source_rows = jsonl(source / ssl_pool.MANIFEST)
    source_reports = jsonl(source / ssl_pool.REPORT)
    by_video: dict[str, list[dict]] = {}
    for row in source_rows:
        if row.get("unlabeled") and row.get("video_id") and row.get("clip_id"):
            by_video.setdefault(str(row["video_id"]), []).append(row)
    latest_report = {}
    for report in source_reports:
        if report.get("video_id"):
            latest_report[str(report["video_id"])] = report

    with ssl_pool.locked(target):
        target_rows = jsonl(target / ssl_pool.MANIFEST)
        target_reports = jsonl(target / ssl_pool.REPORT)
        target_videos = {str(r.get("video_id")) for r in target_rows}
        target_clips = {str(r.get("clip_id")) for r in target_rows}
        add_rows, add_reports, skipped = [], [], []
        videos_seen = 0
        for video_id, rows in by_video.items():
            videos_seen += 1
            if video_id in target_videos:
                skipped.extend({"clip_id": r.get("clip_id"), "video_id": video_id,
                                "reason": "video already in target"}
                               for r in rows)
                continue
            candidates = [r for r in rows if str(r.get("clip_id")) not in target_clips]
            skipped.extend({"clip_id": r.get("clip_id"), "video_id": video_id,
                            "reason": "clip already in target"}
                           for r in rows if str(r.get("clip_id")) in target_clips)
            imported, bad = import_rows(candidates, source, target, dry_run=dry_run)
            skipped.extend(bad)
            if not imported:
                continue
            add_rows.extend(imported)
            target_clips.update(str(r["clip_id"]) for r in imported)
            report = dict(latest_report.get(video_id) or {"video_id": video_id, "status": "done"})
            report.update({
                "status": "done",
                "pool_s": round(sum(int(r.get("frames") or 0) for r in imported) / 25, 2),
                "segments": len(imported),
                "merged": True,
                "merge_source": str(source),
            })
            add_reports.append(report)
        result: dict[str, object] = {
            "source": str(source),
            "target": str(target),
            "videos_seen": videos_seen,
            "videos_imported": len(add_reports),
            "rows_imported": len(add_rows),
            "rows_skipped": len(skipped),
            "seconds_imported": round(sum(int(r.get("frames") or 0) for r in add_rows) / 25, 2),
            "dry_run": dry_run,
            "time_unix": int(time.time()),
        }
        if not dry_run and (add_rows or add_reports):
            cv.atomic_jsonl(target / ssl_pool.MANIFEST, target_rows + add_rows)
            cv.atomic_jsonl(target / ssl_pool.REPORT, target_reports + add_reports)
        if not dry_run:
            cv.append_jsonl(target / "merge_report.jsonl", {**result, "skipped": skipped[:100]})
    result["skipped"] = skipped
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="remote pool-shaped batch")
    parser.add_argument("target", type=Path, help="canonical pool, or tar path with pack")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--pack", action="store_true",
                        help="seal source into target tar.gz instead of merging it")
    args = parser.parse_args(argv)
    if not (args.source / ssl_pool.MANIFEST).is_file():
        raise SystemExit(f"{args.source} has no {ssl_pool.MANIFEST}")
    if args.pack:
        print(json.dumps(pack_pool(args.source, args.target), sort_keys=True))
        return 0
    args.target.mkdir(parents=True, exist_ok=True)
    result = merge_pool(args.source.resolve(), args.target.resolve(), dry_run=args.dry_run)
    print(json.dumps({k: v for k, v in result.items() if k != "skipped"}, sort_keys=True))
    for row in result["skipped"][:20]:
        print(f"skip {row['clip_id']}: {row['reason']}", file=sys.stderr)
    return 0 if result["rows_imported"] or result["videos_seen"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
