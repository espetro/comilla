# /// script
# requires-python = "==3.12.*"
# dependencies = ["mediapipe==1.5.0", "numpy>=2,<3"]
# ///
"""Re-fetch same-stem FLAC for accepted clips whose section videos were deleted.

    uv run tools/vsr_data/refetch_audio.py BATCH_DIR [BATCH_DIR ...]
        --work-dir SCRATCH [--report REPORT.jsonl] [--model-cache DIR]
        [--min-free-gib 4.0] [--skip-jsonl REPORT.jsonl ...]

For every manifest row with a ``crop_path`` whose same-stem audio is missing,
the original section window is downloaded again with yt-dlp (the same
``--download-sections`` call ``youtube_fetch.py`` made), the first face frame is
located with the same landmarker, and the FLAC is written exactly like
``backfill_audio.py``. Section files are deleted after each clip, so SCRATCH
stays small. Rows whose ``trim`` block carries numeric ``head_s``/``tail_s``
(trim_overhang output) re-download the pre-trim window and offset the wav by
``head_s``, matching the backfill convention.

Clips listed with a terminal status in ``--skip-jsonl`` reports (e.g.
``no_face`` from backfill_audio.py, where the surviving section already proved
unusable) are skipped without a download. Safe to rerun: existing FLAC or legacy wav audio is kept.
The run pauses with exit 75 when SCRATCH's volume drops under --min-free-gib.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crop_video  # noqa: E402
import youtube_fetch as yf  # noqa: E402
from crop_video import Skip  # noqa: E402

FORMAT = "b[height<=480]/b"
FORMAT_FALLBACK = "b"
TERMINAL_SKIP = {"no_face", "no_audio", "gone", "lost", "missing_crop"}


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n")
            if line.strip()] if path.exists() else []


def free_gib(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / (1024 ** 3)


def download_window(row: dict) -> tuple[float, float, float]:
    """(section_start, section_end, wav offset inside the section) for one row."""
    section = [float(v) for v in row["section"]]
    trim = row.get("trim") or {}
    head, tail = trim.get("head_s"), trim.get("tail_s")
    if isinstance(head, (int, float)) and isinstance(tail, (int, float)):
        # trim_overhang rewrote section to the kept window; the fetched file was
        # the wider original, so rebuild it and keep the same head offset the
        # trimmed crop starts at.
        return section[0] - float(head), section[1] + float(tail), float(head)
    return section[0], section[1], 0.0


def recover_clip(row: dict, batch: Path, work: Path, landmarks, rng: random.Random,
                 sleep: tuple[float, float]) -> dict:
    clip_id = row["clip_id"]
    crop = batch / str(row["crop_path"])
    wav = crop_video.preferred_audio_path(crop)
    entry = {"clip_id": clip_id, "batch": str(batch)}
    if not crop.is_file():
        return {**entry, "status": "missing_crop"}
    if crop_video.existing_audio_path(crop) is not None:
        return {**entry, "status": "present", "wav": str(wav)}
    video_id = str(row.get("video_id", ""))
    if not video_id or not yf.SAFE_ID.fullmatch(video_id):
        return {**entry, "status": "bad_video_id"}
    start_s, end_s, offset = download_window(row)
    url = f"https://www.youtube.com/watch?v={video_id}"
    try:
        yf.sleep_between(rng, sleep)
        video = yf.download_section(url, work / "videos", start_s, end_s, FORMAT, clip_id)
        if video is None:
            yf.sleep_between(rng, sleep)
            video = yf.download_section(url, work / "videos", start_s, end_s,
                                        FORMAT_FALLBACK, clip_id)
    except subprocess.TimeoutExpired:
        video = None
    if video is None:
        return {**entry, "status": "fetch_failed",
                "section": [round(start_s, 2), round(end_s, 2)]}
    try:
        start = crop_video.first_face_time(video, landmarks) + offset
        frames = row.get("frames")
        seconds = frames / 25 if isinstance(frames, (int, float)) else None
        crop_video.write_audio(video, wav, start, seconds)
    except Skip as reason:
        return {**entry, "status": "no_face", "reason": str(reason)}
    except (subprocess.CalledProcessError, OSError) as reason:
        status = "no_audio" if isinstance(reason, crop_video.NoAudio) else "error"
        return {**entry, "status": status, "reason": str(reason)}
    finally:
        video.unlink(missing_ok=True)
    return {**entry, "status": "written", "wav": str(wav), "start": round(start, 3)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("batches", nargs="+", type=Path,
                        help="crop_video.py output dirs with manifest.jsonl")
    parser.add_argument("--work-dir", type=Path, required=True,
                        help="scratch dir for re-downloaded sections; files are deleted per clip")
    parser.add_argument("--report", type=Path, help="JSONL ledger of every clip seen")
    parser.add_argument("--skip-jsonl", type=Path, action="append", default=[],
                        help="report files whose terminal clip_ids are skipped (repeatable)")
    parser.add_argument("--model-cache", type=Path, default=Path.home() / ".cache" / "comilla")
    parser.add_argument("--min-free-gib", type=float, default=4.0,
                        help="pause with exit 75 when the work volume drops below this")
    parser.add_argument("--sleep", type=float, nargs=2, default=list(yf.DEFAULT_SLEEP),
                        metavar=("MIN", "MAX"), help="jittered sleep range between yt-dlp calls")
    args = parser.parse_args(argv)
    if args.sleep[0] < 4 or args.sleep[1] < args.sleep[0]:
        parser.error("keep YouTube pacing at --sleep >= 4 seconds, with MIN <= MAX")

    skip_ids = set()
    for report_path in args.skip_jsonl:
        for row in jsonl(report_path):
            if row.get("status") in TERMINAL_SKIP:
                skip_ids.add(str(row.get("clip_id")))

    landmarks = crop_video.Landmarks(crop_video.model_path(args.model_cache))
    rng = random.Random()
    report: list[dict] = []
    totals: dict[str, int] = {}
    for batch in args.batches:
        counts: dict[str, int] = {}
        for row in jsonl(batch / "manifest.jsonl"):
            if not row.get("crop_path"):
                continue
            if str(row.get("clip_id")) in skip_ids:
                counts["skipped_prior"] = counts.get("skipped_prior", 0) + 1
                continue
            if free_gib(args.work_dir) < args.min_free_gib:
                print(f"disk pause: under {args.min_free_gib} GiB free at {args.work_dir}",
                      file=sys.stderr)
                _finish(args, report, totals, counts)
                return 75
            result = recover_clip(row, batch, args.work_dir, landmarks, rng,
                                  tuple(args.sleep))
            counts[result["status"]] = counts.get(result["status"], 0) + 1
            report.append(result)
            if result["status"] == "written":
                print(f"wrote {result['wav']}", file=sys.stderr)
        for key, value in counts.items():
            totals[key] = totals.get(key, 0) + value
        print(f"{batch}: {counts}", file=sys.stderr)
    _finish(args, report, totals, {})
    return 0


def _finish(args: argparse.Namespace, report: list[dict], totals: dict,
            pending: dict) -> None:
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in report),
            encoding="utf-8")
    print(json.dumps({"totals": totals, "seen": len(report),
                      "in_flight": pending}))


if __name__ == "__main__":
    sys.exit(main())
