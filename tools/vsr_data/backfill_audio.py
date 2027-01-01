# /// script
# requires-python = "==3.12.*"
# dependencies = ["mediapipe==1.5.0", "numpy>=2,<3"]
# ///
"""Write same-stem 16 kHz FLAC for harvest crops whose section video survives.

    uv run tools/vsr_data/backfill_audio.py WORK_DIR=BATCH_DIR [WORK_DIR=BATCH_DIR ...]
        [--report REPORT.jsonl] [--model-cache DIR]

Each pair names a fetch work dir (section videos plus manifest.jsonl) and the
crop batch its clips land in. For every section file still on disk:

- clip already accepted: the FLAC goes beside its crop, trimmed to `frames`/25 s
  starting at the first face frame plus any recorded trim head offset.
- clip still pending: the FLAC goes where its crop will land, running from the
  first face frame to the end of the section. ssl_raven's loader truncates or
  pads audio to the video length, so longer audio is safe; crop_video.py
  rewrites it exactly if the section is cropped by an audio-aware build.

Sections with no face or no audio stream are marked in the report, never fatal.
Sources are read, never modified. Safe to rerun: existing FLAC or legacy wav audio is kept.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crop_video  # noqa: E402
from crop_video import Skip  # noqa: E402
from register import dataset_name  # noqa: E402


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n")
            if line.strip()] if path.exists() else []


def backfill_pair(work: Path, batch: Path, landmarks, report: list[dict]) -> dict:
    accepted = {row["clip_id"]: row for row in jsonl(batch / "manifest.jsonl")}
    counts = {"accepted": 0, "pending": 0, "present": 0, "gone": 0, "lost": 0,
              "no_face": 0, "no_audio": 0, "missing_crop": 0, "error": 0}
    for row in jsonl(work / "manifest.jsonl"):
        clip_id = row["clip_id"]
        source = work / row["video_path"]
        entry = {"clip_id": clip_id, "work": str(work), "batch": str(batch)}
        done = accepted.get(clip_id)
        if crop_video.section_span(row) is not None:
            # A whole recording: crop_video.py writes this audio from the span itself.
            counts["whole_source"] = counts.get("whole_source", 0) + 1
            continue
        if not source.is_file():
            # Accepted rows lost their section to the wave by design; only the
            # wav matters then. Pending sections deleted early are gone for good.
            if done is None:
                counts["gone"] += 1
            else:
                crop = batch / str(done.get("crop_path", ""))
                if crop_video.existing_audio_path(crop) is None:
                    counts["lost"] += 1
            continue
        if done is not None:
            crop = batch / str(done.get("crop_path", ""))
            if not crop.is_file():
                counts["missing_crop"] += 1
                report.append({**entry, "status": "missing_crop"})
                continue
            wav = crop_video.preferred_audio_path(crop)
            start_offset = float(done.get("trim", {}).get("head_s", 0.0))
            seconds = done.get("frames")
            seconds = seconds / 25 if isinstance(seconds, (int, float)) else None
            kind = "accepted"
        else:
            dataset = dataset_name(row["provenance_id"])
            wav = batch / dataset / f"{dataset}_video" / f"{clip_id}{crop_video.AUDIO_SUFFIX}"
            start_offset, seconds, kind = 0.0, None, "pending"
        entry["kind"] = kind
        if wav.is_file() or (wav.with_suffix(".wav")).is_file():
            counts["present"] += 1
            report.append({**entry, "status": "present", "wav": str(wav)})
            continue
        try:
            start = crop_video.first_face_time(source, landmarks) + start_offset
        except Skip as reason:
            counts["no_face"] += 1
            report.append({**entry, "status": "no_face", "reason": str(reason)})
            continue
        try:
            crop_video.write_audio(source, wav, start, seconds)
        except Exception as reason:  # ffmpeg failure or empty result: mark, do not crash
            status = "no_audio" if isinstance(reason, OSError) else "error"
            counts[status] += 1
            report.append({**entry, "status": status, "reason": str(reason)})
            continue
        counts[kind] += 1
        report.append({**entry, "status": "written", "wav": str(wav), "start": round(start, 3)})
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pairs", nargs="+", metavar="WORK_DIR=BATCH_DIR",
                        help="fetch work dir and the crop batch its clips land in")
    parser.add_argument("--report", type=Path, help="JSONL ledger of every section seen")
    parser.add_argument("--model-cache", type=Path, default=Path.home() / ".cache" / "comilla")
    args = parser.parse_args(argv)

    pairs = []
    for spec in args.pairs:
        work, sep, batch = spec.partition("=")
        if not sep or not work or not batch:
            parser.error(f"pair must be WORK_DIR=BATCH_DIR, got {spec!r}")
        pairs.append((Path(work), Path(batch)))

    landmarks = crop_video.Landmarks(crop_video.model_path(args.model_cache))
    report: list[dict] = []
    totals: dict[str, int] = {}
    for work, batch in pairs:
        counts = backfill_pair(work, batch, landmarks, report)
        for key, value in counts.items():
            totals[key] = totals.get(key, 0) + value
        print(f"{work} -> {batch}: {counts}", file=sys.stderr)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in report),
                               encoding="utf-8")
    print(json.dumps({"totals": totals, "sections": len(report)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
