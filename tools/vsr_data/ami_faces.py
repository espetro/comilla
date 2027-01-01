# /// script
# requires-python = "==3.12.*"
# dependencies = ["mediapipe==1.5.0", "numpy>=2,<3"]
# ///
"""AMI face traces and face-informed resegmentation.

    uv run tools/vsr_data/ami_faces.py scan DST --shard I/N
    uv run tools/vsr_data/ami_faces.py resegment DST DST/resegmented-manifest.jsonl

The scan pass reads each speaker's correct closeup once and caches per-frame target-face
measurements in face-traces/. The resegment pass combines those traces with AMI word and
movement annotations; it never uses the face count alone as a speaker-identity signal.
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
import sys
import time as time_clock
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crop_video as cv  # noqa: E402
import ingest_ami as ia  # noqa: E402

TRACE_VERSION = 2
HARD_EXCLUDE = {"off_camera", "move", "stand_whiteboard", "stand_screen"}
NOTE_MAX_YAW = 25.0
NOTE_MAX_PITCH = 20.0
DEFAULT_MAX_YAW = 40.0
DEFAULT_MAX_PITCH = 35.0
DEFAULT_MIN_EYE_PX = 12.0
DEFAULT_MIN_CLIP_S = 1.0
DEFAULT_MIN_CROP_INSIDE = 0.98
DEFAULT_MIN_MOUTH_OPEN_P90 = 0.02
MAX_HOLE_S = 0.28  # below crop_video's 0.32 s hard resampling gap


def trace_dir(dst: Path) -> Path:
    return dst / "face-traces"


def trace_paths(dst: Path, meeting: str, letter: str) -> tuple[Path, Path]:
    base = trace_dir(dst) / f"{meeting}_{letter}"
    return base.with_suffix(".npz"), base.with_suffix(".json")


def scan_units(dst: Path, meetings: list[str]) -> list[dict]:
    annot = dst / "annotations" / "manual"
    camera_maps = ia.parse_camera_map(annot / "corpusResources" / "meetings.xml")
    units = []
    for meeting in meetings:
        camera_map = camera_maps.get(meeting)
        if camera_map is None:
            raise SystemExit(f"{meeting}: no speaker-camera mapping in meetings.xml")
        for letter in "ABCD":
            camera = camera_map.get(letter)
            if camera is None:
                continue
            video = dst / "video" / meeting / f"{meeting}.Closeup{camera}.avi"
            units.append({"meeting": meeting, "speaker": letter, "camera": camera, "video": video})
    return units


def shard_units(units: list[dict], shard: tuple[int, int]) -> list[dict]:
    """Round-robin speaker shards; hashing correlated AMI ids clusters whole meetings."""
    index, count = shard
    return units[index::count]


def scan_unit(unit: dict, dst: Path, landmarks: cv.Landmarks, *, force: bool = False) -> dict:
    """Scan one correct closeup once and atomically cache target-face measurements."""
    meeting, letter = unit["meeting"], unit["speaker"]
    video = Path(unit["video"])
    trace_path, meta_path = trace_paths(dst, meeting, letter)
    if trace_path.is_file() and meta_path.is_file() and not force:
        try:
            with np.load(trace_path) as existing:
                version = int(existing.get("format_version", np.array([0]))[0])
        except Exception:
            version = 0
        if version == TRACE_VERSION:
            return {"unit": f"{meeting}_{letter}", "status": "cached", "trace": str(trace_path)}
    if not video.is_file():
        return {"unit": f"{meeting}_{letter}", "status": "missing-video", "video": str(video)}

    import cv2

    selector = cv.TargetSelector()
    times: list[float] = []
    face_counts: list[int] = []
    valid: list[bool] = []
    anchors: list[np.ndarray] = []
    yaw: list[float] = []
    pitch: list[float] = []
    roll: list[float] = []
    eye_distance: list[float] = []
    mouth_open: list[float] = []
    size: list[float] = []
    center_x: list[float] = []
    center_y: list[float] = []
    started = time_clock.time()
    for seconds, bgr in cv.frames(video):
        found = cv.detect_measurements(landmarks, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        target = selector.select(found, seconds)
        times.append(float(seconds))
        face_counts.append(len(found))
        valid.append(target is not None and target.valid)
        if target is not None and target.anchors is not None:
            anchors.append(target.anchors.astype(np.float32))
        else:
            anchors.append(np.full((3, 2), np.nan, dtype=np.float32))
        yaw.append(float(target.yaw) if target is not None and target.yaw is not None else np.nan)
        pitch.append(float(target.pitch) if target is not None and target.pitch is not None else np.nan)
        roll.append(float(target.roll) if target is not None and target.roll is not None else np.nan)
        eye_distance.append(float(target.eye_distance) if target is not None else np.nan)
        mouth_open.append(float(target.mouth_open) if target is not None and target.mouth_open is not None else np.nan)
        size.append(float(target.size) if target is not None else np.nan)
        center_x.append(float(target.center[0]) if target is not None else np.nan)
        center_y.append(float(target.center[1]) if target is not None else np.nan)

    if not times:
        return {"unit": f"{meeting}_{letter}", "status": "unreadable", "video": str(video)}
    trace_dir(dst).mkdir(parents=True, exist_ok=True)
    tmp = trace_path.with_name(f".{trace_path.stem}.{os.getpid()}.tmp.npz")
    try:
        with tmp.open("wb") as handle:
            np.savez_compressed(
                handle,
                format_version=np.array([TRACE_VERSION], dtype=np.int32),
                time=np.asarray(times, dtype=np.float32),
                face_count=np.asarray(face_counts, dtype=np.uint8),
                target_valid=np.asarray(valid, dtype=bool),
                anchors=np.stack(anchors).astype(np.float32),
                yaw=np.asarray(yaw, dtype=np.float32),
                pitch=np.asarray(pitch, dtype=np.float32),
                roll=np.asarray(roll, dtype=np.float32),
                eye_distance=np.asarray(eye_distance, dtype=np.float32),
                mouth_open=np.asarray(mouth_open, dtype=np.float32),
                target_size=np.asarray(size, dtype=np.float32),
                center_x=np.asarray(center_x, dtype=np.float32),
                center_y=np.asarray(center_y, dtype=np.float32),
            )
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(trace_path)
    finally:
        tmp.unlink(missing_ok=True)
    meta = {
        "format_version": TRACE_VERSION,
        "meeting": meeting,
        "speaker": letter,
        "camera": unit["camera"],
        "video": str(video.resolve()),
        "frames": len(times),
        "duration": round(times[-1] - times[0], 3),
        "target_valid_fraction": round(sum(valid) / len(valid), 4),
        "target_switches": selector.switches,
        "seconds": round(time_clock.time() - started, 2),
    }
    meta_tmp = meta_path.with_name(f".{meta_path.stem}.{os.getpid()}.tmp.json")
    try:
        meta_tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        meta_tmp.replace(meta_path)
    finally:
        meta_tmp.unlink(missing_ok=True)
    return {"unit": f"{meeting}_{letter}", "status": "scanned", **meta}


def load_trace(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        trace = {name: data[name] for name in data.files}
    version = int(trace.get("format_version", np.array([0]))[0])
    if version != TRACE_VERSION:
        raise SystemExit(f"{path}: trace format {version}, expected {TRACE_VERSION}; rescan")
    return trace


def movement_types(spans: list[dict]) -> tuple[list[float], list[str]]:
    return [float(row["start"]) for row in spans], [str(row["type"]) for row in spans]


def movement_at(spans: list[dict], starts: list[float], types: list[str], seconds: float) -> str | None:
    if not spans:
        return None
    index = bisect.bisect_right(starts, seconds) - 1
    if index < 0:
        return None
    row = spans[index]
    return types[index] if float(row["start"]) <= seconds < float(row["end"]) else None


def pose_gate(trace: dict[str, np.ndarray], movements: list[dict], *,
              max_yaw: float, max_pitch: float, min_eye_px: float,
              min_crop_inside: float = 0.0, frame_size: tuple[int, int] | None = None,
              notes_max_yaw: float = NOTE_MAX_YAW,
              notes_max_pitch: float = NOTE_MAX_PITCH) -> np.ndarray:
    """Per-frame target-face validity after pose, size and movement priors."""
    times = trace["time"]
    yaw = trace["yaw"].astype(float)
    pitch = trace["pitch"].astype(float)
    eye = trace["eye_distance"].astype(float)
    valid = (trace["target_valid"].astype(bool) & np.isfinite(yaw) & np.isfinite(pitch) &
             np.isfinite(eye) & (eye >= min_eye_px) &
             (np.abs(yaw) <= max_yaw) & (np.abs(pitch) <= max_pitch)).copy()
    if min_crop_inside > 0 and frame_size is not None and "anchors" in trace:
        inside = cv.crop_inside_fractions(frame_size, trace["anchors"].astype(float))
        valid &= inside >= min_crop_inside
    starts, types = movement_types(movements)
    for index, seconds in enumerate(times):
        kind = movement_at(movements, starts, types, float(seconds))
        if kind in HARD_EXCLUDE:
            valid[index] = False
        elif kind == "take_notes":
            valid[index] &= bool(abs(yaw[index]) <= notes_max_yaw and abs(pitch[index]) <= notes_max_pitch)
    return valid


def close_holes(times: np.ndarray, valid: np.ndarray, max_hole: float = MAX_HOLE_S) -> np.ndarray:
    """Bridge short detector dropouts that crop_video can resample across."""
    out = valid.astype(bool).copy()
    index, count = 0, len(out)
    while index < count:
        if out[index]:
            index += 1
            continue
        end = index
        while end < count and not out[end]:
            end += 1
        if index > 0 and end < count and float(times[end] - times[index - 1]) < max_hole:
            out[index:end] = True
        index = end
    return out


def valid_runs(times: np.ndarray, valid: np.ndarray, start: float, end: float) -> list[tuple[float, float]]:
    """Contiguous valid intervals clipped to one utterance span."""
    inside = valid & (times >= start) & (times <= end)
    runs: list[tuple[float, float]] = []
    index, count = 0, len(times)
    step = float(np.median(np.diff(times))) if len(times) > 1 else cv.STEP
    while index < count:
        if not inside[index]:
            index += 1
            continue
        stop = index
        while stop < count and inside[stop]:
            stop += 1
        runs.append((float(times[index]), float(times[stop - 1] + step)))
        index = stop
    return runs


def finite_values(trace: dict[str, np.ndarray], name: str, start: float, end: float) -> list[float]:
    times = trace["time"]
    values = trace[name].astype(float)
    picked = values[(times >= start) & (times <= end) & np.isfinite(values)]
    return [float(v) for v in picked]


def pose_summary(trace: dict[str, np.ndarray], start: float, end: float) -> dict:
    yaw = finite_values(trace, "yaw", start, end)
    pitch = finite_values(trace, "pitch", start, end)
    eye = finite_values(trace, "eye_distance", start, end)
    mouth = finite_values(trace, "mouth_open", start, end) if "mouth_open" in trace else []
    return {
        "trace_yaw_median": cv.rounded(cv.median(yaw)),
        "trace_yaw_p90_abs": cv.rounded(cv.percentile([abs(v) for v in yaw], 0.9)),
        "trace_pitch_median": cv.rounded(cv.median(pitch)),
        "trace_eye_distance_median": cv.rounded(cv.median(eye)),
        "trace_mouth_open_p90": cv.rounded(cv.percentile(mouth, 0.9), 4),
    }


def resegment_speaker(dst: Path, meeting: str, letter: str, video: Path, *,
                      max_yaw: float, max_pitch: float, min_eye_px: float,
                      min_crop_inside: float, min_mouth_open_p90: float,
                      min_clip_s: float) -> tuple[list[dict], dict]:
    annot = dst / "annotations" / "manual"
    words_dir = ia.find_words_dir(annot)
    segs_dir = ia.find_segments_dir(annot)
    if words_dir is None or segs_dir is None:
        raise SystemExit(f"missing words/ or segments/ under {annot}")
    trace_path, _ = trace_paths(dst, meeting, letter)
    stats = {"unit": f"{meeting}_{letter}", "input_spans": 0, "input_seconds": 0.0,
             "output_rows": 0, "output_seconds": 0.0, "missing_trace": 0,
             "mouth_low_rows": 0, "mouth_low_seconds": 0.0}
    if not trace_path.is_file():
        stats["missing_trace"] = 1
        return [], stats
    words_path = words_dir / f"{meeting}.{letter}.words.xml"
    segments_path = segs_dir / f"{meeting}.{letter}.segments.xml"
    if not words_path.is_file() or not segments_path.is_file():
        return [], stats
    words = ia.parse_words(words_path)
    spans = ia.parse_segments(segments_path)
    movements = ia.parse_movements(annot / "movement" / f"{meeting}.{letter}.movement.xml")
    trace = load_trace(trace_path)
    probed = cv.probe_video(video)
    frame_size = (probed[0], probed[1]) if probed is not None else None
    valid = close_holes(trace["time"], pose_gate(
        trace, movements, max_yaw=max_yaw, max_pitch=max_pitch, min_eye_px=min_eye_px,
        min_crop_inside=min_crop_inside, frame_size=frame_size))
    speaker = f"{meeting}_{letter}"
    rows: list[dict] = []
    for utterance_index, (segment_start, segment_end) in enumerate(spans, 1):
        stats["input_spans"] += 1
        stats["input_seconds"] += segment_end - segment_start
        for part_index, (part_start, part_end) in enumerate(ia.split_long(segment_start, segment_end, words), 1):
            run_index = 0
            for run_start, run_end in valid_runs(trace["time"], valid, part_start, part_end):
                picked = [w for w in words if w["start"] >= run_start - 0.02 and w["end"] <= run_end + 0.02]
                if len(picked) < 2:
                    continue
                word_start, word_end = float(picked[0]["start"]), float(picked[-1]["end"])
                if word_end - word_start < min_clip_s:
                    continue
                run_index += 1
                clip_id = f"{speaker}_u{utterance_index:04d}p{part_index}r{run_index}"
                summary = pose_summary(trace, word_start, word_end)
                mouth_p90 = summary.get("trace_mouth_open_p90")
                if mouth_p90 is not None and mouth_p90 < min_mouth_open_p90:
                    stats["mouth_low_rows"] += 1
                    stats["mouth_low_seconds"] += word_end - word_start
                    continue
                rows.append({
                    "video_path": str(video.resolve()),
                    "video_kind": "source",
                    "audio_path": str(ia.headset_wav(dst, meeting, letter).resolve()),
                    "transcript": " ".join(w["text"] for w in picked),
                    "language": "en",
                    "speaker_id": speaker,
                    "license": ia.LICENSE,
                    "provenance_id": ia.PROVENANCE_ID,
                    "split": "train",
                    "clip_id": clip_id,
                    "section": [round(word_start, 3), round(word_end, 3)],
                    "source_utterance": utterance_index,
                    "source_part": part_index,
                    "face_run": [round(run_start, 3), round(run_end, 3)],
                    **summary,
                })
    stats["output_rows"] = len(rows)
    stats["output_seconds"] = sum(float(row["section"][1]) - float(row["section"][0]) for row in rows)
    return rows, stats


def resegment(dst: Path, meetings: list[str], *, max_yaw: float = DEFAULT_MAX_YAW,
              max_pitch: float = DEFAULT_MAX_PITCH, min_eye_px: float = DEFAULT_MIN_EYE_PX,
              min_crop_inside: float = DEFAULT_MIN_CROP_INSIDE,
              min_mouth_open_p90: float = DEFAULT_MIN_MOUTH_OPEN_P90,
              min_clip_s: float = DEFAULT_MIN_CLIP_S) -> tuple[list[dict], list[dict]]:
    annot = dst / "annotations" / "manual"
    camera_maps = ia.parse_camera_map(annot / "corpusResources" / "meetings.xml")
    rows: list[dict] = []
    stats: list[dict] = []
    for unit in scan_units(dst, meetings):
        if unit["camera"] != camera_maps[unit["meeting"]][unit["speaker"]]:
            raise SystemExit(f"{unit['meeting']}_{unit['speaker']}: inconsistent camera metadata")
        speaker_rows, speaker_stats = resegment_speaker(
            dst, unit["meeting"], unit["speaker"], Path(unit["video"]),
            max_yaw=max_yaw, max_pitch=max_pitch, min_eye_px=min_eye_px,
            min_crop_inside=min_crop_inside, min_mouth_open_p90=min_mouth_open_p90,
            min_clip_s=min_clip_s)
        rows.extend(speaker_rows)
        stats.append(speaker_stats)
    rows.sort(key=lambda row: (row["speaker_id"], row["section"][0], row["clip_id"]))
    return rows, stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    scan = sub.add_parser("scan", help="scan correct closeups into reusable face traces")
    scan.add_argument("dst", type=Path)
    scan.add_argument("--meetings", nargs="*", default=list(ia.DEFAULT_MEETINGS))
    scan.add_argument("--shard", type=cv.parse_shard, default=(0, 1), help="I/N speaker-camera shard")
    scan.add_argument("--model-cache", type=Path, default=Path.home() / ".cache" / "comilla")
    scan.add_argument("--force", action="store_true")
    reseg = sub.add_parser("resegment", help="emit word-aligned subclips from cached traces")
    reseg.add_argument("dst", type=Path)
    reseg.add_argument("out", type=Path)
    reseg.add_argument("--meetings", nargs="*", default=list(ia.DEFAULT_MEETINGS))
    reseg.add_argument("--max-yaw", type=float, default=DEFAULT_MAX_YAW)
    reseg.add_argument("--max-pitch", type=float, default=DEFAULT_MAX_PITCH)
    reseg.add_argument("--min-eye-px", type=float, default=DEFAULT_MIN_EYE_PX)
    reseg.add_argument("--min-crop-inside", type=float, default=DEFAULT_MIN_CROP_INSIDE)
    reseg.add_argument("--min-mouth-open-p90", type=float, default=DEFAULT_MIN_MOUTH_OPEN_P90)
    reseg.add_argument("--min-clip-s", type=float, default=DEFAULT_MIN_CLIP_S)
    args = parser.parse_args()

    if args.command == "scan":
        units = scan_units(args.dst, args.meetings)
        index, count = args.shard
        picked = shard_units(units, (index, count))
        if not picked:
            print(json.dumps({"units": 0, "shard": f"{index}/{count}"}))
            return 0
        landmarks = cv.Landmarks(cv.model_path(args.model_cache))
        results = []
        for unit in picked:
            result = scan_unit(unit, args.dst, landmarks, force=args.force)
            results.append(result)
            print(json.dumps(result), file=sys.stderr)
        print(json.dumps({"units": len(results), "results": results}))
        return 0 if all(r["status"] in ("scanned", "cached") for r in results) else 1

    rows, stats = resegment(args.dst, args.meetings, max_yaw=args.max_yaw,
                            max_pitch=args.max_pitch, min_eye_px=args.min_eye_px,
                            min_crop_inside=args.min_crop_inside,
                            min_mouth_open_p90=args.min_mouth_open_p90, min_clip_s=args.min_clip_s)
    ia.dump_jsonl(args.out, rows)
    summary = {
        "rows": len(rows),
        "hours": round(sum(float(r["section"][1]) - float(r["section"][0]) for r in rows) / 3600, 4),
        "out": str(args.out),
        "speakers": stats,
    }
    print(json.dumps(summary))
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
