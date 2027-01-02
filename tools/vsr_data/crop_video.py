# /// script
# requires-python = "==3.12.*"
# dependencies = ["mediapipe==1.5.0", "numpy>=2,<3", "sentencepiece>=0.2,<0.3"]
# ///
"""Manifest of videos and transcripts -> auto_avsr training layout. Contract: README.md.

    uv run tools/vsr_data/crop_video.py manifest.jsonl OUT_DIR [--spm-model M --units U]

The crop is a port of Sources/Comilla/MouthTracker.swift (the on-device contract) with
MediaPipe landmarks in place of Apple Vision, padded from 88x88 to 96x96 for training.
Needs ffmpeg with libx264 on PATH. Runs on CPU.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import unicodedata
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from register import REGISTER, REPO, SAFE_ID, corpus_statuses, dataset_name, is_accepted  # noqa: E402


# Values shared with MouthTracker.swift and Recording.swift. The tests compare the crop with Swift.
REFERENCE = np.array([[102.07394306, 94.27230352], [156.36130542, 93.57815605],
                      [129.31337323, 157.82299635]])
WINDOW = 0.24  # trailing smoothing window, seconds
MAX_GAP = 0.5  # a longer gap starts a new track
UTTERANCE_GAP = 0.32  # Recording.swift ends the utterance here
STEP = 0.04  # 25 fps
SIDE = 96  # training crop; its centre 88x88 is the on-device crop
CORE_SIDE = 88  # the on-device centre crop inside SIDE
PRE_CROP_MAX_SIDE = 256  # square frames at or under this side are already mouth crops

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
EYE_A = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
EYE_B = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
        78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]

FIELDS = ("video_path", "transcript", "language", "speaker_id", "license", "provenance_id", "split")
SPLITS = ("train", "val", "test")
AUDIO_SUFFIX = ".flac"
LEGACY_AUDIO_SUFFIX = ".wav"
AUDIO_SUFFIXES = (AUDIO_SUFFIX, LEGACY_AUDIO_SUFFIX)


@dataclass
class FaceMeasurement:
    """One detector result, whether or not it is usable as a crop anchor."""

    anchors: np.ndarray | None
    center: np.ndarray
    size: float
    eye_distance: float
    yaw: float | None
    pitch: float | None
    roll: float | None
    valid: bool
    mouth_open: float | None = None


@dataclass(frozen=True)
class FacePolicy:
    """Opt-in face selection and pose gates. Defaults preserve the old exact-one-face gate."""

    target: str = "exactly-one"  # exactly-one | track-largest
    max_yaw: float | None = None
    max_pitch: float | None = None
    min_eye_distance: float = 0.0
    canonical_yaw: bool = False
    yaw_deadband: float = 8.0
    min_crop_inside: float = 0.0


@dataclass
class CropResult:
    crops: np.ndarray
    coverage: float
    start: float
    stats: dict


class Skip(Exception):
    """This clip cannot be used. The message says why."""


class NoAudio(OSError):
    """The source has no audio stream, or the wanted span has no samples."""


def atomic_jsonl(path: Path, rows: list[dict]) -> None:
    """Replace a generated JSONL without leaving a half-written batch behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                       encoding="utf-8")
        with tmp.open("rb") as handle:
            os.fsync(handle.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def parse_shard(text: str) -> tuple[int, int]:
    index, _, count = text.partition("/")
    if not (index.isdigit() and count.isdigit() and int(index) < int(count)):
        raise argparse.ArgumentTypeError("expected I/N with 0 <= I < N")
    return int(index), int(count)


def clip_shard(clip_id: str, count: int) -> int:
    """Stable worker assignment. Same clip always lands on the same shard."""
    return int(hashlib.md5(clip_id.encode(), usedforsecurity=False).hexdigest(), 16) % count


def append_jsonl(path: Path, row: dict) -> None:
    """One object, one line, flocked and fsynced. Shards share a manifest without a rewrite."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(row, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def video_timestamp_ms(previous_ms: int, frame_s: float) -> int:
    """Strictly increasing milliseconds for MediaPipe RunningMode.VIDEO.

    Isolated crop clips stay on FaceLandmarker IMAGE mode (the Swift still-frame
    contract). Live capture uses VIDEO; timestamps must never reset or go backwards.
    """
    ms = max(0, int(round(float(frame_s) * 1000.0)))
    return ms if ms > previous_ms else previous_ms + 1


def resume_records(out: Path) -> tuple[list[dict], dict[tuple[str, str], dict]]:
    """Load prior successful crop rows without requiring their section videos.

    Failed clips are retried: a transient unreadable download must not be made
    permanent. clip_id is unique inside a crop batch, so it is the resume key.
    Duplicate lines (crash after a retry, or overlapping shards) keep the first
    row that still has a crop. A row whose crop file is gone is retried.
    """
    manifest = out / "manifest.jsonl"
    done: list[dict] = []
    seen: dict[tuple[str, str], dict] = {}
    if not manifest.is_file():
        return done, seen
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (dataset_name(row["provenance_id"]), row["clip_id"])
        if key in seen:
            continue
        crop = out / row.get("crop_path", "")
        if not crop.is_file():
            continue
        seen[key] = row
        done.append(row)
    return done, seen


# --- section contract ----------------------------------------------------------------------

VIDEO_KINDS = ("source", "section")
CUT_DIRS = ("videos", "sections")


def section_span(row: dict) -> tuple[float, float] | None:
    """The span to decode from video_path, or None to read the whole file.

    `section` is in seconds of the original recording. It is applied only when
    video_path is that recording (`video_kind: "source"`). A file already cut to
    the span (`video_kind: "section"`) keeps `section` as provenance.

    Rows written before `video_kind` existed: the fetchers named each cut file
    after its clip (videos/<clip_id>.mp4, sections/<clip_id>.mp4); anything else
    is a full recording.
    """
    section = row.get("section")
    if not section:
        return None
    kind = row.get("video_kind")
    if not kind:
        video = Path(str(row.get("video_path", "")))
        cut = video.parent.name in CUT_DIRS and video.stem == row.get("clip_id")
        kind = "section" if cut else "source"
    return (float(section[0]), float(section[1])) if kind == "source" else None


# --- provenance ---------------------------------------------------------------------------

def load_manifest(path: Path, register: Path) -> list[dict]:
    """Validates every row before any video is touched."""
    statuses = corpus_statuses(register)
    rows, errors, seen = [], [], set()
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        bad = [f for f in FIELDS if not isinstance(row.get(f), str) or not row[f].strip()]
        if bad:
            errors.append(f"line {number}: missing {', '.join(bad)}")
            continue
        status = statuses.get(row["provenance_id"])
        if status is None:
            errors.append(f"line {number}: no Corpora row named {row['provenance_id']!r} in {register.name}")
        elif not is_accepted(status):
            errors.append(f"line {number}: {row['provenance_id']!r} is {status!r}, not accepted")
        if row.get("video_kind") not in (None, *VIDEO_KINDS):
            errors.append(f"line {number}: video_kind must be one of {', '.join(VIDEO_KINDS)}")
        if row["split"] not in SPLITS:
            errors.append(f"line {number}: split must be one of {', '.join(SPLITS)}")
        digest = hashlib.sha256(f"{row['video_path']}\n{row['transcript']}".encode()).hexdigest()[:10]
        row["clip_id"] = row.get("clip_id") or f"{row['speaker_id']}_{digest}"
        if not SAFE_ID.fullmatch(row["clip_id"]):
            errors.append(f"line {number}: clip_id/speaker_id must match {SAFE_ID.pattern}")
        key = (dataset_name(row["provenance_id"]), row["clip_id"])
        if key in seen:
            errors.append(f"line {number}: duplicate clip {row['clip_id']}")
        seen.add(key)
        rows.append(row)
    if errors:
        raise SystemExit("manifest rejected:\n  " + "\n  ".join(errors))
    if not rows:
        raise SystemExit("manifest is empty")
    return rows


def normalise(text: str) -> str:
    """Uppercase words and apostrophes, as in LRS3 labels. Keeps accented letters."""
    text = unicodedata.normalize("NFC", text).upper().replace("’", "'")
    return " ".join(re.sub(r"[^\w' ]|_", " ", text).split())


# --- geometry (MouthTracker.swift) ---------------------------------------------------------

def similarity(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares x' = [a -b; b a] x + t."""
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    p, q = source - source_mean, target - target_mean
    norm = (p * p).sum()
    a = (p * q).sum() / norm if norm > 0 else 1.0
    b = (p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]).sum() / norm if norm > 0 else 0.0
    matrix = np.array([[a, -b], [b, a]])
    return matrix, target_mean - matrix @ source_mean


def cut(gray: np.ndarray, anchors: np.ndarray, side: int = SIDE) -> np.ndarray:
    """side x side patch around the mouth. Bilinear; black outside the frame."""
    matrix, shift = similarity(anchors, REFERENCE)
    centre = matrix @ anchors[2] + shift
    offsets = np.arange(side) + 0.5 - side / 2
    columns, rows = np.meshgrid(centre[0] + offsets, centre[1] + offsets)
    source = (np.stack([columns, rows], axis=-1) - shift) @ np.linalg.inv(matrix).T - 0.5
    x, y = source[..., 0], source[..., 1]
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    height, width = gray.shape

    def value(xs, ys):
        inside = (xs >= 0) & (ys >= 0) & (xs < width) & (ys < height)
        return np.where(inside, gray[np.clip(ys, 0, height - 1), np.clip(xs, 0, width - 1)], 0.0)

    top = value(x0, y0) * (1 - fx) + value(x0 + 1, y0) * fx
    bottom = value(x0, y0 + 1) * (1 - fx) + value(x0 + 1, y0 + 1) * fx
    return np.clip(np.floor(top * (1 - fy) + bottom * fy + 0.5), 0, 255).astype(np.uint8)


class Tracker:
    """Trailing-window smoothing of the anchors; translation follows the current frame."""

    def __init__(self):
        self.history: list[tuple[float, np.ndarray]] = []

    def smooth(self, time: float, anchors: np.ndarray | None) -> np.ndarray | None:
        if anchors is None:
            self.history.clear()
            return None
        if self.history and (time <= self.history[-1][0] or time - self.history[-1][0] > MAX_GAP):
            self.history.clear()
        self.history.append((time, anchors))
        self.history = [(t, p) for t, p in self.history if time - t <= WINDOW]
        mean = np.mean([p for _, p in self.history], axis=0)
        return mean + (anchors.mean(axis=0) - mean.mean(axis=0))


def crop_inside_fractions(frame_size: tuple[int, int], anchors: np.ndarray, *,
                          side: int = CORE_SIDE, samples: int = 17) -> np.ndarray:
    """Approximate share of the centre crop that maps inside the source frame.

    `frame_size` is (width, height). The crop transform is affine, so a uniform
    output-grid sample is an area estimate of the source parallelogram. Invalid
    anchor rows score zero; cropping them would only synthesize black padding.
    """
    arr = np.asarray(anchors, dtype=float)
    if arr.ndim == 2:
        arr = arr[None]
    if arr.size == 0:
        return np.zeros(0, dtype=float)
    if arr.ndim != 3 or arr.shape[1:] != (3, 2):
        raise ValueError(f"anchors must have shape (n, 3, 2), got {arr.shape}")
    width, height = frame_size
    finite = np.isfinite(arr).all(axis=(1, 2))
    source_mean = arr.mean(axis=1, keepdims=True)
    target_mean = REFERENCE.mean(axis=0)
    p = arr - source_mean
    q = REFERENCE - target_mean
    norm = (p * p).sum(axis=(1, 2))
    usable = finite & (norm > 0)
    a = np.zeros(len(arr), dtype=float)
    b = np.zeros(len(arr), dtype=float)
    a[usable] = (p[usable] * q).sum(axis=(1, 2)) / norm[usable]
    b[usable] = ((p[usable, :, 0] * q[:, 1]) - (p[usable, :, 1] * q[:, 0])).sum(axis=1) / norm[usable]
    denominator = a * a + b * b
    usable &= denominator > 0

    axis = np.linspace(0.5 - side / 2, side / 2 - 0.5, samples)
    grid_x, grid_y = np.meshgrid(axis, axis)
    dx = grid_x.ravel()[None, :]
    dy = grid_y.ravel()[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        source_x = arr[:, 2, 0, None] + (a[:, None] * dx - b[:, None] * dy) / denominator[:, None] - 0.5
        source_y = arr[:, 2, 1, None] + (b[:, None] * dx + a[:, None] * dy) / denominator[:, None] - 0.5
    inside = (source_x >= 0) & (source_y >= 0) & (source_x < width) & (source_y < height)
    inside &= usable[:, None]
    return inside.mean(axis=1)


def crop_inside_fraction(frame_size: tuple[int, int], anchors: np.ndarray, *,
                         side: int = CORE_SIDE, samples: int = 17) -> float:
    """Scalar form of crop_inside_fractions for one anchor triplet."""
    return float(crop_inside_fractions(frame_size, anchors[None], side=side, samples=samples)[0])


def resample(crops: list[tuple[float, np.ndarray]]) -> list[np.ndarray]:
    """Nearest-timestamp 25 fps sampling of the crops, as Recording.swift does."""
    if not crops:
        raise Skip("no usable face")
    (previous_time, previous), out = crops[0], [crops[0][1]]
    next_time = previous_time + STEP
    for time, crop in crops[1:]:
        if not 0 < time - previous_time < UTTERANCE_GAP:
            raise Skip(f"face lost or frame gap of {time - previous_time:.2f}s at {previous_time:.2f}s; "
                       "split the clip and its transcript")
        while next_time <= time + 0.0001:
            out.append(previous if next_time - previous_time < time - next_time else crop)
            next_time += STEP
        previous_time, previous = time, crop
    return out


# --- video and landmarks -------------------------------------------------------------------

def model_path(cache: Path) -> Path:
    """The official Apache-2.0 task file, fetched once and pinned by hash."""
    path = cache / "face_landmarker.task"
    if not path.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        urllib.request.urlretrieve(MODEL_URL, partial)
        partial.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_SHA256:
        raise SystemExit(f"{path} does not match the pinned hash; delete it and retry")
    return path


def ordered_anchors(points: np.ndarray, width: int, height: int) -> np.ndarray | None:
    """[image-left eye, image-right eye, mouth] in pixels, or None when geometry is unusable."""
    left, right, mouth = (points[i].mean(axis=0) for i in (EYE_A, EYE_B, LIPS))
    eyes, down = right - left, mouth - left
    if eyes[0] * down[1] - eyes[1] * down[0] < 0:  # the mouth lies below the eye line
        left, right = right, left
    eye_distance = float(np.linalg.norm(right - left))
    if not (0 <= mouth[0] <= width and 0 <= mouth[1] <= height) or eye_distance < 1:
        return None
    return np.stack([left, right, mouth])


def rotation_pose(matrix: np.ndarray) -> tuple[float, float, float] | None:
    """Yaw, pitch and roll in degrees from MediaPipe's 4x4 face transform.

    The sign convention is calibrated so horizontally mirroring the image flips
    the yaw sign. MediaPipe's matrix is a camera-space pose estimate, not an
    anatomical truth; treat the angles as a relative quality measure.
    """
    r = np.asarray(matrix, dtype=float)
    if r.shape != (4, 4) or not np.isfinite(r[:3, :3]).all():
        return None
    yaw_scale = math.hypot(r[0, 0], r[1, 0])
    if yaw_scale == 0:
        return None
    yaw = math.degrees(math.atan2(-r[2, 0], yaw_scale))
    pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    return yaw, pitch, roll


BAR_LEVEL = 24  # a row or column no brighter than this anywhere is part of a black bar
BAR_SHARE = 0.08  # bars thinner than this share of the frame do not move the detector


def picture_area(rgb: np.ndarray) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of the picture inside black bars, or the whole frame.

    The face detector scales its input to a square, so wide bars shrink a face until it is
    missed. Frames without large bars are left alone, which keeps the Swift parity.
    """
    height, width = rgb.shape[:2]
    step = 4  # every fourth pixel is enough to find a bar, and this runs on every frame
    lit = rgb[::step, ::step].max(axis=2) > BAR_LEVEL
    rows, columns = np.flatnonzero(lit.mean(axis=1) > 0.01), np.flatnonzero(lit.mean(axis=0) > 0.01)
    if not len(rows) or not len(columns):
        return 0, 0, width, height
    left, top = columns[0] * step, rows[0] * step
    right, bottom = min(width, (columns[-1] + 1) * step), min(height, (rows[-1] + 1) * step)
    if width - (right - left) < BAR_SHARE * width and height - (bottom - top) < BAR_SHARE * height:
        return 0, 0, width, height
    return int(left), int(top), int(right), int(bottom)


class Landmarks:
    def __init__(self, model: Path, num_faces: int = 2):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        self.detector = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)), num_faces=num_faces,
            output_facial_transformation_matrixes=True))

    def measure(self, rgb: np.ndarray) -> list[FaceMeasurement]:
        """All detected faces with anchors, size and pose, without an exact-one-face policy."""
        height, width = rgb.shape[:2]
        left, top, right, bottom = picture_area(rgb)
        inner = np.ascontiguousarray(rgb[top:bottom, left:right])
        result = self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=inner))
        matrices = list(getattr(result, "facial_transformation_matrixes", []) or [])
        out = []
        for index, mesh in enumerate(result.face_landmarks):
            points = np.array([[p.x * (right - left) + left, p.y * (bottom - top) + top]
                               for p in mesh])
            low = points.min(axis=0)
            high = points.max(axis=0)
            anchors = ordered_anchors(points, width, height)
            eye_distance = float(np.linalg.norm(anchors[1] - anchors[0])) if anchors is not None else 0.0
            pose = rotation_pose(np.asarray(matrices[index])) if index < len(matrices) else None
            yaw, pitch, roll = pose if pose else (None, None, None)
            mouth_open = None
            if anchors is not None and eye_distance > 0:
                mouth_open = float(np.linalg.norm(points[13] - points[14]) / eye_distance)
            out.append(FaceMeasurement(
                anchors=anchors,
                center=(low + high) / 2,
                size=float(np.linalg.norm(high - low)),
                eye_distance=eye_distance,
                yaw=yaw,
                pitch=pitch,
                roll=roll,
                valid=anchors is not None,
                mouth_open=mouth_open,
            ))
        return out

    def __call__(self, rgb: np.ndarray) -> np.ndarray | None:
        """Legacy gate: anchors only when exactly one valid face is detected."""
        found = self.measure(rgb)
        if len(found) != 1 or not found[0].valid:
            return None
        return found[0].anchors


def detect_measurements(landmarks, rgb: np.ndarray) -> list[FaceMeasurement]:
    """Use the measurement API when present, with a callable anchor-only compatibility path."""
    measure = getattr(landmarks, "measure", None)
    if callable(measure):
        return measure(rgb)
    anchors = landmarks(rgb)
    if anchors is None:
        return []
    eye_distance = float(np.linalg.norm(anchors[1] - anchors[0]))
    return [FaceMeasurement(
        anchors=anchors,
        center=anchors.mean(axis=0),
        size=eye_distance * 2,
        eye_distance=eye_distance,
        yaw=None,
        pitch=None,
        roll=None,
        valid=True,
    )]


class TargetSelector:
    """Largest-face acquisition plus proximity/size tracking for fixed closeup cameras."""

    def __init__(self, reacquire_after: float = 1.0):
        self.previous_center: np.ndarray | None = None
        self.previous_size = 0.0
        self.previous_time: float | None = None
        self.reacquire_after = reacquire_after
        self.switches = 0

    def select(self, measurements: list[FaceMeasurement], time: float) -> FaceMeasurement | None:
        valid = [m for m in measurements if m.valid]
        if not valid:
            return None
        expired = (self.previous_center is None or self.previous_time is None or
                   time - self.previous_time > self.reacquire_after)
        if expired:
            chosen = max(valid, key=lambda m: m.size)
            if self.previous_center is not None:
                self.switches += 1
        else:
            assert self.previous_center is not None
            scored = []
            for measurement in valid:
                distance = float(np.linalg.norm(measurement.center - self.previous_center))
                scale = max(measurement.size, self.previous_size, 1.0)
                size_ratio = min(measurement.size, self.previous_size) / scale
                if distance / scale < 0.8 and size_ratio > 0.45:
                    scored.append((distance / scale + (1 - size_ratio), measurement))
            if not scored:
                return None
            chosen = min(scored, key=lambda pair: pair[0])[1]
        self.previous_center = chosen.center.copy()
        self.previous_size = chosen.size
        self.previous_time = time
        return chosen


def pose_acceptable(measurement: FaceMeasurement, policy: FacePolicy) -> bool:
    if not measurement.valid or measurement.eye_distance < policy.min_eye_distance:
        return False
    if policy.max_yaw is not None and (measurement.yaw is None or abs(measurement.yaw) > policy.max_yaw):
        return False
    if policy.max_pitch is not None and (measurement.pitch is None or abs(measurement.pitch) > policy.max_pitch):
        return False
    return True


def mirrored_measurement(measurement: FaceMeasurement, width: int) -> FaceMeasurement:
    """The same detection after a horizontal image flip, including eye order and pose sign."""
    anchors = None
    if measurement.anchors is not None:
        anchors = measurement.anchors.copy()
        anchors[:, 0] = width - 1 - anchors[:, 0]
        anchors[[0, 1]] = anchors[[1, 0]]
    center = measurement.center.copy()
    center[0] = width - 1 - center[0]
    return FaceMeasurement(
        anchors=anchors,
        center=center,
        size=measurement.size,
        eye_distance=measurement.eye_distance,
        yaw=-measurement.yaw if measurement.yaw is not None else None,
        pitch=measurement.pitch,
        roll=-measurement.roll if measurement.roll is not None else None,
        valid=measurement.valid,
        mouth_open=measurement.mouth_open,
    )


def probe_video(path: Path, any_fps: bool = False) -> tuple[int, int, float] | None:
    """width, height and average fps from ffprobe, or None when unreadable.

    `any_fps` accepts an implausible rate, for callers that resample anyway."""
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,avg_frame_rate:stream_side_data=rotation",
         "-of", "json", str(path)],
        capture_output=True, text=True)
    if probe.returncode:
        return None
    try:
        stream = json.loads(probe.stdout)["streams"][0]
        width, height = int(stream["width"]), int(stream["height"])
        numerator, denominator = (float(part) for part in str(stream["avg_frame_rate"]).split("/", 1))
        fps = numerator / denominator if denominator else 0.0
        # ffmpeg applies the display matrix while decoding, so a quarter turn swaps the
        # frame the caller receives. The stored size is what ffprobe reports.
        turn = next((float(d["rotation"]) for d in stream.get("side_data_list", [])
                     if "rotation" in d), 0.0)
        if round(turn / 90) % 2:
            width, height = height, width
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    plausible = any_fps or 1 <= fps <= 240
    return (width, height, fps) if width > 0 and height > 0 and plausible else None


def frames_ffmpeg(path: Path, section: tuple[float, float] | None = None):
    """Decode with ffmpeg, optionally only one source time span.

    This is the container fallback for AVI/AV1 files OpenCV cannot read, and the
    canonical section reader: piping decoded frames avoids writing one re-encoded
    intermediate per transcript span. A section is resampled to 25 fps by ffmpeg:
    some archive.org encodes report a 1000 fps timebase with duplicated frames.
    """
    info = probe_video(path, any_fps=section is not None)
    if info is None:
        raise Skip("cannot open video or read its frame rate")
    width, height, fps = info
    command = ["ffmpeg", "-v", "error"]
    if section is not None:
        start, end = section
        if end <= start:
            raise Skip("section end is not after its start")
        command += ["-ss", f"{start:.3f}"]
    command += ["-i", str(path)]
    if section is not None:
        command += ["-t", f"{section[1] - section[0]:.3f}", "-vf", "fps=25"]
        fps = 25.0
    command += ["-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdout is not None
    size = width * height * 3
    index = 0

    def exact(count: int) -> bytes:
        chunks, remaining = [], count
        while remaining:
            chunk = process.stdout.read(remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    try:
        while True:
            payload = exact(size)
            if not payload:
                break
            if len(payload) != size:
                process.kill()
                raise Skip("truncated video frame while decoding")
            frame = np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 3)
            yield index / fps, frame
            index += 1
    finally:
        if process.poll() is None:
            process.kill()
        stderr = process.communicate()[1].decode(errors="replace").strip()
    if index == 0:
        raise Skip(f"cannot decode video frames{': ' + stderr if stderr else ''}")


def frames(path: Path, section: tuple[float, float] | None = None):
    """Yields (seconds, BGR frame), optionally only one source time span.

    OpenCV is first for full videos because it preserves container timestamps;
    sections always use ffmpeg so no per-clip intermediate file is needed.
    """
    if section is not None:
        yield from frames_ffmpeg(path, section)
        return
    import cv2

    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    opened = capture.isOpened() and 1 <= fps <= 240
    previous, index, yielded = -1.0, 0, False
    try:
        while opened:
            ok, frame = capture.read()
            if not ok:
                break
            time = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if time <= previous:  # some containers report no timestamps
                time = previous + 1 / fps if index else 0.0
            yield time, frame
            yielded = True
            previous, index = time, index + 1
    finally:
        capture.release()
    if yielded:
        return
    yield from frames_ffmpeg(path)


def median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def rounded(value: float | None, digits: int = 2) -> float | None:
    return round(value, digits) if value is not None else None


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def crop_clip_measure(path: Path, landmarks, min_coverage: float, max_frames: int,
                      policy: FacePolicy | None = None,
                      section: tuple[float, float] | None = None) -> CropResult:
    """Crop one clip and retain pose/target measurements in the result metadata."""
    import cv2

    policy = policy or FacePolicy()
    if policy.target not in ("exactly-one", "track-largest"):
        raise ValueError(f"unknown face target policy {policy.target!r}")
    if not path.is_file():
        raise Skip("video not found")
    tracker, crops, total = Tracker(), [], 0
    base = float(section[0]) if section is not None else 0.0
    selector = TargetSelector() if policy.target == "track-largest" else None
    mirrored = 0
    mirror_state = False
    yaw_values: list[float] = []
    pitch_values: list[float] = []
    roll_values: list[float] = []
    abs_yaw_values: list[float] = []
    eye_values: list[float] = []
    crop_inside_values: list[float] = []
    pose_frames = 0
    for time, bgr in frames(path, section):
        total += 1
        height, width = bgr.shape[:2]
        found = detect_measurements(landmarks, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if policy.target == "exactly-one":
            measurement = found[0] if len(found) == 1 else None
        else:
            assert selector is not None
            measurement = selector.select(found, time)
        acceptable = measurement is not None and pose_acceptable(measurement, policy)
        if acceptable and policy.min_crop_inside > 0 and measurement is not None and measurement.anchors is not None:
            inside = crop_inside_fraction((width, height), measurement.anchors)
            crop_inside_values.append(inside)
            acceptable = inside >= policy.min_crop_inside
        if measurement is not None and measurement.valid:
            if measurement.yaw is not None:
                pose_frames += 1
                yaw_values.append(measurement.yaw)
                abs_yaw_values.append(abs(measurement.yaw))
            if measurement.pitch is not None:
                pitch_values.append(measurement.pitch)
            if measurement.roll is not None:
                roll_values.append(measurement.roll)
            eye_values.append(measurement.eye_distance)
        if acceptable and policy.canonical_yaw and measurement is not None and measurement.yaw is not None:
            if measurement.yaw < -policy.yaw_deadband:
                mirror_state = True
            elif measurement.yaw > policy.yaw_deadband:
                mirror_state = False
            if mirror_state:
                bgr = cv2.flip(bgr, 1)
                measurement = mirrored_measurement(measurement, width)
                mirrored += 1
        anchors = tracker.smooth(time, measurement.anchors if acceptable and measurement else None)
        if (anchors is not None and policy.min_crop_inside > 0 and
                crop_inside_fraction((width, height), anchors) < policy.min_crop_inside):
            anchors = None
        if anchors is not None:
            crops.append((time, cut(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), anchors)))
        if total > max_frames * 10:  # bounds memory for a mistakenly long input
            raise Skip("video is far longer than --max-frames")
    coverage = len(crops) / total if total else 0.0
    if coverage < min_coverage:
        raise Skip(f"one face found in {coverage:.0%} of frames, need {min_coverage:.0%}")
    out = resample(crops)
    if len(out) > max_frames:
        raise Skip(f"{len(out)} frames at 25 fps, more than {max_frames}; split the clip")
    stats = {
        "pose_frames": pose_frames,
        "pose_coverage": round(pose_frames / total, 4) if total else 0.0,
        "yaw_median": rounded(median(yaw_values)),
        "yaw_p90_abs": rounded(percentile(abs_yaw_values, 0.9)),
        "pitch_median": rounded(median(pitch_values)),
        "roll_median": rounded(median(roll_values)),
        "eye_distance_median": rounded(median(eye_values)),
        "crop_inside_median": rounded(median(crop_inside_values)),
        "mirrored_frames": mirrored,
        "mirror_fraction": round(mirrored / total, 4) if total else 0.0,
        "target_switches": selector.switches if selector is not None else 0,
        "normalization": "canonical-yaw-v1" if policy.canonical_yaw else "similarity-v1",
    }
    return CropResult(np.stack(out), coverage, base + crops[0][0], stats)


def crop_clip(path: Path, landmarks, min_coverage: float, max_frames: int) -> tuple[np.ndarray, float, float]:
    """Returns (96x96 crops at 25 fps, face coverage, seconds of the first crop's frame)."""
    result = crop_clip_measure(path, landmarks, min_coverage, max_frames)
    return result.crops, result.coverage, result.start


def first_face_time(path: Path, landmarks) -> float:
    """Timestamp of the first frame crop_clip keeps, where its output starts."""
    import cv2

    for time, bgr in frames(path):
        if landmarks(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)) is not None:
            return time
    raise Skip("no usable face")


def is_pre_cropped(path: Path) -> bool:
    """True when the clip already is a small square mouth crop, not a full frame.

    Uses ffprobe dimensions rather than OpenCV so canonical AV1 crops are
    recognised on hosts whose OpenCV build cannot decode them.
    """
    if not path.is_file():
        return False
    probed = probe_video(path)
    if probed is None:
        return False
    width, height, _fps = probed
    return width == height and 0 < width <= PRE_CROP_MAX_SIDE


def pre_cropped_clip(path: Path, max_frames: int) -> tuple[np.ndarray, float, float]:
    """Decodes an already-cropped clip to 25 fps 96x96 gray frames.

    Same return shape as crop_clip: (crops, coverage, first frame's seconds).
    Coverage is 1.0 because no face detection runs; the first frame sits at
    the clip's own start, so audio lines up from 0.
    """
    import cv2

    if not path.is_file():
        raise Skip("video not found")
    samples, total = [], 0
    for time, bgr in frames(path):
        total += 1
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if gray.shape[0] != gray.shape[1]:
            raise Skip(f"pre-cropped clip is {gray.shape[1]}x{gray.shape[0]}, not square")
        if gray.shape[0] != SIDE:
            gray = cv2.resize(gray, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
        samples.append((time, gray))
        if total > max_frames * 10:  # bounds memory for a mistakenly long input
            raise Skip("video is far longer than --max-frames")
    if not samples:
        raise Skip("no frames")
    out = resample(samples)
    if len(out) > max_frames:
        raise Skip(f"{len(out)} frames at 25 fps, more than {max_frames}; split the clip")
    return np.stack(out), 1.0, samples[0][0]


def media_duration(path: Path) -> float | None:
    """Container duration in seconds, or None when ffprobe cannot read it."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                            "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    try:
        return float(probe.stdout.strip())
    except ValueError:
        return None


def preferred_audio_path(video: Path) -> Path:
    """Where new aligned audio belongs beside a crop video."""
    return video.with_suffix(AUDIO_SUFFIX)


def existing_audio_path(video: Path) -> Path | None:
    """Canonical FLAC first, then the legacy PCM wav sibling."""
    for suffix in AUDIO_SUFFIXES:
        candidate = video.with_suffix(suffix)
        if candidate.is_file():
            return candidate
    return None


def write_video(path: Path, crops: np.ndarray) -> None:
    """Grayscale AV1 at the agreed storage operating point, SVT q30.

    This is intentionally lossy compression, not a byte-exact intermediate:
    96x96 mouth crops are small and smooth enough that q30 gives about an
    order-of-magnitude storage saving while torchcodec/ffmpeg decode them
    directly at training time.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray",
                    "-s", f"{crops.shape[2]}x{crops.shape[1]}", "-r", "25", "-i", "-",
                    "-c:v", "libsvtav1", "-crf", "30", "-preset", "8", "-pix_fmt", "gray", str(path)],
                   input=crops.tobytes(), check=True)


def write_audio(source: Path, out: Path, start: float, seconds: float | None) -> None:
    """16 kHz mono audio aligned to the crop's first frame, beside its mp4.

    FLAC is canonical; a `.wav` output name is still accepted for legacy
    backfill callers and receives PCM.

    `seconds=None` runs to the end of the source. Raises NoAudio when the
    section has no audio stream or the span decodes to nothing, and
    CalledProcessError on other ffmpeg failures.
    """
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                            "-show_entries", "stream=codec_type", "-of", "csv=p=0",
                            str(source)], capture_output=True, text=True)
    if "audio" not in probe.stdout:
        raise NoAudio(f"{source}: no audio stream")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.stem}.{os.getpid()}.tmp{out.suffix}")  # ffmpeg picks the muxer by suffix
    command = ["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-i", str(source),
               "-vn", "-ac", "1", "-ar", "16000", "-af", "asetnsamples=1024",
               "-c:a", "flac" if out.suffix == AUDIO_SUFFIX else "pcm_s16le"]
    if seconds is not None:
        command += ["-t", f"{seconds:.3f}"]
    try:
        subprocess.run(command + [str(tmp)], check=True)
        probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                "-of", "csv=p=0", str(tmp)], capture_output=True, text=True)
        try:
            duration = float(probe.stdout.strip())
        except ValueError:
            duration = 0.0
        if probe.returncode or duration <= 0:
            raise NoAudio(f"{source}: no audio samples at {start:.3f}s")
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)


class Tokenizer:
    """Same mapping as auto_avsr TextTransform. There is no default vocabulary on purpose."""

    def __init__(self, model: Path, units: Path):
        import sentencepiece

        self.spm = sentencepiece.SentencePieceProcessor(model_file=str(model))
        self.ids = dict(line.rsplit(" ", 1) for line in units.read_text(encoding="utf-8").splitlines())

    def __call__(self, text: str) -> str:
        return " ".join(self.ids.get(p, self.ids["<unk>"]) for p in self.spm.EncodeAsPieces(text))


def convert(manifest: Path, out: Path, *, landmarks, tokenizer=None, register: Path = REGISTER,
            min_coverage: float = 0.9, max_frames: int = 600,
            face_policy: FacePolicy | None = None,
            shard: tuple[int, int] = (0, 1)) -> tuple[int, int]:
    """Returns (total accepted clips, skips in this run).

    An existing output is a resumable batch: accepted clips keep their crops
    and are skipped without reading the deleted source section. Failed clips
    are attempted again when their source still exists. Several processes may
    share one OUT_DIR when each is given a distinct --shard I/N.
    """
    rows = load_manifest(manifest, register)
    index, count = shard
    out.mkdir(parents=True, exist_ok=True)
    done, seen = resume_records(out)
    skipped = []
    labels = {split: [] for split in SPLITS}
    for previous in done:
        if tokenizer:
            dataset = dataset_name(previous["provenance_id"])
            relative = f"{dataset}_video/{previous['clip_id']}.mp4"
            labels[previous["split"]].append(
                f"{dataset},{relative},{previous['frames']},{tokenizer(previous['text'])}")
    for row in rows:
        if clip_shard(row["clip_id"], count) != index:
            continue
        key = (dataset_name(row["provenance_id"]), row["clip_id"])
        if key in seen:
            continue
        dataset = dataset_name(row["provenance_id"])
        relative = f"{dataset}_video/{row['clip_id']}.mp4"
        try:
            text = normalise(row["transcript"])
            if not text:
                raise Skip("transcript has no words")
            source = manifest.parent / row["video_path"]  # absolute paths stay absolute
            result = crop_clip_measure(source, landmarks, min_coverage, max_frames, face_policy,
                                       section=section_span(row))
            crops, coverage, start = result.crops, result.coverage, result.start
        except Skip as reason:
            skip = {"clip_id": row["clip_id"], "video_path": row["video_path"], "reason": str(reason)}
            skipped.append(skip)
            print(f"skip {row['clip_id']}: {reason}", file=sys.stderr)
            append_jsonl(out / "skipped.jsonl", skip)
            continue
        video = out / dataset / relative
        write_video(video, crops)
        audio = AUDIO_SUFFIX.removeprefix(".")
        try:
            audio_source = (manifest.parent / row["audio_path"]) if row.get("audio_path") else source
            write_audio(audio_source, preferred_audio_path(video), start, len(crops) / 25)
        except (subprocess.CalledProcessError, OSError) as reason:
            audio = "none"
            print(f"warning {row['clip_id']}: no audio track ({reason})", file=sys.stderr)
        text_path = out / dataset / f"{dataset}_text" / f"{row['clip_id']}.txt"
        text_path.parent.mkdir(parents=True, exist_ok=True)
        text_path.write_text(text, encoding="utf-8")
        if tokenizer:
            labels.setdefault(row["split"], []).append(f"{dataset},{relative},{len(crops)},{tokenizer(text)}")
        accepted = {**row, "crop_path": f"{dataset}/{relative}", "text": text,
                    "frames": len(crops), "face_coverage": round(coverage, 4), "audio": audio,
                    **result.stats}
        done.append(accepted)
        seen[key] = accepted
        # A timeout loses at most the current clip. Shards append; they do not rewrite.
        append_jsonl(out / "manifest.jsonl", accepted)
        if tokenizer:
            atomic_labels(out / "labels", labels)
    if tokenizer:
        atomic_labels(out / "labels", labels)
    held_out = {r["speaker_id"] for r in done if r["split"] != "train"}
    shared = sorted(held_out & {r["speaker_id"] for r in done if r["split"] == "train"})
    if shared:
        print(f"warning: speakers in train and in val/test: {', '.join(shared)}", file=sys.stderr)
    return len(done), len(skipped)


def atomic_labels(label_dir: Path, labels: dict[str, list[str]]) -> None:
    label_dir.mkdir(exist_ok=True)
    for split, lines in labels.items():
        path = label_dir / f"{split}.csv"
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--spm-model", type=Path, help="SentencePiece model; with --units writes labels/*.csv")
    parser.add_argument("--units", type=Path, help="units file, one '<piece> <id>' per line")
    parser.add_argument("--min-coverage", type=float, default=0.9, help="share of frames with one face")
    parser.add_argument("--target-face", choices=("exactly-one", "track-largest"), default="exactly-one",
                        help="face identity policy; track-largest is for fixed closeup cameras")
    parser.add_argument("--max-yaw", type=float, help="reject frames beyond this absolute yaw in degrees")
    parser.add_argument("--max-pitch", type=float, help="reject frames beyond this absolute pitch in degrees")
    parser.add_argument("--min-eye-distance", type=float, default=0.0,
                        help="reject faces smaller than this inter-eye pixel distance")
    parser.add_argument("--min-crop-inside", type=float, default=0.0,
                        help="reject frames when less than this share of the centre crop maps inside the source")
    parser.add_argument("--canonical-yaw", action="store_true",
                        help="mirror negative-yaw frames into one canonical orientation with hysteresis")
    parser.add_argument("--yaw-deadband", type=float, default=8.0,
                        help="degrees around zero where canonical-yaw keeps the previous mirror state")
    parser.add_argument("--max-frames", type=int, default=600, help="longest clip at 25 fps")
    parser.add_argument("--model-cache", type=Path, default=Path.home() / ".cache" / "comilla")
    parser.add_argument("--register", type=Path, default=REGISTER,
                        help="provenance register to gate against (default: the repo's)")
    parser.add_argument("--shard", type=parse_shard, default=(0, 1),
                        help="I/N: this process takes clips whose md5(clip_id) %% N == I")
    args = parser.parse_args()
    if bool(args.spm_model) != bool(args.units):
        parser.error("--spm-model and --units go together")
    tokenizer = Tokenizer(args.spm_model, args.units) if args.units else None
    policy = FacePolicy(target=args.target_face, max_yaw=args.max_yaw, max_pitch=args.max_pitch,
                        min_eye_distance=args.min_eye_distance, canonical_yaw=args.canonical_yaw,
                        yaw_deadband=args.yaw_deadband, min_crop_inside=args.min_crop_inside)
    done, skipped = convert(args.manifest, args.out, landmarks=Landmarks(model_path(args.model_cache)),
                            tokenizer=tokenizer, register=args.register,
                            min_coverage=args.min_coverage, max_frames=args.max_frames,
                            face_policy=policy, shard=args.shard)
    print(f"{done} clips written to {args.out}, {skipped} skipped")
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
