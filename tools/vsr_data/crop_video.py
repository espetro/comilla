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
import os
import re
import subprocess
import sys
import unicodedata
import urllib.request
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


class Landmarks:
    def __init__(self, model: Path):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        self.detector = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)), num_faces=2))

    def __call__(self, rgb: np.ndarray) -> np.ndarray | None:
        """[image-left eye, image-right eye, mouth] in pixels, or None unless exactly one face."""
        result = self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        if len(result.face_landmarks) != 1:
            return None
        height, width = rgb.shape[:2]
        points = np.array([[p.x * width, p.y * height] for p in result.face_landmarks[0]])
        left, right, mouth = (points[i].mean(axis=0) for i in (EYE_A, EYE_B, LIPS))
        eyes, down = right - left, mouth - left
        if eyes[0] * down[1] - eyes[1] * down[0] < 0:  # the mouth lies below the eye line
            left, right = right, left
        if not (0 <= mouth[0] <= width and 0 <= mouth[1] <= height) or np.linalg.norm(right - left) < 1:
            return None
        return np.stack([left, right, mouth])


def frames(path: Path):
    """Yields (seconds, BGR frame)."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not capture.isOpened() or not 1 <= fps <= 240:
        raise Skip("cannot open video or read its frame rate")
    previous, index = -1.0, 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            time = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if time <= previous:  # some containers report no timestamps
                time = previous + 1 / fps if index else 0.0
            yield time, frame
            previous, index = time, index + 1
    finally:
        capture.release()


def crop_clip(path: Path, landmarks, min_coverage: float, max_frames: int) -> tuple[np.ndarray, float, float]:
    """Returns (96x96 crops at 25 fps, face coverage, seconds of the first crop's frame)."""
    import cv2

    if not path.is_file():
        raise Skip("video not found")
    tracker, crops, total = Tracker(), [], 0
    for time, bgr in frames(path):
        total += 1
        anchors = tracker.smooth(time, landmarks(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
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
    return np.stack(out), coverage, crops[0][0]


def first_face_time(path: Path, landmarks) -> float:
    """Timestamp of the first frame crop_clip keeps, where its output starts."""
    import cv2

    for time, bgr in frames(path):
        if landmarks(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)) is not None:
            return time
    raise Skip("no usable face")


def is_pre_cropped(path: Path) -> bool:
    """True when the clip already is a small square mouth crop, not a full frame."""
    import cv2

    if not path.is_file():
        return False
    capture = cv2.VideoCapture(str(path))
    try:
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok:
        return False
    height, width = frame.shape[:2]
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


def write_video(path: Path, crops: np.ndarray) -> None:
    """Lossless grayscale H.264, so training sees exactly these bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray",
                    "-s", f"{crops.shape[2]}x{crops.shape[1]}", "-r", "25", "-i", "-",
                    "-c:v", "libx264", "-qp", "0", "-pix_fmt", "gray", str(path)],
                   input=crops.tobytes(), check=True)


def write_audio(source: Path, out: Path, start: float, seconds: float | None) -> None:
    """16 kHz mono PCM wav aligned to the crop's first frame, beside its mp4.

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
    tmp = out.with_name(f".{out.stem}.{os.getpid()}.tmp.wav")  # ffmpeg picks the muxer by suffix
    command = ["ffmpeg", "-loglevel", "error", "-y", "-i", str(source),
               "-ss", f"{start:.3f}", "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"]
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
            crops, coverage, start = crop_clip(source, landmarks, min_coverage, max_frames)
        except Skip as reason:
            skip = {"clip_id": row["clip_id"], "video_path": row["video_path"], "reason": str(reason)}
            skipped.append(skip)
            print(f"skip {row['clip_id']}: {reason}", file=sys.stderr)
            append_jsonl(out / "skipped.jsonl", skip)
            continue
        video = out / dataset / relative
        write_video(video, crops)
        audio = "wav"
        try:
            write_audio(source, video.with_suffix(".wav"), start, len(crops) / 25)
        except (subprocess.CalledProcessError, OSError) as reason:
            audio = "none"
            print(f"warning {row['clip_id']}: no audio track ({reason})", file=sys.stderr)
        text_path = out / dataset / f"{dataset}_text" / f"{row['clip_id']}.txt"
        text_path.parent.mkdir(parents=True, exist_ok=True)
        text_path.write_text(text, encoding="utf-8")
        if tokenizer:
            labels.setdefault(row["split"], []).append(f"{dataset},{relative},{len(crops)},{tokenizer(text)}")
        accepted = {**row, "crop_path": f"{dataset}/{relative}", "text": text,
                    "frames": len(crops), "face_coverage": round(coverage, 4), "audio": audio}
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
    parser.add_argument("--max-frames", type=int, default=600, help="longest clip at 25 fps")
    parser.add_argument("--model-cache", type=Path, default=Path.home() / ".cache" / "comilla")
    parser.add_argument("--register", type=Path, default=REGISTER,
                        help="provenance register to gate against (default: the repo's)")
    parser.add_argument("--shard", type=parse_shard, default=(0, 1),
                        help="I/N: this process takes clips whose md5(clip_id) % N == I")
    args = parser.parse_args()
    if bool(args.spm_model) != bool(args.units):
        parser.error("--spm-model and --units go together")
    tokenizer = Tokenizer(args.spm_model, args.units) if args.units else None
    done, skipped = convert(args.manifest, args.out, landmarks=Landmarks(model_path(args.model_cache)),
                            tokenizer=tokenizer, register=args.register,
                            min_coverage=args.min_coverage, max_frames=args.max_frames,
                            shard=args.shard)
    print(f"{done} clips written to {args.out}, {skipped} skipped")
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
