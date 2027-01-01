# /// script
# requires-python = ">=3.11"
# dependencies = ["mediapipe==1.5.0", "numpy>=2,<3"]
# ///
"""Run bounded, resumable archive.org fetch -> face-size gate -> crop waves.

    uv run tools/vsr_data/archive_wave.py CANDIDATES WORK_DIR DATA_ROOT BATCH \
        --max-items 60 --chunk 10 --windows-per-item 4

Mirrors bulk_wave.py for the archive.org path: archive_fetch.py does the
network work (metadata, SubRip cues, whole-source downloads), this runner crops a
chunk straight from those sources before deleting them, and every long-running
invocation should be a coordinate job. The runner returns 75 without fetching
when DATA_ROOT has under --min-free-gib. A source shared by several rows is
deleted only once every one of them is accepted, gated or skipped, and rows left
by an interrupted run are cropped before anything new is downloaded.

Two archive-specific steps sit between fetch and crop:

- staging register: the gov.* register row is still `candidate`, so
  crop_video.py refuses its manifest. This runner writes a copy of the real
  register into WORK_DIR with that one row marked `accepted (staging)` and
  passes it via crop_video.py --register. docs/provenance-register.md itself
  is never touched; staging crops cannot enter dataset v4, whose manifest
  build reads the real register.
- face-size pre-filter: hearings are mostly wide shots. Before cropping, a
  few frames per section go through the same MediaPipe landmarker crop_video
  uses; the eye-line length relative to frame width is the witness-closeup
  signal. --min-eye-frac 0 disables the gate but still logs the metric to
  WORK_DIR/prefilter_report.jsonl for calibration. Cut sections that fail stay
  on disk; whole sources are released (both are regenerable).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REGISTER = REPO / "docs" / "provenance-register.md"
GOV_ROW = "Internet Archive gov.us film collections"
STAGING_STATUS = "accepted (staging — legal read pending; not for dataset v4)"
PREFILTER_SAMPLES = 6


def load_crop_video():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import crop_video  # noqa: PLC0415 - heavy import stays inside the wave job
    return crop_video


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n")
            if line.strip()] if path.exists() else []


def free_gib(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / (1024 ** 3)


def require_space(path: Path, minimum: float) -> None:
    available = free_gib(path)
    if available < minimum:
        raise RuntimeError(f"disk pause: {available:.2f} GiB free at {path}, need {minimum:.2f}")


def staging_register(work: Path) -> Path:
    """A register copy with only the gov.* row promoted, for staging crops."""
    out = work / "staging-register.md"
    if out.exists():
        return out
    lines = REGISTER.read_text(encoding="utf-8").splitlines(keepends=True)
    inside, column = False, None
    changed = False
    for index, line in enumerate(lines):
        if line.startswith("## "):
            inside, column = line.startswith("## Corpora"), None
        elif inside and line.startswith("|"):
            cells = [c.strip().strip("*").strip() for c in line.strip().strip("|").split("|")]
            if "Status" in cells:
                column = cells.index("Status")
            elif column is not None and cells and cells[0] == GOV_ROW:
                raw = line.strip().strip("|").split("|")
                raw[column] = f" {STAGING_STATUS} "
                lines[index] = "|" + "|".join(raw) + "|\n"
                changed = True
    if not changed:
        raise SystemExit(f"no Corpora row named {GOV_ROW!r} in {REGISTER}")
    out.write_text("".join(lines), encoding="utf-8")
    return out


def run(command: list[str]) -> None:
    print("archive-wave command: " + json.dumps(command), file=sys.stderr, flush=True)
    subprocess.run(command, cwd=REPO, check=False)


def sample_span(path: Path, span: tuple[float, float], samples: int) -> list:
    """BGR frames spread over one span of a whole source, decoded as the crop will."""
    crop_video = load_crop_video()
    count = max(1, int((span[1] - span[0]) * 25))
    wanted = {int(count * (index + 0.5) / samples) for index in range(samples)}
    return [frame for index, (_, frame) in enumerate(crop_video.frames(path, span))
            if index in wanted]


def sample_file(path: Path, samples: int) -> list | str:
    """BGR frames spread over a whole cut section, or why it cannot be read."""
    import cv2  # noqa: PLC0415 - heavy import stays inside the wave job

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return "cannot open video"
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not fps or not count:
            return "no frame rate or count"
        duration = count / fps
        frames = []
        for index in range(samples):
            stamp = duration * (index + 0.5) / samples
            capture.set(cv2.CAP_PROP_POS_MSEC, stamp * 1000)
            ok, frame = capture.read()
            if ok:
                frames.append(frame)
    finally:
        capture.release()
    return frames


def face_metrics(path: Path, landmarks, samples: int = PREFILTER_SAMPLES,
                 span: tuple[float, float] | None = None) -> dict:
    """Eye-line length / frame width on a few sampled frames, plus face hits."""
    import cv2  # noqa: PLC0415 - heavy import stays inside the wave job
    import numpy as np  # noqa: PLC0415

    if span is None:
        frames = sample_file(path, samples)
        if isinstance(frames, str):
            return {"error": frames}
    else:
        try:
            frames = sample_span(path, span, samples)
        except load_crop_video().Skip as reason:
            return {"error": str(reason)}
    fracs = []
    for frame in frames:
        anchors = landmarks(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if anchors is None:
            fracs.append(0.0)
            continue
        eye = float(np.linalg.norm(anchors[1] - anchors[0]))
        fracs.append(eye / frame.shape[1])
    if not fracs:
        return {"error": "no frames decoded"}
    return {"eye_frac_max": round(max(fracs), 4),
            "eye_frac_median": round(sorted(fracs)[len(fracs) // 2], 4),
            "faces": sum(1 for f in fracs if f > 0), "samples": len(fracs)}


def prefilter_pending(work: Path, data_root: Path, batch: str,
                      min_free: float, min_eye_frac: float) -> tuple[Path | None, int]:
    """Write crop-pending.jsonl from uncropped manifest rows, gated by face size.

    Returns (pending_path, number of rows excluded by the face-size gate).
    """
    out = data_root / batch
    accepted = {row["clip_id"] for row in jsonl(out / "manifest.jsonl")}
    gated = {row["clip_id"] for row in jsonl(work / "prefilter-skipped.jsonl")}
    pending = []
    for row in jsonl(work / "manifest.jsonl"):
        source = work / row["video_path"]
        if (source.is_file() and row["clip_id"] not in accepted
                and row["clip_id"] not in gated):
            pending.append(row)
    if not pending:
        return None, 0
    require_space(data_root, min_free)

    skipped_path = work / "prefilter-skipped.jsonl"
    report_path = work / "prefilter_report.jsonl"
    seen_skips = {row["clip_id"] for row in jsonl(skipped_path)}
    seen_reports = {row["clip_id"] for row in jsonl(report_path)}
    keep, dropped = [], 0
    crop_video = load_crop_video()
    landmarks = crop_video.Landmarks(crop_video.model_path(
        Path.home() / ".cache" / "comilla"))
    with skipped_path.open("a", encoding="utf-8") as skips, \
            report_path.open("a", encoding="utf-8") as reports:
        for row in pending:
            source = work / row["video_path"]
            metrics = face_metrics(source, landmarks, span=crop_video.section_span(row))
            passed = "error" not in metrics and (
                min_eye_frac <= 0 or
                (metrics["faces"] * 2 >= metrics["samples"]
                 and metrics["eye_frac_max"] >= min_eye_frac))
            if row["clip_id"] not in seen_reports:
                reports.write(json.dumps({"clip_id": row["clip_id"],
                                          "min_eye_frac": min_eye_frac,
                                          "passed": passed, **metrics},
                                         ensure_ascii=False) + "\n")
                reports.flush()
            if passed:
                keep.append(row)
            elif row["clip_id"] not in seen_skips:
                skips.write(json.dumps({"clip_id": row["clip_id"],
                                        "video_path": row["video_path"],
                                        "reason": f"face-size gate ({metrics})"},
                                       ensure_ascii=False) + "\n")
                skips.flush()
                dropped += 1
    if not keep:
        return None, dropped
    pending_path = work / "crop-pending.jsonl"
    tmp = pending_path.with_name(f".crop-pending.{os.getpid()}.tmp")
    tmp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in keep),
                   encoding="utf-8")
    tmp.replace(pending_path)
    return pending_path, dropped


def crop_pending(work: Path, data_root: Path, batch: str, min_free: float,
                 register: Path) -> int:
    """Crop source sections still on disk, then remove only those sections."""
    pending_path = work / "crop-pending.jsonl"
    if not pending_path.is_file():
        return 0
    out = data_root / batch
    accepted = {row["clip_id"] for row in jsonl(out / "manifest.jsonl")}
    pending = [row for row in jsonl(pending_path) if row["clip_id"] not in accepted]
    if not pending:
        return 0
    require_space(data_root, min_free)
    tmp = pending_path.with_name(f".crop-pending.{os.getpid()}.tmp")
    tmp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pending),
                   encoding="utf-8")
    tmp.replace(pending_path)
    command = ["uv", "run", "tools/vsr_data/crop_video.py", str(pending_path), str(out),
               "--register", str(register)]
    print("archive-wave command: " + json.dumps(command), file=sys.stderr, flush=True)
    done = subprocess.run(command, cwd=REPO, check=False)
    # crop_video.py also exits 1 when it has never accepted a clip. If it skipped
    # every row, that is a result; retaining them would wedge each later run.
    skipped = {row["clip_id"] for row in jsonl(out / "skipped.jsonl")}
    all_skipped = done.returncode == 1 and all(row["clip_id"] in skipped for row in pending)
    if done.returncode and not all_skipped:
        print(f"archive-wave: crop failed ({done.returncode}); retaining {len(pending)} sections",
              file=sys.stderr, flush=True)
        return done.returncode
    # Never remove anything except a section explicitly named by this work
    # ledger. Do not follow arbitrary video_path values outside the work dir.
    video_dir = (work / "videos").resolve()
    for row in pending:
        source = (work / row["video_path"]).resolve()
        if source.is_file() and source.parent == video_dir:
            source.unlink()
    return 0


def release_sources(work: Path, data_root: Path, batch: str) -> None:
    """Delete each whole source whose rows are all accepted, gated or skipped."""
    out = data_root / batch
    settled = {row["clip_id"] for ledger in (out / "manifest.jsonl", out / "skipped.jsonl",
                                             work / "prefilter-skipped.jsonl")
               for row in jsonl(ledger)}
    download_dir = (work / "downloads").resolve()
    needed: dict[Path, bool] = {}
    for row in jsonl(work / "manifest.jsonl"):
        source = (work / row["video_path"]).resolve()
        if source.parent == download_dir:
            needed[source] = needed.get(source, False) or row["clip_id"] not in settled
    for source, still_needed in needed.items():
        if not still_needed:
            source.unlink(missing_ok=True)


def crop_chunk(args: argparse.Namespace, register: Path) -> int:
    """Gate and crop every uncropped row on disk, then release finished sources."""
    pending_path, dropped = prefilter_pending(
        args.work, args.data_root, args.batch, args.min_free_gib, args.min_eye_frac)
    if pending_path is not None:
        cropped = crop_pending(args.work, args.data_root, args.batch,
                               args.min_free_gib, register)
        if cropped:
            return cropped
    if dropped:
        print(f"archive-wave: face-size gate dropped {dropped} sections",
              file=sys.stderr, flush=True)
    release_sources(args.work, args.data_root, args.batch)
    return 0


def wave(args: argparse.Namespace) -> int:
    try:
        require_space(args.data_root, args.min_free_gib)
        register = staging_register(args.work)
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        return 75
    # Leftovers first, so an interrupted run never stacks two chunks of sources.
    leftover = crop_chunk(args, register)
    if leftover:
        return leftover
    for offset in range(0, args.max_items, args.chunk):
        try:
            require_space(args.data_root, args.min_free_gib)
        except RuntimeError as error:
            print(str(error), file=sys.stderr)
            return 75
        count = min(args.chunk, args.max_items - offset)
        command = ["uv", "run", "tools/vsr_data/archive_fetch.py",
                   str(args.candidates), str(args.work), "--resume",
                   "--max-items", str(count), "--windows-per-item",
                   str(args.windows_per_item), "--sleep",
                   str(args.sleep[0]), str(args.sleep[1]),
                   "--min-free-gib", str(args.min_free_gib)]
        print("archive-wave command: " + json.dumps(command), file=sys.stderr, flush=True)
        result = subprocess.run(command, cwd=REPO, check=False)
        # A fetch can return 1 after a complete chunk of failed items; earlier
        # rows may still have produced sections, so crop them first.
        cropped = crop_chunk(args, register)
        if cropped:
            return cropped
        if result.returncode:
            return result.returncode
        print(f"archive-wave: completed chunk {offset // args.chunk + 1} ({count} new candidates)",
              file=sys.stderr, flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("batch")
    parser.add_argument("--max-items", type=int, default=60)
    parser.add_argument("--chunk", type=int, default=10)
    parser.add_argument("--windows-per-item", type=int, default=4)
    parser.add_argument("--sleep", type=float, nargs=2, default=[0.5, 1.5],
                        metavar=("MIN", "MAX"), help="jittered sleep range between items")
    parser.add_argument("--min-free-gib", type=float, default=5.0)
    parser.add_argument("--min-eye-frac", type=float, default=0.0,
                        help="minimum eye-line/frame-width ratio to keep a section; "
                             "0 keeps everything but still logs the metric")
    args = parser.parse_args(argv)
    if args.max_items <= 0 or args.chunk <= 0 or args.windows_per_item <= 0:
        parser.error("item, chunk and window counts must be positive")
    if args.sleep[0] < 0 or args.sleep[1] < args.sleep[0]:
        parser.error("sleep needs 0 <= MIN <= MAX")
    args.work = args.work.resolve()
    args.data_root = args.data_root.resolve()
    try:
        return wave(args)
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        return 75
    except subprocess.CalledProcessError as error:
        return error.returncode


if __name__ == "__main__":
    raise SystemExit(main())
