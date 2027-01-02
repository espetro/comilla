"""auto_avsr training-tree contract, reimplemented from the pinned upstream.

Upstream: ``mpc001/auto_avsr`` at ``182b62837773ab01052d4ac21ef1d2203ea7d267``
(Apache-2.0). Every rule below is taken from that tree, not from memory:

* Label row schema, ``datamodule/av_dataset.py:56``::

      dataset_name, rel_path, input_length, token_id = path_count_label.split(",")

  Exactly four comma-separated fields, no quoting. ``token_id`` is a
  space-separated list of integers. A fifth comma breaks the loader, so a
  quoted token field is a hard error upstream; this module accepts and
  strips quotes from our own export, and rejects anything else.

* Media path resolution, ``datamodule/av_dataset.py:62``::

      path = os.path.join(self.root_dir, dataset_name, rel_path)

  ``rel_path`` is relative to ``<root>/<dataset>/`` and, in upstream's own
  preparation output, carries the video directory name
  (``preparation/preprocess_lrs2lrs3.py:118`` writes
  ``<root>/<dataset>/<dataset>_video_seg16s/``).

* Label file location and name. ``datamodule/data_module.py`` resolves
  ``os.path.join(root_dir, "labels", args.train_file)`` and upstream writes
  ``<dataset>_<subset>_transcript_lengths_seg16s.csv``
  (``preparation/merge.py:65``, ``preparation/preprocess_lrs2lrs3.py:108``).

* Stored crop size versus load-time crop size. Upstream stores 96x96 mouth
  patches (``preparation/detectors/mediapipe/video_process.py:59-60``,
  ``crop_width=96``, ``crop_height=96``) and crops to 88x88 when it reads
  them (``datamodule/transforms.py:94`` ``RandomCrop(88)`` for train,
  ``datamodule/transforms.py:102`` ``CenterCrop(88)`` for val and test).
  Our export already stores 96x96, so no resize or padding is needed: the
  centre 88x88 of our frame is exactly upstream's val/test crop.

* Segment length. ``seg16s`` names a 16 s segment; upstream cuts at
  ``seg_vid_len = seg_duration * 25`` frames
  (``preparation/preprocess_lrs2lrs3.py:101``), that is 400 frames at
  25 fps. Upstream can split a long take because LRS transcripts carry word
  timings. Our export has no word timings, so the converter refuses clips
  longer than one segment instead of mislabelling them.

* Audio sibling. The SSL path (``ops/vsr_train/ssl_prepare.py`` and
  ``ssl_raven.PairDataset``) reads ``load_audio(path)``, which opens
  a same-stem audio file beside the mp4. Canonical new batches use 16 kHz mono
  FLAC (``.flac``); legacy batches use PCM wav. The converter carries either
  sibling into ``<dataset>_video_seg16s/`` when the batch produced one; clips
  whose source had no audio stream convert without it. The training driver
  patches upstream's loader to prefer FLAC and fall back to wav.

Stdlib only, on purpose: the converter has to run in the same place as
``tools/vsr_data/crop_video.py`` without pulling torch into the data tools.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

# --- upstream constants --------------------------------------------------------------------

UPSTREAM_REPO = "https://github.com/mpc001/auto_avsr.git"
UPSTREAM_PIN = "182b62837773ab01052d4ac21ef1d2203ea7d267"

SEG_SECONDS = 16
FPS = 25
MAX_SEGMENT_FRAMES = SEG_SECONDS * FPS  # 400, upstream's seg_vid_len
STORED_CROP_HW = (96, 96)  # what upstream stores and what we store
LOAD_CROP_HW = (88, 88)  # what upstream crops to at read time

VIDEO_DIR_SUFFIX = f"_video_seg{SEG_SECONDS}s"
TEXT_DIR_SUFFIX = f"_text_seg{SEG_SECONDS}s"
LABEL_SUFFIX = f"_transcript_lengths_seg{SEG_SECONDS}s.csv"

# Upstream's train-time batch budget, from train.py --max-frames.
DEFAULT_MAX_FRAMES = 1600
# Upstream's train-time bucket count, from data_module.py train_num_buckets.
DEFAULT_NUM_BUCKETS = 50


def label_name(dataset: str, split: str) -> str:
    """``<dataset>_<split>_transcript_lengths_seg16s.csv``, upstream naming."""
    return f"{dataset}_{split}{LABEL_SUFFIX}"


def video_dirname(dataset: str) -> str:
    return f"{dataset}{VIDEO_DIR_SUFFIX}"


def text_dirname(dataset: str) -> str:
    return f"{dataset}{TEXT_DIR_SUFFIX}"


# --- label rows ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LabelRow:
    dataset: str
    rel_path: str
    input_length: int
    token_ids: tuple[int, ...]

    def to_line(self) -> str:
        """The upstream line format: four comma-separated fields, no quoting."""
        ids = " ".join(str(token) for token in self.token_ids)
        return f"{self.dataset},{self.rel_path},{self.input_length},{ids}"


class LabelError(ValueError):
    """The row does not satisfy upstream's four-field schema."""


def parse_label_row(line: str) -> LabelRow:
    """Parse one label line the way ``datamodule/av_dataset.py:56`` does.

    Upstream splits on every comma and unpacks into four names, so a row
    with more or fewer commas is a hard error there. We keep that strict:
    the only leniency is stripping a pair of double quotes around the token
    field, because our own export history used to write one.
    """
    fields = line.split(",")
    if len(fields) != 4:
        raise LabelError(
            f"expected 4 comma-separated fields, found {len(fields)}: {line!r}"
        )
    dataset, rel_path, input_length, token_field = (part.strip() for part in fields)
    if not dataset or not rel_path:
        raise LabelError(f"empty dataset or rel_path: {line!r}")
    if token_field.startswith('"') and token_field.endswith('"') and len(token_field) >= 2:
        token_field = token_field[1:-1].strip()
    if token_field and ("," in token_field or '"' in token_field):
        raise LabelError(f"token field must not contain a comma or quote: {line!r}")
    try:
        frames = int(input_length)
    except ValueError as error:
        raise LabelError(f"input_length is not an integer: {line!r}") from error
    if frames <= 0:
        raise LabelError(f"input_length must be positive: {line!r}")
    tokens: list[int] = []
    for part in token_field.split():
        try:
            tokens.append(int(part))
        except ValueError as error:
            raise LabelError(f"token id is not an integer: {part!r}") from error
    return LabelRow(dataset, rel_path, frames, tuple(tokens))


def read_label_file(path: os.PathLike | str) -> list[LabelRow]:
    """Read a label CSV. Blank lines are skipped; a malformed row raises."""
    rows: list[LabelRow] = []
    for number, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        try:
            rows.append(parse_label_row(line))
        except LabelError as error:
            raise LabelError(f"{path}:{number}: {error}") from error
    return rows


# --- the converter -------------------------------------------------------------------------

@dataclass
class ConvertReport:
    """What the converter did, and what it refused to do."""

    clips: int = 0
    label_files: dict[str, int] = field(default_factory=dict)
    media: list[str] = field(default_factory=list)
    text: list[str] = field(default_factory=list)
    audio: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _ffprobe_frame_count(path: Path) -> tuple[int, int, int] | None:
    """(frames, width, height) for an mp4, or None when ffprobe is absent."""
    if not shutil.which("ffprobe"):
        return None
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-count_frames", "-show_entries", "stream=nb_read_frames,width,height",
        "-of", "json", str(path),
    ]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    try:
        stream = json.loads(done.stdout)["streams"][0]
        frames = int(stream["nb_read_frames"])
        width = int(stream["width"])
        height = int(stream["height"])
    except (ValueError, KeyError, IndexError, TypeError):
        return None
    return frames, width, height


def convert_export(
    export_dir: os.PathLike | str,
    out_root: os.PathLike | str,
    *,
    copy: bool = True,
    max_frames: int = MAX_SEGMENT_FRAMES,
    check_frames: bool = True,
) -> ConvertReport:
    """Convert a ``tools/vsr_data`` export bundle into an auto_avsr tree.

    ``export_dir`` is the ``OUT_DIR`` that ``tools/vsr_data/crop_video.py``
    writes: ``<dataset>/<dataset>_video/<clip>.mp4``,
    ``<dataset>/<dataset>_text/<clip>.txt`` and ``labels/<split>.csv``.

    ``out_root`` is the tree upstream's ``train.py`` reads, with
    ``--root-dir`` pointing at it::

        <out_root>/
          labels/<dataset>_<split>_transcript_lengths_seg16s.csv
          <dataset>/<dataset>_video_seg16s/<clip>.mp4
          <dataset>/<dataset>_video_seg16s/<clip>.flac  when the export has canonical audio
          <dataset>/<dataset>_video_seg16s/<clip>.wav   for a legacy export
          <dataset>/<dataset>_text_seg16s/<clip>.txt

    Nothing is downloaded and nothing is trained here. Clips longer than one
    16 s segment are refused, because the transcript cannot be split
    without word timings.
    """
    export_dir = Path(export_dir)
    out_root = Path(out_root)
    report = ConvertReport()

    label_dir = export_dir / "labels"
    if not label_dir.is_dir():
        report.errors.append(f"no labels directory in {export_dir}")
        return report

    per_split: dict[tuple[str, str], list[LabelRow]] = {}
    for label_path in sorted(label_dir.glob("*.csv")):
        split = label_path.stem
        try:
            rows = read_label_file(label_path)
        except LabelError as error:
            report.errors.append(str(error))
            continue
        for row in rows:
            key = (row.dataset, split)
            per_split.setdefault(key, []).append(row)

    for (dataset, split), rows in sorted(per_split.items()):
        video_dir = out_root / dataset / video_dirname(dataset)
        text_dir = out_root / dataset / text_dirname(dataset)
        video_dir.mkdir(parents=True, exist_ok=True)
        text_dir.mkdir(parents=True, exist_ok=True)
        written: list[LabelRow] = []
        for row in rows:
            source_rel = Path(row.rel_path)
            expected_prefix = f"{dataset}_video/"
            if not row.rel_path.startswith(expected_prefix):
                report.errors.append(
                    f"{dataset}/{split}: rel_path {row.rel_path!r} is not under "
                    f"{expected_prefix!r}; the export layout changed"
                )
                continue
            source_media = export_dir / dataset / source_rel
            if not source_media.is_file():
                report.errors.append(f"{dataset}/{split}: missing media {source_media}")
                continue
            if row.input_length > max_frames:
                report.errors.append(
                    f"{dataset}/{split}: {source_rel.name} has {row.input_length} frames, "
                    f"more than one {SEG_SECONDS} s segment ({max_frames} frames); "
                    "split it upstream, the transcript has no word timings"
                )
                continue
            target_rel = f"{video_dirname(dataset)}/{source_rel.name}"
            target_media = out_root / dataset / target_rel
            # The check runs on the source, so a refused clip leaves nothing behind.
            if check_frames:
                probed = _ffprobe_frame_count(source_media)
                if probed is not None:
                    frames, width, height = probed
                    if frames != row.input_length:
                        report.errors.append(
                            f"{dataset}/{split}: {target_rel} holds {frames} frames but the "
                            f"label says {row.input_length}"
                        )
                        continue
                    if (width, height) != STORED_CROP_HW:
                        report.errors.append(
                            f"{dataset}/{split}: {target_rel} is {width}x{height}, "
                            f"expected {STORED_CROP_HW[0]}x{STORED_CROP_HW[1]}"
                        )
                        continue
            if copy:
                shutil.copy2(source_media, target_media)
            else:
                target_media.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(source_media), str(target_media))
            report.media.append(str(target_media))

            source_audio = next((source_media.with_suffix(suffix) for suffix in (".flac", ".wav")
                                 if source_media.with_suffix(suffix).is_file()), None)
            if source_audio is not None:
                target_audio = target_media.with_suffix(source_audio.suffix)
                if copy:
                    shutil.copy2(source_audio, target_audio)
                else:
                    target_audio.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(source_audio), str(target_audio))
                report.audio.append(str(target_audio))

            source_text = export_dir / dataset / f"{dataset}_text" / f"{source_rel.stem}.txt"
            if source_text.is_file():
                target_text = text_dir / source_text.name
                if copy:
                    shutil.copy2(source_text, target_text)
                else:
                    shutil.move(str(source_text), str(target_text))
                report.text.append(str(target_text))

            written.append(
                LabelRow(dataset, target_rel, row.input_length, row.token_ids)
            )

        if not written:
            continue
        target_label = out_root / "labels" / label_name(dataset, split)
        target_label.parent.mkdir(parents=True, exist_ok=True)
        # Upstream writes raw comma-separated lines with no header and no
        # trailing blank line (preparation/merge.py:71).
        target_label.write_text(
            "\n".join(row.to_line() for row in written) + "\n", encoding="utf-8"
        )
        report.clips += len(written)
        report.label_files[str(target_label)] = len(written)

    return report


# --- verification --------------------------------------------------------------------------

@dataclass
class TreeProblem:
    label_file: str
    row: str
    reason: str


@dataclass
class TreeReport:
    rows: int = 0
    problems: list[TreeProblem] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def verify_tree(
    root: os.PathLike | str,
    *,
    label_file: str | None = None,
    max_frames: int = MAX_SEGMENT_FRAMES,
) -> TreeReport:
    """Check a tree against upstream's reading rules. Nothing is downloaded."""
    root = Path(root)
    report = TreeReport()
    labels_dir = root / "labels"
    if not labels_dir.is_dir():
        report.problems.append(TreeProblem(str(labels_dir), "", "no labels directory"))
        return report
    if label_file is None:
        candidates = sorted(labels_dir.glob(f"*{LABEL_SUFFIX}"))
        if not candidates:
            candidates = sorted(labels_dir.glob("*.csv"))
        if not candidates:
            report.problems.append(TreeProblem(str(labels_dir), "", "no label file"))
            return report
        label_files = candidates
    else:
        label_files = [labels_dir / label_file]
    for path in label_files:
        if not path.is_file():
            report.problems.append(TreeProblem(str(path), "", "label file missing"))
            continue
        try:
            rows = read_label_file(path)
        except LabelError as error:
            report.problems.append(TreeProblem(str(path), "", str(error)))
            continue
        for row in rows:
            report.rows += 1
            media = root / row.dataset / row.rel_path
            if not media.is_file():
                report.problems.append(
                    TreeProblem(str(path), row.to_line(), f"missing media {media}")
                )
            if row.input_length > max_frames:
                report.problems.append(
                    TreeProblem(
                        str(path), row.to_line(),
                        f"{row.input_length} frames is more than one {SEG_SECONDS} s segment",
                    )
                )
            if not row.rel_path.startswith(f"{row.dataset}{VIDEO_DIR_SUFFIX}/"):
                report.problems.append(
                    TreeProblem(
                        str(path), row.to_line(),
                        f"rel_path is not under {row.dataset}{VIDEO_DIR_SUFFIX}/",
                    )
                )
    return report
