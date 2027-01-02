# /// script
# requires-python = "==3.12.*"
# dependencies = []
# ///
"""Convert a ``tools/vsr_data`` export bundle into an auto_avsr training tree.

    uv run tools/vsr_data/to_auto_avsr.py convert EXPORT_DIR OUT_ROOT
    uv run tools/vsr_data/to_auto_avsr.py verify ROOT [--label-file NAME]

``EXPORT_DIR`` is the ``OUT_DIR`` that ``crop_video.py`` writes:

    <EXPORT_DIR>/<dataset>/<dataset>_video/<clip>.mp4
    <EXPORT_DIR>/<dataset>/<dataset>_text/<clip>.txt
    <EXPORT_DIR>/labels/<split>.csv

``OUT_ROOT`` is the tree upstream's ``train.py`` reads with ``--root-dir``:

    <OUT_ROOT>/labels/<dataset>_<split>_transcript_lengths_seg16s.csv
    <OUT_ROOT>/<dataset>/<dataset>_video_seg16s/<clip>.mp4
    <OUT_ROOT>/<dataset>/<dataset>_video_seg16s/<clip>.flac  when the export has canonical audio
    <OUT_ROOT>/<dataset>/<dataset>_video_seg16s/<clip>.wav   for a legacy export
    <OUT_ROOT>/<dataset>/<dataset>_text_seg16s/<clip>.txt

Field mapping (upstream pin ``182b62837773ab01052d4ac21ef1d2203ea7d267``):

| auto_avsr field | source | upstream citation |
|---|---|---|
| ``dataset`` | the export's dataset directory name | ``datamodule/av_dataset.py:56`` |
| ``rel_path`` | ``<dataset>_video/<clip>.mp4`` becomes ``<dataset>_video_seg16s/<clip>.mp4`` | ``datamodule/av_dataset.py:62`` joins ``root_dir, dataset_name, rel_path``; ``preparation/preprocess_lrs2lrs3.py:118`` writes the ``_video_seg16s`` directory |
| ``input_length`` | the export's frame count, unchanged | ``datamodule/av_dataset.py:56`` parses it as the frame count |
| ``token_id_str`` | the export's space-separated token ids, unchanged | ``datamodule/av_dataset.py:56`` splits the field on whitespace |

Stored frames stay 96x96 because that is what upstream stores
(``preparation/detectors/mediapipe/video_process.py:59-60``); upstream crops to 88x88 when
it reads them (``datamodule/transforms.py:94`` for train, ``datamodule/transforms.py:102``
for val and test). Nothing is resized or padded here.

Clips longer than one 16 s segment (400 frames at 25 fps, upstream's ``seg_vid_len``)
are refused: upstream can split a long take because LRS transcripts carry word timings and
ours do not.

Exit codes: 0 the tree is valid, 1 the conversion or the check found problems.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import auto_avsr as aa


def _convert(args: argparse.Namespace) -> int:
    report = aa.convert_export(
        args.export_dir,
        args.out_root,
        copy=not args.move,
        check_frames=not args.no_check_frames,
    )
    print(
        json.dumps(
            {
                "clips": report.clips,
                "label_files": report.label_files,
                "media": len(report.media),
                "text": len(report.text),
                "audio": len(report.audio),
                "errors": report.errors,
            },
            indent=2,
        )
    )
    if report.errors:
        print(f"refused {len(report.errors)} row(s)", file=sys.stderr)
        return 1
    return 0


def _verify(args: argparse.Namespace) -> int:
    report = aa.verify_tree(args.root, label_file=args.label_file)
    print(
        json.dumps(
            {
                "rows": report.rows,
                "problems": [problem.__dict__ for problem in report.problems],
            },
            indent=2,
        )
    )
    return 0 if report.ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    convert = sub.add_parser("convert", help="convert an export bundle into an auto_avsr tree")
    convert.add_argument("export_dir", type=Path)
    convert.add_argument("out_root", type=Path)
    convert.add_argument("--move", action="store_true", help="move media instead of copying it")
    convert.add_argument(
        "--no-check-frames",
        action="store_true",
        help="skip the ffprobe frame-count and crop-size check",
    )
    convert.set_defaults(func=_convert)

    verify = sub.add_parser("verify", help="check a tree against upstream's reading rules")
    verify.add_argument("root", type=Path)
    verify.add_argument("--label-file", default=None, help="label file name under <root>/labels")
    verify.set_defaults(func=_verify)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
