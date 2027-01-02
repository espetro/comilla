# /// script
# requires-python = "==3.12.*"
# dependencies = ["sentencepiece", "numpy>=2,<3"]
# ///
"""Build an auto_avsr tree from clips that passed transcript validation.

    uv run tools/vsr_data/stt_tree.py OUT_PREFIX --lang LANG \
        CLIP_DIR=VERDICTS.jsonl [CLIP_DIR=VERDICTS.jsonl ...] \
        [--test-share F] [--val-share F]

Each ``CLIP_DIR`` is a ``crop_video.py``/``harvest_ml`` output directory
(``manifest.jsonl`` plus ``<dataset>/<dataset>_video|_text/``) and
``VERDICTS.jsonl`` is an ``asr_validate.py``-style verdict file with one
``{"clip_id", "verdict", ...}`` row per scored clip. Only rows whose verdict is
``pass`` and whose manifest ``language`` equals ``--lang`` enter the snapshot;
clips with ``flag``/``reject``/no verdict stay out, as do rows without
``crop_path``.

Writes ``OUT_PREFIX-snapshot`` (hardlinks, copies across volumes),
``-export``, ``-spm`` and ``-tree``, then verifies the tree with
``to_auto_avsr.py verify``. Split assignment is ``dataset_manifest.py``'s
speaker-held-out scheme; ``--test-share``/``--val-share`` override the default
0.10/0.05 draw bands when a language's speaker pool would otherwise land an
empty or trivial val split.
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crop_video import dataset_name  # noqa: E402

TOOLS = Path(__file__).resolve().parent


def rows_of(path: Path) -> list[dict]:
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").split("\n") if line.strip()]


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        shutil.copy2(src, dst)  # the snapshot lives on another volume


def snapshot(prefix: Path, lang: str, pairs: list[tuple[Path, Path]]) -> Path:
    snap = Path(f"{prefix}-snapshot")
    for number, (clip_dir, verdicts) in enumerate(pairs):
        passed = {row["clip_id"] for row in rows_of(verdicts)
                  if row.get("verdict") == "pass"}
        batch = snap / f"batch{number}"
        batch.mkdir(parents=True)
        kept = []
        for row in rows_of(clip_dir / "manifest.jsonl"):
            if (row["clip_id"] not in passed or row.get("language") != lang
                    or not row.get("crop_path")):
                continue
            name = dataset_name(row["provenance_id"])
            crop = clip_dir / row["crop_path"]
            text = clip_dir / name / f"{name}_text" / f"{row['clip_id']}.txt"
            if not crop.is_file() or not text.is_file():
                continue
            audio = next((crop.with_suffix(suffix) for suffix in (".flac", ".wav")
                          if crop.with_suffix(suffix).is_file()), None)
            for source in (crop, audio, text):
                if source is not None and source.is_file():
                    link(source, batch / source.relative_to(clip_dir))
            kept.append(row)
        (batch / "manifest.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept),
            encoding="utf-8")
        print(f"{clip_dir}: {len(kept)} passed clips", flush=True)
    return snap


def tool(script: str, *args: str) -> None:
    subprocess.run([sys.executable, str(TOOLS / script), *args], check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_prefix", type=Path)
    parser.add_argument("--lang", required=True)
    parser.add_argument("pairs", nargs="+", metavar="CLIP_DIR=VERDICTS.jsonl",
                        help="crop dir and its STT verdict file; repeatable")
    parser.add_argument("--test-share", type=float, default=0.10)
    parser.add_argument("--val-share", type=float, default=0.05)
    args = parser.parse_args(argv)

    prefix = args.out_prefix
    snap = Path(f"{prefix}-snapshot")
    export, spm, tree = (Path(f"{prefix}-{name}")
                         for name in ("export", "spm", "tree"))
    for path in (snap, export, spm, tree):
        if path.exists():
            raise SystemExit(f"refusing to overwrite {path}")

    pairs = []
    for pair in args.pairs:
        clip_dir, _, verdicts = pair.partition("=")
        if not verdicts:
            parser.error(f"expected CLIP_DIR=VERDICTS.jsonl, got {pair!r}")
        pairs.append((Path(clip_dir), Path(verdicts)))

    snapshot(prefix, args.lang, pairs)

    splits = snap / "dataset-manifest.json"
    tool("dataset_manifest.py", str(snap), "--out", str(splits),
         "--test-share", str(args.test_share), "--val-share", str(args.val_share))
    batches = [arg for manifest in sorted(snap.glob("*/manifest.jsonl"))
               if manifest.stat().st_size
               for arg in ("--batch", str(manifest.parent))]
    tool("kaggle_export.py", *batches, "--splits", str(splits),
         "--export-dir", str(export), "--spm-dir", str(spm))
    tool("to_auto_avsr.py", "convert", str(export), str(tree))
    for name in ("unigram5000.model", "unigram5000_units.txt"):
        shutil.copy2(spm / name, tree / "labels" / name)
    tool("to_auto_avsr.py", "verify", str(tree))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
