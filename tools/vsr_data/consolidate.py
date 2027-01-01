# /// script
# requires-python = ">=3.11"
# dependencies = ["sentencepiece", "numpy>=2,<3"]
# ///
"""Consolidate every accepted crop batch into one trimmed, validated auto_avsr tree.

    python3 tools/vsr_data/consolidate.py DATA_ROOT OUT_PREFIX \\
        --captions WORK_DIR [WORK_DIR...]
        [--extend TREE] [--exclude-batch NAME...]

Writes OUT_PREFIX-snapshot (hardlinked copy of the batches, trimmed), -export, -spm
and -autoavsr. The live batches are only read: every trim replaces a file in the
snapshot, which breaks the hardlink. A clip that fails validation or whose caption
window cannot be verified is left out and listed, never repaired.

--extend updates an existing tree in place instead of building -export, -spm and
-autoavsr: it keeps the tree's SentencePiece model and units, so token ids stay
comparable, and pieces the units never saw become <unk>. A tree on another volume
than OUT_PREFIX gets copies instead of hardlinks. --exclude-batch leaves
out batches a fetch job is still writing.
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset_manifest  # noqa: E402
import trim_overhang as trim  # noqa: E402
from auto_avsr import MAX_SEGMENT_FRAMES  # noqa: E402
from crop_video import existing_audio_path, media_duration, normalise  # noqa: E402

TOOLS = Path(__file__).resolve().parent
FPS = 25


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n")
            if line.strip()]


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        shutil.copy2(src, dst)  # the batch lives on another volume than the snapshot


def audio_seconds(path: Path) -> float | None:
    """Duration of canonical 16 kHz mono FLAC or legacy PCM wav, else None."""
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=codec_name,sample_rate,channels",
         "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    if probe.stdout.strip() not in ("flac,16000,1", "pcm_s16le,16000,1"):
        return None
    seconds = media_duration(path)
    return seconds if seconds and seconds > 0 else None


def prepare_clip(row: dict, batch: Path, snap: Path, cues: dict) -> str | None:
    """Link one clip into the snapshot, trim it and check it. Returns why it failed."""
    rel = Path(str(row["crop_path"]))
    src, dst = batch / rel, snap / rel
    text = src.parent.parent / f"{src.parent.parent.name}_text" / f"{src.stem}.txt"
    if not src.is_file() or not text.is_file():
        return "missing_media"
    link(src, dst)
    link(text, snap / text.relative_to(batch))
    src_audio = existing_audio_path(src)
    if src_audio is not None:
        link(src_audio, dst.with_suffix(src_audio.suffix))
    frames = trim.count_frames(dst)
    if frames is None or frames != row.get("frames"):
        return "frame_count_mismatch"
    drop_head = 0
    # Only YouTube rows carry caption windows that the old fetcher overran.
    if row.get("provenance_id") == "YouTube-Commons" and "trim" not in row:
        plan = trim.plan_trim(row, cues, frames)
        if plan["status"] == "trimmed":
            drop_head = int(plan["drop_head_frames"])
            trim.trim_video(dst, dst, drop_head, int(plan["keep_end_frame"]))
            trimmed = trim.count_frames(dst)
            if trimmed is None or trimmed != plan["frames_after"]:
                return "trim_frame_mismatch"
            frames = trimmed
            row["section"] = [plan["new_start"], plan["new_end"]]
            row["trim"] = {"head_s": plan["head_s"], "tail_s": plan["tail_s"],
                           "frames_before": plan["frames_before"]}
            row["frames"] = frames
        elif plan["status"] != "unchanged":
            return f"trim_{plan['status']}"
    if frames > MAX_SEGMENT_FRAMES:
        return "over_16s"
    audio = existing_audio_path(dst)
    if audio is not None:
        if audio_seconds(audio) is None:
            return "bad_audio"
        seconds = audio_seconds(audio)
        if drop_head or seconds is None or seconds > frames / FPS + 0.001:
            trim.trim_audio(dst, drop_head, frames)
        audio = existing_audio_path(dst)
        if audio is None or audio_seconds(audio) is None:
            return "bad_audio"
    row["audio"] = audio.suffix.removeprefix(".") if audio is not None else "none"
    return None


def drop(snap: Path, rel: str) -> None:
    for path in (snap / rel, (snap / rel).with_suffix(".flac"), (snap / rel).with_suffix(".wav")):
        path.unlink(missing_ok=True)


def snapshot(data: Path, snap: Path, cues: dict,
             skip: set[str] | frozenset[str] = frozenset()) -> tuple[list[dict], Counter]:
    """Returns (excluded clips, accepted rows per batch)."""
    excluded, seen, per_batch = [], set(), Counter()
    for manifest in sorted(data.glob("*/manifest.jsonl")):
        batch, out = manifest.parent, snap / manifest.parent.name
        if batch.name in skip:
            continue
        kept = []
        for row in jsonl(manifest):
            if "crop_path" not in row:
                continue
            per_batch[batch.name] += 1
            clip = row["clip_id"]
            if clip in seen:
                reason = "duplicate_clip_id"
            else:
                seen.add(clip)
                try:
                    reason = prepare_clip(row, batch, out, cues)
                except (OSError, subprocess.CalledProcessError) as error:
                    reason = f"error: {error}"
            if reason:
                if reason != "duplicate_clip_id":
                    drop(out, row["crop_path"])
                excluded.append({"batch": batch.name, "clip_id": clip, "reason": reason})
            else:
                kept.append(row)
        trim.atomic_jsonl(out / "manifest.jsonl", kept)
    return excluded, per_batch


def replace_link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    try:
        os.link(src, tmp)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        shutil.copy2(src, tmp)  # the tree lives on another volume than the snapshot
    os.replace(tmp, dst)


def extend_tree(snap: Path, dataset: dict, tree: Path) -> dict:
    """Make `tree` hold exactly the snapshot's usable clips, with its own tokenizer."""
    import sentencepiece

    labels_dir = tree / "labels"
    processor = sentencepiece.SentencePieceProcessor(
        model_file=str(labels_dir / "unigram5000.model"))
    units = dict(line.rsplit(" ", 1) for line in
                 (labels_dir / "unigram5000_units.txt").read_text(encoding="utf-8").splitlines())
    before = {p.stem for p in tree.glob("*/*_video_seg16s/*.mp4")}
    labels: dict[tuple[str, str], list[str]] = {}
    kept, over, pieces_total, unknown = set(), [], 0, 0
    for clip in dataset["clips"]:
        source = snap / clip["path"]
        stem, name = source.stem, source.parent.parent.name
        if clip["frames"] > MAX_SEGMENT_FRAMES:
            over.append(stem)
            continue
        kept.add(stem)
        video = tree / name / f"{name}_video_seg16s" / f"{stem}.mp4"
        replace_link(source, video)
        source_audio = existing_audio_path(source)
        if source_audio is not None:
            replace_link(source_audio, video.with_suffix(source_audio.suffix))
        else:
            video.with_suffix(".flac").unlink(missing_ok=True)
            video.with_suffix(".wav").unlink(missing_ok=True)
        text = source.parent.parent / f"{name}_text" / f"{stem}.txt"
        replace_link(text, tree / name / f"{name}_text_seg16s" / f"{stem}.txt")
        pieces = processor.EncodeAsPieces(normalise(text.read_text(encoding="utf-8")))
        pieces_total += len(pieces)
        unknown += sum(piece not in units for piece in pieces)
        ids = " ".join(units.get(piece, units["<unk>"]) for piece in pieces)
        labels.setdefault((name, clip["split"]), []).append(
            f"{name},{name}_video_seg16s/{stem}.mp4,{clip['frames']},{ids}")
    for path in tree.glob("*/*_seg16s/*"):
        if path.stem not in kept:
            path.unlink()
    for path in labels_dir.glob("*_transcript_lengths_seg16s.csv"):
        path.unlink()
    for (name, split), lines in labels.items():
        target = labels_dir / f"{name}_{split}_transcript_lengths_seg16s.csv"
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"added": len(kept - before), "removed": sorted(before - kept), "over_16s": over,
            "tokens": pieces_total, "unknown_tokens": unknown}


def tool(script: str, *args: str) -> str:
    done = subprocess.run(["uv", "run", str(TOOLS / script), *args], check=True,
                          text=True, stdout=subprocess.PIPE)
    print(done.stdout, file=sys.stderr)
    return done.stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("out_prefix", type=Path)
    parser.add_argument("--captions", type=Path, nargs="+", required=True)
    parser.add_argument("--extend", type=Path, help="existing tree to update in place")
    parser.add_argument("--exclude-batch", nargs="+", default=[], metavar="NAME")
    args = parser.parse_args(argv)
    snap, export, spm, tree = (Path(f"{args.out_prefix}-{name}")
                               for name in ("snapshot", "export", "spm", "autoavsr"))
    if args.extend:
        tree = args.extend
    for path in (snap,) if args.extend else (snap, export, spm, tree):
        if path.exists():
            raise SystemExit(f"refusing to overwrite {path}")

    wanted = {str(row.get("video_id", "")) for manifest in args.data_root.glob("*/manifest.jsonl")
              for row in jsonl(manifest)}
    cues = trim.load_cues(trim.caption_dirs(args.captions), wanted)
    excluded, per_batch = snapshot(args.data_root, snap, cues, set(args.exclude_batch))

    # The register and content-hash checks; clips it refuses leave the snapshot too.
    dataset = dataset_manifest.build(snap)
    refused = {item["clip_id"]: item["reason"] for item in dataset["excluded"] if item["clip_id"]}
    for manifest in sorted(snap.glob("*/manifest.jsonl")):
        kept = []
        for row in jsonl(manifest):
            if row["clip_id"] in refused:
                drop(manifest.parent, row["crop_path"])
                excluded.append({"batch": manifest.parent.name, "clip_id": row["clip_id"],
                                 "reason": refused[row["clip_id"]]})
            else:
                kept.append(row)
        trim.atomic_jsonl(manifest, kept)
    dataset = dataset_manifest.build(snap)
    splits = snap / "dataset-manifest.json"
    splits.write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    extended = None
    if args.extend:
        extended = extend_tree(snap, dataset, tree)
        excluded += [{"batch": "", "clip_id": c, "reason": "over_16s"}
                     for c in extended.pop("over_16s")]
    else:
        batches = [arg for m in sorted(snap.glob("*/manifest.jsonl")) if m.stat().st_size
                   for arg in ("--batch", str(m.parent))]
        tool("kaggle_export.py", *batches, "--splits", str(splits),
             "--export-dir", str(export), "--spm-dir", str(spm))
        tool("to_auto_avsr.py", "convert", str(export), str(tree))
        for name in ("unigram5000.model", "unigram5000_units.txt"):
            shutil.copy2(spm / name, tree / "labels" / name)
    verify = json.loads(tool("to_auto_avsr.py", "verify", str(tree)))

    by_id = {clip["id"].split("/", 1)[1]: clip for clip in dataset["clips"]}
    clips: list[dict[str, Any]] = []
    for label in sorted((tree / "labels").glob("*_transcript_lengths_seg16s.csv")):
        for line in label.read_text(encoding="utf-8").splitlines():
            name, rel, frames, _ = line.split(",", 3)
            path = tree / name / rel
            source = by_id[path.stem]
            clips.append({"split": source["split"], "dataset": name, "rel_path": rel,
                          "frames": int(frames), "audio": existing_audio_path(path) is not None,
                          "speaker_id": source["speaker_id"], "bytes": path.stat().st_size,
                          "sha256": dataset_manifest.sha256(path)})

    def hours(items: list[dict]) -> float:
        return round(sum(c["frames"] for c in items) / FPS / 3600, 6)

    with_audio = [c for c in clips if c["audio"]]
    summary = {
        "clips": len(clips), "frames": sum(c["frames"] for c in clips), "hours": hours(clips),
        "splits": dict(sorted(Counter(c["split"] for c in clips).items())),
        "hours_by_split": {s: hours([c for c in clips if c["split"] == s])
                           for s in sorted({c["split"] for c in clips})},
        "with_audio": len(with_audio), "without_audio": len(clips) - len(with_audio),
        "audio_hours": hours(with_audio),
    }
    manifest = {
        "schema_version": 1, "dataset": tree.name, "format": "auto_avsr seg16s with 16 kHz FLAC audio",
        "source": str(args.data_root), "source_dataset_version": dataset["version"],
        "source_accepted_clips": sum(per_batch.values()),
        "source_batches": dict(sorted(per_batch.items())), "totals": summary,
        "excluded_counts": dict(sorted(Counter(e["reason"] for e in excluded).items())),
        "excluded": excluded,
        "tokenizer": {"model": "labels/unigram5000.model",
                      "units": "labels/unigram5000_units.txt",
                      "note": "Token IDs are not compatible with earlier exports."},
        "excluded_batches": sorted(args.exclude_batch), "extended": extended,
        "verification": verify, "clips": clips,
    }
    (tree / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({**summary, "tree": str(tree), "version": dataset["version"],
                      "excluded_counts": manifest["excluded_counts"],
                      "extended": extended}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
