# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Trim the caption-window overhang out of already-cropped clips.

    uv run tools/vsr_data/trim_overhang.py --captions WORK_DIR [WORK_DIR...]
        --batch BATCH_DIR [--dry-run] [--report REPORT.jsonl]
    uv run tools/vsr_data/trim_overhang.py --captions WORK_DIR [WORK_DIR...]
        --tree TREE_DIR --reference ROWS.jsonl [--dry-run]

Sections fetched before the window fix (PR #96) end at the last cue's displayed end
plus 0.3 s, which for rolling auto captions runs a median ~2 s into the next line,
and start 0.3 s early even when that reaches into the previous line. Every manifest
row still maps back to its cues in the saved caption files, so the correct window
is recomputed here with no network. The tail is cut to the frame count
round((new_end - section_start) * 25) and up to 0.3 s is cut from the head where the
lead pad reached into the previous line; input_length in labels/*.csv and `frames`
in manifest.jsonl are updated to match, and a same-stem .flac or legacy .wav is cut the same way.

--batch trims the crops of one crop_video.py output dir (manifest.jsonl plus
crop_path files, labels/ optional) in place; pass a copy when the batch is live.
--tree trims the mp4s of a to_auto_avsr.py-converted tree instead: --reference is a
JSONL of crop-manifest rows (the union of the batch manifests the tree was built
from) that supplies section, transcript and video_id per clip_id, and the frame
count comes from the tree's own labels CSVs.

Clips whose row cannot be matched to caption cues, whose caption file is missing,
whose crop is missing, whose trimmed length would fall under 5 s, or whose frame
offset cannot be verified (the crop may not start at the section start, so frame
counts cannot be mapped back to seconds) are left untouched and marked in the
report and manifest. Writes are atomic; --dry-run changes nothing and prints the
plan as JSONL.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import youtube_fetch as yf  # noqa: E402

FPS = 25
MIN_FRAMES = int(yf.DEFAULT_MIN_S * FPS)  # a trimmed clip must stay a usable segment
# A crop covers the whole requested section when its frame count is within this
# many frames of the section duration; then frame 0 is the section start.
OFFSET_TOLERANCE = 2


# --- caption lookup -------------------------------------------------------------------------

def caption_dirs(args: list[Path]) -> list[Path]:
    """Each --captions argument may be a captions dir or a fetch work dir."""
    dirs = []
    for arg in args:
        nested = arg / "captions"
        dirs.append(nested if nested.is_dir() else arg)
    return dirs


def load_cues(dirs: list[Path], wanted: set[str] | None = None) -> dict[str, list[yf.Cue]]:
    """video_id -> cues sorted by start with ends clamped at the next start, the
    same view windows_from_cues uses. When several caption files match a video the
    last one in sorted order wins, matching the salvage assessment. `wanted`
    restricts parsing to the video_ids the caller needs."""
    cues: dict[str, list[yf.Cue]] = {}
    for directory in dirs:
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            vid = path.name.split(".", 1)[0]
            fmt = path.suffix.lstrip(".")
            if not vid or not yf.SAFE_ID.fullmatch(vid) or fmt not in ("json3", "vtt"):
                continue
            if wanted is not None and vid not in wanted:
                continue
            try:
                parsed = yf.parse_cues(path.read_text(encoding="utf-8", errors="replace"), fmt)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if parsed:
                cues[vid] = yf._end_at_next_start(sorted(parsed, key=lambda c: c.start))
    return cues


# --- planning --------------------------------------------------------------------------------

def match_window(row: dict, cues: list[yf.Cue]) -> tuple[float, float] | None:
    """Find the cue run whose joined text is the row's transcript and return the
    corrected window bounds (new_start, new_end) in video seconds, computed the way
    the fixed windows_from_cues bounds a span. The row's own cues start at section
    start + lead pad (or at 0 for a section at the video start)."""
    section = row.get("section")
    transcript = yf.clean_text(str(row.get("transcript", "")))
    if not section or not transcript:
        return None
    s = float(section[0])
    lead = yf.DEFAULT_LEAD_S
    for i, cue in enumerate(cues):
        if abs(cue.start - (s + lead)) > 0.02 and not (s == 0 and cue.start <= lead):
            continue
        for j in range(i, len(cues)):
            text = yf.clean_text(" ".join(x.text for x in cues[i:j + 1]))
            if text == transcript:
                new_end = float(section[1])
                if j + 1 < len(cues):
                    new_end = min(cues[j].end + lead,
                                  max(cues[j].end, cues[j + 1].start + yf.TAIL_OVERLAP_S))
                new_start = s
                if i:
                    new_start = max(s, min(cue.start, cues[i - 1].end))
                return new_start, new_end
            if len(text) > len(transcript):
                break
    return None


def is_fixed_window(row: dict, cues: list[yf.Cue]) -> bool:
    """Whether the section is already what the fixed windows_from_cues emits for this
    transcript. Its start is clamped to the previous line, so it is not always one
    lead pad before the first cue and match_window would not find it."""
    section = row.get("section")
    transcript = yf.clean_text(str(row.get("transcript", "")))
    if not section or not transcript:
        return False
    lead = yf.DEFAULT_LEAD_S
    for i, first in enumerate(cues):
        start = first.start - lead
        if i:
            start = max(start, min(first.start, cues[i - 1].end))
        if abs(max(0.0, start) - float(section[0])) > 0.02:
            continue
        for j in range(i, len(cues)):
            text = yf.clean_text(" ".join(x.text for x in cues[i:j + 1]))
            if text == transcript:
                end = cues[j].end + lead
                if j + 1 < len(cues):
                    end = min(end, max(cues[j].end, cues[j + 1].start + yf.TAIL_OVERLAP_S))
                if abs(end - float(section[1])) <= 0.02:
                    return True
            if len(text) > len(transcript):
                break
    return False


def plan_trim(row: dict, cues: dict[str, list[yf.Cue]], frames: int | None) -> dict:
    """The trim decision for one clip. `frames` is the crop's current 25 fps count."""
    plan = {"clip_id": row.get("clip_id"), "status": "unmatched", "head_s": 0.0,
            "tail_s": 0.0, "frames_before": frames}
    vid = str(row.get("video_id", ""))
    if vid not in cues:
        plan["status"] = "no_captions"
        return plan
    if frames is None:
        plan["status"] = "no_frames"
        return plan
    if is_fixed_window(row, cues[vid]):
        matched = (float(row["section"][0]), float(row["section"][1]))
    else:
        matched = match_window(row, cues[vid])
    if matched is None:
        return plan
    new_start, new_end = matched
    s, e = (float(v) for v in row["section"])
    plan["head_s"] = round(max(0.0, new_start - s), 4)
    plan["tail_s"] = round(max(0.0, e - new_end), 4)
    keep_total = round((new_end - s) * FPS)
    drop_head = round((new_start - s) * FPS)
    end_frame = min(keep_total, frames)
    new_frames = end_frame - drop_head
    plan.update(new_start=round(new_start, 3), new_end=round(new_end, 3),
                drop_head_frames=drop_head, keep_end_frame=end_frame,
                frames_after=new_frames)
    if new_frames >= frames and drop_head == 0:
        plan["status"] = "unchanged"
        return plan
    if new_frames < MIN_FRAMES:
        plan["status"] = "too_short"
        return plan
    # Frame 0 is the section start only when the crop covers (nearly) the whole
    # section; otherwise the head/tail cut cannot be mapped to seconds.
    if frames < (e - s) * FPS - OFFSET_TOLERANCE:
        plan["status"] = "offset_unknown"
        return plan
    plan["status"] = "trimmed"
    return plan


# --- media -----------------------------------------------------------------------------------

def trim_video(src: Path, dst: Path, drop_head: int, keep_end: int) -> None:
    """Keep frames [drop_head, keep_end) of a 25 fps crop at the canonical AV1 q30 storage point."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.stem}.{os.getpid()}.tmp{dst.suffix}"
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src),
           "-vf", f"trim=start_frame={drop_head}:end_frame={keep_end},setpts=PTS-STARTPTS",
           "-an", "-c:v", "libsvtav1", "-crf", "30", "-preset", "8", "-pix_fmt", "gray", str(tmp)]
    try:
        subprocess.run(cmd, check=True)
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)


def trim_audio(video: Path, drop_head: int, frames: int) -> None:
    """Cut same-stem audio to match a trimmed crop. No audio, nothing to do.

    Canonical FLAC stays FLAC; a legacy wav stays PCM wav. Audio starts at the
    crop's first frame and may run past its end, so this drops the same head as
    the video and caps the length at `frames` / 25 s."""
    audio = next((video.with_suffix(suffix) for suffix in (".flac", ".wav")
                  if video.with_suffix(suffix).is_file()), None)
    if audio is None:
        return
    tmp = audio.with_name(f".{audio.stem}.{os.getpid()}.tmp{audio.suffix}")
    codec = "flac" if audio.suffix == ".flac" else "pcm_s16le"
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(audio),
           "-ss", f"{drop_head / FPS:.3f}", "-t", f"{frames / FPS:.3f}",
           "-c:a", codec, str(tmp)]
    try:
        subprocess.run(cmd, check=True)
        tmp.replace(audio)
    finally:
        tmp.unlink(missing_ok=True)


def count_frames(path: Path) -> int | None:
    done = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True)
    if done.returncode != 0 or not done.stdout.strip().isdigit():
        return None
    return int(done.stdout.strip())


def update_labels(label_dir: Path, updates: dict[str, int]) -> list[str]:
    """Set field 3 (the frame count) of label rows whose media file is a trimmed
    clip. Returns the CSV paths rewritten. Both label layouts put the count third:
    export `dataset,video,frames,tokens` and auto_avsr `dataset,rel_path,len,tokens`."""
    written = []
    if not label_dir.is_dir():
        return written
    for csv_path in sorted(label_dir.glob("*.csv")):
        lines = csv_path.read_text(encoding="utf-8").splitlines()
        changed = False
        out_lines = []
        for line in lines:
            if not line.strip():
                out_lines.append(line)
                continue
            fields = line.split(",")
            clip = Path(fields[1]).stem if len(fields) > 2 else ""
            if clip in updates and fields[2] != str(updates[clip]):
                fields[2] = str(updates[clip])
                line = ",".join(fields)
                changed = True
            out_lines.append(line)
        if changed:
            tmp = csv_path.with_name(f".{csv_path.name}.{os.getpid()}.tmp")
            try:
                tmp.write_text("\n".join(out_lines) + ("\n" if out_lines else ""),
                               encoding="utf-8")
                tmp.replace(csv_path)
            finally:
                tmp.unlink(missing_ok=True)
            written.append(str(csv_path))
    return written


def atomic_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                       encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _counts(plans: list[dict]) -> dict:
    counts: dict[str, int] = {}
    for plan in plans:
        counts[plan["status"]] = counts.get(plan["status"], 0) + 1
    return counts


# --- batch mode -------------------------------------------------------------------------------

def run_batch(batch: Path, cues: dict[str, list[yf.Cue]], dry_run: bool,
              report_path: Path) -> dict:
    manifest_path = batch / "manifest.jsonl"
    rows = [json.loads(line) for line in
            manifest_path.read_text(encoding="utf-8").split("\n") if line.strip()]
    plans = []
    for row in rows:
        crop = batch / str(row.get("crop_path", ""))
        if not crop.is_file():
            plans.append({"clip_id": row.get("clip_id"), "status": "missing_media",
                          "frames_before": row.get("frames")})
        else:
            plans.append(plan_trim(row, cues, row.get("frames")))
    if dry_run:
        return {"plans": plans, "counts": _counts(plans)}

    updates = {}
    for row, plan in zip(rows, plans):
        clip = str(row["clip_id"])
        if plan["status"] == "trimmed":
            crop = batch / str(row["crop_path"])
            trim_video(crop, crop, int(plan["drop_head_frames"]),
                       int(plan["keep_end_frame"]))
            actual = count_frames(crop)
            if actual is None or actual != plan["frames_after"]:
                raise SystemExit(f"{crop}: trim produced {actual} frames, "
                                 f"expected {plan['frames_after']}; manifest left unchanged")
            trim_audio(crop, int(plan["drop_head_frames"]), actual)
            updates[clip] = int(plan["frames_after"])
            row["frames"] = plan["frames_after"]
            row["section"] = [plan["new_start"], plan["new_end"]]
            row["trim"] = {"head_s": plan["head_s"], "tail_s": plan["tail_s"],
                           "frames_before": plan["frames_before"]}
        elif plan["status"] not in ("unchanged", "missing_media"):
            row["trim"] = {"status": plan["status"]}
    atomic_jsonl(manifest_path, rows)
    update_labels(batch / "labels", updates)
    atomic_jsonl(report_path, plans)
    return {"plans": plans, "counts": _counts(plans)}


# --- tree mode --------------------------------------------------------------------------------

def tree_frames(tree: Path) -> dict[str, int]:
    """clip_id -> input_length from the tree's labels CSVs."""
    frames: dict[str, int] = {}
    for csv_path in sorted((tree / "labels").glob("*.csv")):
        for line in csv_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            fields = line.split(",")
            if len(fields) > 2 and fields[2].isdigit():
                frames.setdefault(Path(fields[1]).stem, int(fields[2]))
    return frames


def run_tree(tree: Path, reference: list[dict], cues: dict[str, list[yf.Cue]],
             dry_run: bool, report_path: Path) -> dict:
    video_dir = tree / "youtube-commons" / "youtube-commons_video_seg16s"
    by_clip = {}
    for row in reference:
        clip = str(row.get("clip_id", ""))
        if clip and clip not in by_clip:
            by_clip[clip] = row
    frames = tree_frames(tree)
    plans, updates = [], {}
    for mp4 in sorted(video_dir.glob("*.mp4")):
        clip = mp4.stem
        row = by_clip.get(clip)
        if row is None:
            plans.append({"clip_id": clip, "status": "no_reference", "frames_before": None})
            continue
        plan = plan_trim(row, cues, frames.get(clip))
        if plan["status"] == "trimmed":
            updates[clip] = int(plan["frames_after"])
        plans.append(plan)
    if dry_run:
        return {"plans": plans, "counts": _counts(plans)}

    for plan in plans:
        if plan["status"] != "trimmed":
            continue
        mp4 = video_dir / f"{plan['clip_id']}.mp4"
        trim_video(mp4, mp4, int(plan["drop_head_frames"]), int(plan["keep_end_frame"]))
        actual = count_frames(mp4)
        if actual is None or actual != plan["frames_after"]:
            raise SystemExit(f"{mp4}: trim produced {actual} frames, "
                             f"expected {plan['frames_after']}; tree left half-trimmed")
        trim_audio(mp4, int(plan["drop_head_frames"]), actual)
    update_labels(tree / "labels", updates)
    atomic_jsonl(report_path, plans)
    update_tree_manifest(tree)
    return {"plans": plans, "counts": _counts(plans)}


def update_tree_manifest(tree: Path) -> None:
    """Refresh totals in the converted tree's manifest.json after trimming."""
    path = tree / "manifest.json"
    if not path.is_file():
        return
    manifest = json.loads(path.read_text(encoding="utf-8"))
    totals = manifest.get("totals")
    if not isinstance(totals, dict):
        return
    by_clip: dict[str, tuple[str, int]] = {}
    for csv_path in sorted((tree / "labels").glob("*.csv")):
        parts = csv_path.stem.split("_")
        split = parts[1] if len(parts) > 2 and parts[0] == "youtube-commons" else csv_path.stem
        for line in csv_path.read_text(encoding="utf-8").splitlines():
            fields = line.split(",")
            if len(fields) > 2 and fields[2].isdigit():
                by_clip[Path(fields[1]).stem] = (split, int(fields[2]))
    frames = sum(n for _, n in by_clip.values())
    totals["frames"] = frames
    totals["hours"] = round(frames / FPS / 3600, 6)
    hours_by_split: dict[str, float] = {}
    for split, n in by_clip.values():
        hours_by_split[split] = round(hours_by_split.get(split, 0.0) + n / FPS / 3600, 6)
    if "hours_by_split" in totals:
        totals["hours_by_split"] = dict(sorted(hours_by_split.items()))
    manifest["post_hoc_trim"] = {"tool": "tools/vsr_data/trim_overhang.py",
                                 "report": "trim_report.jsonl"}
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


# --- cli -------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--captions", type=Path, nargs="+", required=True,
                        help="fetch work dirs or captions dirs holding <video_id>.<lang>.<fmt>")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--batch", type=Path,
                        help="crop_video.py output dir (manifest.jsonl + crops)")
    target.add_argument("--tree", type=Path,
                        help="to_auto_avsr.py output dir (labels/*_seg16s.csv + video dir)")
    parser.add_argument("--reference", type=Path,
                        help="with --tree: JSONL of crop-manifest rows for section/transcript")
    parser.add_argument("--report", type=Path,
                        help="where to write trim_report.jsonl (default: inside the target)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the plan as JSONL; write nothing")
    args = parser.parse_args(argv)

    if args.tree and not args.reference:
        parser.error("--tree needs --reference (the crop manifests the tree came from)")
    if args.reference and not args.tree:
        parser.error("--reference only applies to --tree")

    reference: list[dict] = []
    wanted = None
    if args.tree:
        reference = [json.loads(line) for line in
                     args.reference.read_text(encoding="utf-8").split("\n") if line.strip()]
        wanted = {str(r.get("video_id", "")) for r in reference}
    else:
        wanted = {str(json.loads(line).get("video_id", ""))
                  for line in (args.batch / "manifest.jsonl")
                  .read_text(encoding="utf-8").split("\n") if line.strip()}
    cues = load_cues(caption_dirs(args.captions), wanted)
    target_dir = args.batch or args.tree
    report = args.report or (target_dir / "trim_report.jsonl")
    if args.batch:
        result = run_batch(args.batch, cues, args.dry_run, report)
    else:
        result = run_tree(args.tree, reference, cues, args.dry_run, report)

    if args.dry_run:
        for plan in result["plans"]:
            print(json.dumps(plan, ensure_ascii=False))
    print(json.dumps({"counts": result["counts"], "report": str(report),
                      "videos_with_cues": len(cues)}), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
