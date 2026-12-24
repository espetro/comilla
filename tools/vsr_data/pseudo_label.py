# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""ASR pseudo-labels for unlabeled fetch rows (PeerTube today, any captionless source).

    uv run tools/vsr_data/pseudo_label.py WORK_DIR --asr-bin .../transcribe-cli \\
        --model .../parakeet-tdt-0.6b-v3-Q8_0.gguf [--windows-per-video 2]

Reads WORK_DIR/manifest.jsonl rows whose ``label_source`` is ``pending-asr``
(caption_kind "unlabeled", empty transcript — what peertube_fetch.py emits), transcribes
each downloaded video with the local parakeet ASR (same transcribe-cli + model as
asr_validate.py; CPU backend by default, anything else needs the mps:gpu lease), picks
the best contiguous-speech windows with youtube_fetch.windows_from_cues, cuts each
window to WORK_DIR/sections/, re-transcribes the section alone so the transcript matches
the clip exactly, and writes:

* WORK_DIR/manifest.pseudo.jsonl — crop_video.py-shaped rows with the ASR text as
  ``transcript``, ``caption_kind: "auto"``, ``label_source: "asr-pseudo"`` and the
  model name. "auto" keeps them out of the M3.5 held-out suite
  (dataset_manifest.held_back rejects non-manual references).
* WORK_DIR/pseudo_labels.csv — one row per clip:
  clip_id,provenance_id,language,speaker_id,video_id,section_start,section_end,text,
  asr_model,label_source. This is the transcript ledger; the tokenized auto_avsr
  labels CSV (dataset,rel_path,input_length,token_ids) is produced downstream by
  crop_video.py --spm-model/--units and kaggle_export.py, unchanged.
* WORK_DIR/pseudo_report.jsonl — per-video yield and timing (the resumability ledger).

Rows that yield no usable window or no speech land in pseudo_report.jsonl as skipped/
failed and never reach manifest.pseudo.jsonl, so crop_video.py's all-rows-valid
contract holds. --resume skips clip_ids already reported; --face-gate additionally
runs crop_video's own detector over each section and records coverage in the pseudo
manifest (no crops are written, and the provenance gate still keeps the batch out of
training until the PeerTube register row is promoted).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asr_validate as av  # noqa: E402
import youtube_fetch as yf  # noqa: E402

MIN_WORDS = 3
MIN_FREE_GIB = 5.0


def load_unlabeled(manifest: Path) -> list[dict]:
    rows = []
    if not manifest.exists():
        return rows
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("label_source") == "pending-asr" or (
                row.get("caption_kind") == "unlabeled" and not row.get("transcript")):
            rows.append(row)
    return rows


def segment_cues(segments: list) -> list[yf.Cue]:
    """transcribe-cli --timestamps segment rows -> Cue. Shape: {t0_ms, t1_ms, text}."""
    cues = []
    for seg in segments or []:
        if not isinstance(seg, dict):
            continue
        text = yf.clean_text(str(seg.get("text") or ""))
        try:
            start = float(seg.get("t0_ms", seg.get("start_ms", 0))) / 1000
            end = float(seg.get("t1_ms", seg.get("end_ms", 0))) / 1000
        except (TypeError, ValueError):
            continue
        if text and end > start:
            cues.append(yf.Cue(start, end, text))
    return cues


def cut_section(video: Path, start: float, end: float, out: Path) -> bool:
    duration = max(0.5, end - start)
    done = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y",
         "-ss", f"{start:.2f}", "-t", f"{duration:.2f}", "-i", str(video),
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
         "-c:a", "aac", "-movflags", "+faststart", str(out)],
        capture_output=True, text=True, timeout=600)
    return done.returncode == 0 and out.is_file() and out.stat().st_size > 0


def speech_seconds(cues: list[yf.Cue]) -> float:
    return sum(max(0.0, c.end - c.start) for c in cues)


def free_gib(path: Path) -> float:
    return shutil.disk_usage(path).free / (1024 ** 3)


def transcribe_all(wavs: list[Path], args, scratch: Path) -> dict[str, dict]:
    if not wavs:
        return {}
    try:
        return av.transcribe(wavs, args, scratch)
    except SystemExit as exc:
        raise RuntimeError(str(exc)[:200]) from exc


def label_one(row: dict, work: Path, args, scratch: Path,
              heard: dict | None) -> dict:
    """Window + section + re-transcribe for one video, given its whole-audio ASR."""
    clip_id = str(row.get("clip_id") or row.get("video_id") or "unknown")
    report = {"clip_id": clip_id, "video_id": row.get("video_id"),
              "instance": row.get("instance"), "status": "pending"}
    source = Path(row.get("video_path", ""))
    if not source.is_absolute():
        source = work / source
    if not source.is_file():
        report.update(status="failed", reason="source video missing")
        return report
    segments = (heard or {}).get("segments") or []
    cues = segment_cues(segments)
    audio_s = speech_seconds(cues)
    report.update(speech_seconds=round(audio_s, 1), segments=len(cues))
    if args.max_audio_s and audio_s > args.max_audio_s:
        report.update(status="skipped", reason=f"speech {audio_s:.0f}s over cap")
        return report
    if not cues:
        report.update(status="skipped", reason="no speech segments")
        return report
    windows = [w for w in yf.windows_from_cues(cues, min_s=args.min_s, max_s=args.max_s,
                                               lead_s=args.lead_s)
               if w.end - w.start <= args.max_s + 2 * args.lead_s + 1.0]
    if not windows:
        report.update(status="skipped", reason="no usable speech window")
        return report
    section_dir = work / "sections"
    section_dir.mkdir(parents=True, exist_ok=True)
    pending = []
    for index, window in enumerate(windows[: args.windows_per_video], 1):
        section_id = f"{clip_id}-{index}"
        out = section_dir / f"{section_id}.mp4"
        if not cut_section(source, window.start, window.end, out):
            report.setdefault("failed_sections", []).append(
                {"start": round(window.start, 2), "end": round(window.end, 2)})
            continue
        pending.append((section_id, window, out))
    if not pending:
        report.update(status="failed", reason="all section cuts failed")
        return report
    section_wavs = {}
    for section_id, _window, out in pending:
        wav_out = scratch / f"{section_id}.wav"
        if av.extract_wav(out, wav_out):
            section_wavs[section_id] = wav_out
    try:
        section_heard = transcribe_all(list(section_wavs.values()), args, scratch)
    except RuntimeError as exc:
        report.update(status="failed", reason=f"section asr: {exc}")
        return report
    clips = 0
    for section_id, window, out in pending:
        wav = section_wavs.get(section_id)
        result = section_heard.get(wav.stem) if wav else None
        text = str((result or {}).get("text") or "").strip()
        words = len(av.normalize(text, str(row.get("language") or args.lang)))
        if result is None or words < MIN_WORDS:
            report.setdefault("thin_sections", []).append(section_id)
            out.unlink(missing_ok=True)
            continue
        labeled = dict(row)
        labeled.update({
            "video_path": f"sections/{out.name}",
            "transcript": text,
            "clip_id": section_id,
            "section": [round(window.start, 2), round(window.end, 2)],
            "caption_kind": "auto",
            "label_source": "asr-pseudo",
            "asr_model": Path(args.model).name,
        })
        report.setdefault("manifest", []).append(labeled)
        clips += 1
    report["clips"] = clips
    report["status"] = "done" if clips else "skipped"
    if not clips:
        report["reason"] = "no section yielded enough speech"
    return report


def face_gate(rows: list[dict], work: Path, args) -> None:
    """Measure crop_video's face coverage on each section; writes no crops."""
    import crop_video as cv

    landmarks = cv.Landmarks(cv.model_path(args.model_cache))
    for row in rows:
        source = work / row["video_path"]
        try:
            _crops, coverage = cv.crop_clip(source, landmarks, args.min_coverage,
                                            args.max_frames)
            row["face_coverage"] = round(coverage, 4)
            row["face_gate"] = "pass" if coverage >= args.min_coverage else "fail"
        except cv.Skip as reason:
            row["face_gate"] = "fail"
            row["face_reason"] = str(reason)
        except Exception as exc:  # noqa: BLE001
            row["face_gate"] = "error"
            row["face_reason"] = str(exc)[:200]


def csv_quote(text: str) -> str:
    text = str(text)
    if any(c in text for c in ',"\n'):
        return '"' + text.replace('"', '""') + '"'
    return text


def write_outputs(work: Path, labeled_rows: list[dict]) -> None:
    pseudo_manifest = work / "manifest.pseudo.jsonl"
    pseudo_manifest.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in labeled_rows),
        encoding="utf-8")
    fields = ["clip_id", "provenance_id", "language", "speaker_id", "video_id",
              "section_start", "section_end", "text", "asr_model", "label_source"]
    with (work / "pseudo_labels.csv").open("w", encoding="utf-8") as sink:
        sink.write(",".join(fields) + "\n")
        for row in labeled_rows:
            section = row.get("section") or [0, 0]
            sink.write(",".join([
                str(row.get("clip_id", "")), str(row.get("provenance_id", "")),
                str(row.get("language", "")), str(row.get("speaker_id", "")),
                str(row.get("video_id", "")), str(section[0]), str(section[1]),
                csv_quote(row.get("transcript", "")),
                str(row.get("asr_model", "")), str(row.get("label_source", "")),
            ]) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("work", type=Path, help="peertube_fetch.py work dir")
    parser.add_argument("--asr-bin", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--backend", default="cpu", choices=["cpu", "metal", "auto"],
                        help="anything but cpu needs the mps:gpu lease")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--chunk", type=int, default=8,
                        help="source videos per ASR batch process")
    parser.add_argument("--windows-per-video", type=int, default=2)
    parser.add_argument("--min-s", type=float, default=5.0)
    parser.add_argument("--max-s", type=float, default=14.0)
    parser.add_argument("--lead-s", type=float, default=0.3)
    parser.add_argument("--lang", default="en", help="fallback language code")
    parser.add_argument("--max-audio-s", type=float, default=0.0,
                        help="skip videos whose speech exceeds this (0 = no cap)")
    parser.add_argument("--delete-sources", action="store_true",
                        help="delete whole-video intermediates after sectioning")
    parser.add_argument("--face-gate", action="store_true",
                        help="probe crop_video face coverage on each section (no crops)")
    parser.add_argument("--min-coverage", type=float, default=0.9)
    parser.add_argument("--max-frames", type=int, default=400)
    parser.add_argument("--model-cache", type=Path,
                        default=Path.home() / ".cache" / "comilla")
    parser.add_argument("--min-free-gib", type=float, default=MIN_FREE_GIB)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args(argv)

    for path in (args.asr_bin, args.model):
        if not path.is_file():
            raise SystemExit(f"not found: {path}")
    work = args.work
    manifest_path = work / "manifest.jsonl"
    pseudo_manifest = work / "manifest.pseudo.jsonl"
    report_path = work / "pseudo_report.jsonl"
    if not manifest_path.exists():
        raise SystemExit(f"{manifest_path} missing; run peertube_fetch.py first")
    if free_gib(work) < args.min_free_gib:
        print(f"disk pause: under {args.min_free_gib} GiB free at {work}",
              file=sys.stderr)
        return 75

    done: dict[str, dict] = {}
    labeled_rows: list[dict] = []
    if args.resume and pseudo_manifest.exists():
        labeled_rows = [json.loads(line) for line in
                        pseudo_manifest.read_text(encoding="utf-8").splitlines()
                        if line.strip()]
    if report_path.exists():
        for line in report_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("clip_id"):
                    done[str(row["clip_id"])] = row
    skip = {cid for cid, r in done.items()
            if r.get("status") in ("done", "skipped")
            or (r.get("status") == "failed" and not args.retry_failed)}

    rows = [r for r in load_unlabeled(manifest_path)
            if str(r.get("clip_id") or "") not in skip]
    print(f"{len(rows)} unlabeled videos to process ({len(done)} already reported)",
          file=sys.stderr)

    work.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    total_clips = 0
    total_speech = 0.0
    started_all = time.monotonic()
    with report_path.open("a", encoding="utf-8") as report_file, \
            tempfile.TemporaryDirectory(dir=work) as tmp:
        scratch = Path(tmp).resolve()
        for start in range(0, len(rows), args.chunk):
            if free_gib(work) < args.min_free_gib:
                print(f"disk pause mid-run: under {args.min_free_gib} GiB free",
                      file=sys.stderr)
                break
            chunk = rows[start:start + args.chunk]
            # Whole-video ASR pass, batched: one transcribe-cli call per chunk.
            wavs: dict[str, tuple[dict, Path]] = {}
            for row in chunk:
                clip_id = str(row.get("clip_id"))
                source = Path(row["video_path"])
                if not source.is_absolute():
                    source = work / source
                wav = scratch / f"{clip_id}.wav"
                if source.is_file() and av.extract_wav(source, wav):
                    wavs[clip_id] = (row, wav)
            try:
                heard = transcribe_all([w for _r, w in wavs.values()], args, scratch)
            except RuntimeError as exc:
                print(f"chunk ASR failed: {exc}", file=sys.stderr)
                for row, _wav in wavs.values():
                    report = {"clip_id": str(row.get("clip_id")),
                              "video_id": row.get("video_id"),
                              "instance": row.get("instance"),
                              "status": "failed", "reason": f"asr: {exc}"}
                    report_file.write(json.dumps(report, ensure_ascii=False) + "\n")
                    counts["failed"] = counts.get("failed", 0) + 1
                report_file.flush()
                continue
            for clip_id, (row, wav) in wavs.items():
                report = label_one(row, work, args, scratch, heard.get(wav.stem))
                report_file.write(json.dumps(report, ensure_ascii=False) + "\n")
                report_file.flush()
                counts[report["status"]] = counts.get(report["status"], 0) + 1
                total_clips += report.get("clips", 0)
                total_speech += report.get("speech_seconds", 0.0)
                labeled_rows.extend(report.pop("manifest", []))
                if args.delete_sources and report["status"] == "done":
                    source = Path(row["video_path"])
                    if not source.is_absolute():
                        source = work / source
                    source.unlink(missing_ok=True)
                print(json.dumps({k: report[k] for k in
                                  ("clip_id", "status", "clips") if k in report}),
                      file=sys.stderr, flush=True)
            for _row, wav in wavs.values():
                wav.unlink(missing_ok=True)

    if args.face_gate:
        gated = [r for r in labeled_rows if "face_gate" not in r]
        if gated:
            print(f"face gate on {len(gated)} sections", file=sys.stderr)
            face_gate(gated, work, args)
            for row in gated:
                print(json.dumps({"clip_id": row.get("clip_id"),
                                  "face_gate": row.get("face_gate"),
                                  "face_coverage": row.get("face_coverage")}),
                      file=sys.stderr, flush=True)

    write_outputs(work, labeled_rows)
    minutes = (time.monotonic() - started_all) / 60
    print(json.dumps({"videos": sum(counts.values()), **counts, "clips": total_clips,
                      "speech_minutes": round(total_speech / 60, 2),
                      "minutes": round(minutes, 2)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
