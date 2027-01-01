# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2,<3"]
# ///
"""Check each clip's caption transcript against local ASR of its audio.

    uv run tools/vsr_data/asr_validate.py CLIP_DIR [CLIP_DIR...] --out verdicts.jsonl \
        --asr-bin .../transcribe-cli --model .../parakeet-tdt-0.6b-v3-Q8_0.gguf

A clip dir is what youtube_fetch.py writes: manifest.jsonl plus the section videos it
names. One verdict row per clip: pass, flag, reject or no_media, with the ASR text and
segment timestamps. The ASR output is a validation signal (and later a pseudo-label
candidate); it is never written back into a manifest transcript.

--refetch downloads the section again when the video was already deleted. --resume skips
clip_ids already in --out (no_media rows are retried). ffmpeg and transcribe-cli
(https://github.com/handy-computer/transcribe.cpp) do the media and ASR work.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
from pathlib import Path
from typing import Any, Iterator

import youtube_fetch as yf

# Thresholds were set on YouTube-Commons en clips, see docs/research/2026-12-24-asr-validation.md.
DEFAULT_PASS = 0.15  # mismatch at or below this passes
DEFAULT_REJECT = 0.30  # core mismatch above this rejects
MIN_SPEECH_WORDS = 3

ANNOTATION = re.compile(r"\[[^\]]*\]|\([^)]*\)|♪[^♪]*♪|[♪♫]|>>+")
FILLERS = {"uh", "um", "uhm", "erm", "hmm", "mm", "mhm"}
_ONES = list(map(str, ("zero one two three four five six seven eight nine ten eleven twelve "
                       "thirteen fourteen fifteen sixteen seventeen eighteen nineteen").split()))
_TENS = list(map(str, "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()))


def number_words(n: int) -> list[str]:
    if n < 20:
        return [_ONES[n]]
    if n < 100:
        return [_TENS[n // 10]] + ([_ONES[n % 10]] if n % 10 else [])
    for size, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand"), (100, "hundred")):
        if n >= size:
            rest = n % size
            return number_words(n // size) + [name] + (number_words(rest) if rest else [])
    raise AssertionError(n)


def normalize(text: str, lang: str = "en") -> list[str]:
    """Words comparable across caption style and ASR style. Digits are spelled out for
    English only; other languages keep them."""
    text = ANNOTATION.sub(" ", unicodedata.normalize("NFKC", text)).lower().replace("’", "'")
    if lang == "en":
        text = re.sub(r"(?<=\d),(?=\d{3})", "", text).replace("%", " percent ")
        text = re.sub(r"\d{1,12}", lambda m: f" {' '.join(number_words(int(m[0])))} ", text)
    words = (w.strip("'") for w in re.findall(r"[^\W_]+(?:'[^\W_]+)*", text))
    return [w for w in words if w and w not in FILLERS]


def align(caption: list[str], heard: list[str], *, free_ends: bool = False) -> tuple[int, int, int]:
    """Word edit distance as (errors, start, end): heard[start:end] is what the caption was
    compared with. free_ends lets words heard before and after the caption cost nothing."""
    # Each cell is (cost, index in heard where this alignment started).
    row = [(0, j) if free_ends else (j, 0) for j in range(len(heard) + 1)]
    for i, word in enumerate(caption, 1):
        previous, row = row, [(i, 0)]
        for j, other in enumerate(heard, 1):
            row.append(min((previous[j - 1][0] + (word != other), previous[j - 1][1]),
                           (previous[j][0] + 1, previous[j][1]),
                           (row[j - 1][0] + 1, row[j - 1][1])))
    # Ties take the longer span, so a misheard last word counts as heard, not as deleted.
    end = min(reversed(range(len(row))), key=lambda j: row[j][0]) if free_ends else len(heard)
    return row[end][0], row[end][1], end


def score(caption: str, heard: str, lang: str = "en") -> dict:
    ref, hyp = normalize(caption, lang), normalize(heard, lang)
    errors = align(ref, hyp)[0]
    core_errors, start, end = align(ref, hyp, free_ends=True)
    if not ref:
        core_errors, start, end = len(hyp), 0, len(hyp)
    common = sum(min(ref.count(w), hyp.count(w)) for w in set(ref))
    return {
        "caption_words": len(ref),
        "asr_words": len(hyp),
        # 0 = identical, 1 = nothing in common.
        "mismatch": round(errors / max(len(ref), len(hyp), 1), 4),
        # Same, ignoring words heard only before or after the captioned span.
        "core_mismatch": round(core_errors / max(len(ref), end - start, 1), 4),
        "token_f1": round(2 * common / max(len(ref) + len(hyp), 1), 4),
        "lead_extra": start,
        "trail_extra": len(hyp) - end,
    }


def verdict(caption: str, scores: dict, *, pass_at: float, reject_at: float) -> tuple[str, list[str]]:
    if scores["asr_words"] < MIN_SPEECH_WORDS:
        return "reject", ["no_speech"]
    if scores["core_mismatch"] > reject_at:
        return "reject", ["text_mismatch"]
    reasons = []
    if scores["core_mismatch"] > pass_at:
        reasons.append("partial_mismatch")
    elif scores["mismatch"] > pass_at:
        reasons.append("boundary")
    if ANNOTATION.search(caption):
        reasons.append("annotation_in_caption")
    return ("flag" if reasons else "pass"), reasons


def source_span(row: dict) -> tuple[float, float] | None:
    """The span of a whole-source row, so its full recording is never transcribed."""
    if not row.get("section"):
        return None
    from crop_video import section_span  # noqa: PLC0415 - pulls in numpy

    return section_span(row)


def extract_wav(video: Path, wav: Path, span: tuple[float, float] | None = None) -> bool:
    seek = ["-ss", f"{span[0]:.3f}", "-t", f"{span[1] - span[0]:.3f}"] if span else []
    done = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *seek, "-i", str(video),
                           "-vn", "-ac", "1", "-ar", "16000", str(wav)], capture_output=True)
    return done.returncode == 0 and wav.exists()


def refetch(row: dict, dest: Path, args, rng: random.Random) -> Path | None:
    """The same section request the fetcher made: yt-dlp for YouTube rows,
    an archive.org HTTP range cut for rows carrying source_file."""
    section, vid = row.get("section"), str(row.get("video_id", ""))
    if not section or not yf.SAFE_ID.fullmatch(vid):
        return None
    if row.get("source_file"):
        import archive_fetch as af  # noqa: PLC0415
        dest.mkdir(parents=True, exist_ok=True)
        out = dest / f"{row['clip_id']}.mp4"
        url = f"{af.IA_DOWNLOAD}/{vid}/{row['source_file']}"
        if af.cut_section(url, section[0], section[1], out):
            return out
        out.unlink(missing_ok=True)
        return None
    yf.sleep_between(rng, args.sleep)
    try:
        return yf.download_section(f"https://www.youtube.com/watch?v={vid}", dest,
                                   section[0], section[1], "b[height<=480]/b", row["clip_id"])
    except subprocess.TimeoutExpired:
        return None


def transcribe(wavs: list[Path], args, scratch: Path) -> dict[str, dict]:
    listing = scratch / "batch.list"
    listing.write_text("".join(f"{w}\n" for w in wavs), encoding="utf-8")
    cmd = [str(args.asr_bin), "-m", str(args.model), "--backend", args.backend,
           "--threads", str(args.threads), "--batch", str(listing), "--batch-jsonl",
           "--batch-size", str(args.batch_size), "--timestamps", "segment"]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if done.returncode != 0:
        raise SystemExit(f"ASR failed ({done.returncode}): {done.stderr[-2000:]}")
    rows = (json.loads(line) for line in done.stdout.split("\n") if line.startswith("{"))
    return {Path(r["file"]).stem: r for r in rows if "file" in r}


def load_rows(dirs: list[Path]) -> list[tuple[Path, dict]]:
    rows, seen = [], set()
    for clip_dir in dirs:
        for line in (clip_dir / "manifest.jsonl").read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            row = json.loads(line)
            clip_id = str(row.get("clip_id", ""))
            if yf.SAFE_ID.fullmatch(clip_id) and clip_id not in seen:
                seen.add(clip_id)
                rows.append((clip_dir, row))
    return rows


def process(chunk: list[tuple[Path, dict]], args, scratch: Path,
            rng: random.Random) -> Iterator[dict[str, Any]]:
    wavs: dict[str, Path] = {}
    for clip_dir, row in chunk:
        clip_id = row["clip_id"]
        video = clip_dir / row["video_path"]
        span = source_span(row)
        if not video.is_file() and row.get("crop_path"):
            # archive_wave crops keep video_path pointing at the work dir;
            # the clip that shipped is crop_path inside the data dir.
            video, span = clip_dir / row["crop_path"], None
        fetched = None
        if not video.is_file() and args.refetch:
            video, span = refetch(row, scratch / "media", args, rng), None
            fetched = video
        wav = scratch / f"{clip_id}.wav"
        # crop_video.py writes same-stem audio next to a video-only mp4. A legacy
        # wav can be copied directly; canonical FLAC still decodes through ffmpeg
        # because the ASR contract is wav input. Never delete the source.
        sibling = None
        if video and video.is_file():
            sibling = next((video.with_suffix(suffix) for suffix in (".flac", ".wav")
                            if video.with_suffix(suffix).is_file()), None)
        if sibling is not None and sibling.suffix == ".wav":
            shutil.copyfile(sibling, wav)
            wavs[clip_id] = wav
        elif video and video.is_file() and extract_wav(video, wav, span):
            wavs[clip_id] = wav
        elif sibling is not None and extract_wav(sibling, wav):
            wavs[clip_id] = wav
        if fetched:
            fetched.unlink(missing_ok=True)
    started = time.monotonic()
    heard = transcribe(list(wavs.values()), args, scratch) if wavs else {}
    asr_s = time.monotonic() - started
    for clip_dir, row in chunk:
        clip_id = row["clip_id"]
        out = {"clip_id": clip_id, "video_id": row.get("video_id"), "clip_dir": str(clip_dir),
               "caption_kind": row.get("caption_kind"), "language": row.get("language", "en"),
               "caption": row.get("transcript", "")}
        result = heard.get(clip_id)
        if result is None or "text" not in result:
            out.update(verdict="no_media", reasons=[(result or {}).get("error", "no audio")])
        else:
            scores = score(out["caption"], result["text"], out["language"])
            label, reasons = verdict(out["caption"], scores, pass_at=args.pass_at,
                                     reject_at=args.reject_at)
            out.update(verdict=label, reasons=reasons, **scores, asr_text=result["text"],
                       asr_segments=result.get("segments", []), asr_model=args.model.name)
        yield out
    for wav in wavs.values():
        wav.unlink(missing_ok=True)
    print(f"asr: {len(wavs)} clips in {asr_s:.1f}s", file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip_dirs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--asr-bin", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--backend", default="cpu", choices=["cpu", "metal", "auto"],
                        help="anything but cpu needs the mps:gpu lease")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--pass-at", type=float, default=DEFAULT_PASS)
    parser.add_argument("--reject-at", type=float, default=DEFAULT_REJECT)
    parser.add_argument("--sample", type=int, help="validate a random sample of N clips")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chunk", type=int, default=16, help="clips per ASR process")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="utterances per transcribe_run_batch (measured peak 8, 1 process)")
    parser.add_argument("--refetch", action="store_true")
    parser.add_argument("--sleep", type=float, nargs=2, default=list(yf.DEFAULT_SLEEP),
                        metavar=("MIN", "MAX"), help="jittered sleep before each refetch")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    for path in (args.asr_bin, args.model):
        if not path.is_file():
            raise SystemExit(f"not found: {path}")
    if args.out.exists() and not args.resume:
        raise SystemExit(f"{args.out} exists; pass --resume or pick another --out")
    kept = []
    if args.out.exists():
        done = args.out.read_text(encoding="utf-8").split("\n")
        kept = [r for r in map(json.loads, filter(str.strip, done)) if r["verdict"] != "no_media"]
    rows = load_rows(args.clip_dirs)
    if args.sample:
        rows = random.Random(args.seed).sample(rows, min(args.sample, len(rows)))
    done_ids = {r["clip_id"] for r in kept}
    rows = [(d, r) for d, r in rows if r["clip_id"] not in done_ids]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    rng = random.Random()
    started = time.monotonic()
    with args.out.open("w", encoding="utf-8") as sink, \
            tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        sink.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
        for start in range(0, len(rows), args.chunk):
            for out in process(rows[start:start + args.chunk], args, Path(tmp).resolve(), rng):
                sink.write(json.dumps(out, ensure_ascii=False) + "\n")
                counts[out["verdict"]] = counts.get(out["verdict"], 0) + 1
            sink.flush()
    minutes = (time.monotonic() - started) / 60
    print(json.dumps({"clips": len(rows), **counts, "minutes": round(minutes, 2)}))
    return 0 if not rows or counts.get("no_media", 0) < len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
