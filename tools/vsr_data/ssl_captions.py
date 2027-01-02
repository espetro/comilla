# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy>=2,<3"]
# ///
"""Caption backfill for the unlabeled SSL pool.

The English fetch contract keeps caption text when it exists, even on SSL rows. The SSL
miner is caption-free on purpose: a caption request would slow the crop lane down and
put more requests on YouTube during the run that matters. So captions are a second,
slower pass over the same videos, run after a wave lands.

`fetch` walks the pool's videos, asks YouTube for the English caption track subs-only,
and writes one sidecar row per video:

    video_id, caption_kind (subs|auto), caption_sha256, cues, text path, retrieved_utc

`attach` copies caption_kind and caption_sha256 onto the pool manifest rows of the
videos that have a track. It takes the pool lock, so it cannot race a live miner.

    uv run tools/vsr_data/ssl_captions.py fetch --pool POOL --work WORK [--limit 50]
    uv run tools/vsr_data/ssl_captions.py attach --pool POOL

`cache` copies timed tracks that earlier fetches left in work dirs into the pool, so
they survive tmp cleanup and cost no request. `label` gives clips their own text:
it slices the timed track to the clip, runs a second independent ASR (Parakeet) on the
clip audio, scores lip/audio sync, and accepts a clip only when the checks agree.

    uv run tools/vsr_data/ssl_captions.py cache --pool POOL --search DIR [DIR...]
    uv run tools/vsr_data/ssl_captions.py label --pool POOL --asr-bin BIN --model GGUF \
        [--sample 500]

Self-tuning (see labels/slicer-params.json): slicing settings are searched on the tune
videos and promoted only if they also beat the current ones on held-out videos the search
never saw. The judge is the ASR text, which slicing cannot change. The speaker check is
measured against swapped audio and only gates when its held-out AUC is good enough.
Every run writes labels/runs/<utc>/{events.jsonl,metrics.json} and one line to
labels/metrics-history.jsonl.

A bot check stops the lane instead of being retried: the whole client is being refused,
and hammering it would put the mining seats at risk too.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import random
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asr_validate as av  # noqa: E402
import crop_video as cv  # noqa: E402
import youtube_fetch as yf  # noqa: E402

SIDECAR = "captions-youtube.jsonl"
VIDEO_SIDECAR = "captions-by-video.jsonl"
CLIP_SIDECAR = "captions.jsonl"
MANIFEST = "pool_manifest.jsonl"
DEFAULT_POOL = Path("/Volumes/sddhub/agents/comilla-datasets/comilla-ssl-pool")
DEFAULT_SLEEP = (2.0, 4.0)


def jsonl(path: Path):
    if not path.is_file():
        return
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pool_videos(pool: Path) -> list[str]:
    """Every video the pool has a clip from, in first-seen order."""
    seen: list[str] = []
    known: set[str] = set()
    for row in jsonl(pool / MANIFEST):
        vid = str(row.get("video_id") or "")
        if vid and vid not in known:
            known.add(vid)
            seen.append(vid)
    return seen


def fetch_one(video_id: str, work: Path, lang: str, pool: Path | None = None) -> dict:
    """Fetch the English caption track of one video. Returns the sidecar row."""
    row: dict = {"video_id": video_id, "retrieved_utc":
                 datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    info_path = work / "info" / f"{video_id}.json"
    try:
        info, _ = yf.video_info_youtube(video_id, info_path)
    except yf.Blocked as blocked:
        row["status"] = blocked.kind
        row["reason"] = str(blocked)
        row["fatal"] = True
        return row
    except Exception as exc:  # noqa: BLE001 - the row records why, the lane continues
        row["status"] = "failed"
        row["reason"] = f"info: {exc}"[:300]
        return row
    track = yf.pick_caption_track(info, lang)
    if not track:
        row["status"] = "no_track"
        row["reason"] = f"no {lang} caption track"
        return row
    kind, fmt = track
    try:
        cues, filename = yf.fetch_cues(yf.watch_urls(video_id), work, video_id, kind, fmt, lang)
    except yf.Blocked as blocked:
        row["status"] = blocked.kind
        row["reason"] = str(blocked)
        row["fatal"] = True
        return row
    except Exception as exc:  # noqa: BLE001
        row["status"] = "failed"
        row["reason"] = f"captions: {exc}"[:300]
        return row
    caption_file = work / "captions" / filename
    if pool is not None and caption_file.is_file():
        caption_file = keep_track(pool, caption_file)
    raw = caption_file.read_bytes() if caption_file.is_file() else b""
    text = " ".join(cue.text for cue in cues)
    text_path = work / "text" / f"{video_id}.en.txt"
    text_path.parent.mkdir(parents=True, exist_ok=True)
    text_path.write_text(text, encoding="utf-8")
    row.update({
        "status": "ok",
        "caption_kind": kind,
        "caption_format": fmt,
        "caption_file": str(caption_file),
        "caption_sha256": sha256_bytes(raw),
        "caption_text_sha256": sha256_bytes(text.encode("utf-8")),
        "caption_text_path": str(text_path),
        "caption_chars": len(text),
        "cues": len(cues),
    })
    return row


def cmd_corpus(args: argparse.Namespace) -> int:
    """Rebuild the corpus-transcript caption sidecar from the candidate files.

    The YouTube-Commons candidate files already carry a transcript per video.
    That text is the caption for the pool rows of that video: it needs no
    request to YouTube, so it costs the mining lane nothing. The sidecar is
    derived data, so it is rewritten from scratch on every run.
    """
    pool = args.pool.resolve()
    wanted = set(pool_videos(pool))
    found: dict[str, dict] = {}
    for source in sorted(args.corpus_dir.glob(args.corpus_glob)):
        for row in jsonl(source):
            vid = str(row.get("video_id") or "")
            if not vid or vid not in wanted or vid in found:
                continue
            text = str(row.get("text") or "")
            if not text.strip():
                continue
            text_path = pool / "captions" / f"{vid}.txt"
            text_path.parent.mkdir(parents=True, exist_ok=True)
            text_path.write_text(text, encoding="utf-8")
            found[vid] = {
                "video_id": vid,
                "caption_kind": "corpus-transcript",
                "caption_sha256": sha256_bytes(text.encode("utf-8")),
                "caption_chars": len(text),
                "caption_source": str(source),
                "caption_text_path": str(text_path),
                "caption_language": row.get("transcription_language") or row.get("original_language"),
                "channel_id": row.get("channel_id"),
                "license": row.get("license"),
                "has_cue_timings": False,
            }
    out = pool / VIDEO_SIDECAR
    cv.atomic_jsonl(out, [found[vid] for vid in sorted(found)])
    print(f"corpus captions: {len(found)}/{len(wanted)} pool videos have a transcript", flush=True)
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    pool = args.pool.resolve()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    (work / "info").mkdir(exist_ok=True)
    (work / "captions").mkdir(exist_ok=True)
    (work / "text").mkdir(exist_ok=True)
    sidecar = pool / SIDECAR
    known = {str(r.get("video_id")) for r in jsonl(sidecar)
             if r.get("status") in ("ok", "no_track")}
    videos = [v for v in pool_videos(pool) if v not in known]
    if args.shard:
        index, _, count = args.shard.partition("/")
        videos = [v for i, v in enumerate(videos) if i % int(count) == int(index)]
    if args.limit:
        videos = videos[:args.limit]
    print(f"caption backfill: {len(videos)} videos to try", flush=True)
    rng = random.Random(args.seed)
    done = 0
    for video_id in videos:
        row = fetch_one(video_id, work, args.lang, pool)
        cv.append_jsonl(sidecar, row)
        done += 1
        print(f"{done}/{len(videos)} {video_id} {row.get('status')} "
              f"{row.get('caption_kind') or ''} {row.get('reason') or ''}", flush=True)
        if row.get("fatal"):
            print(f"lane stopped: {row.get('reason')}", file=sys.stderr, flush=True)
            return 3
        if args.max_minutes and time.monotonic() - args.started > args.max_minutes * 60:
            print(f"time budget spent after {done} videos", flush=True)
            return 0
        time.sleep(rng.uniform(*args.sleep))
    return 0


# --- timed tracks ---------------------------------------------------------------------------

TRACK_DIR = "caption-tracks"


def keep_track(pool: Path, source: Path) -> Path:
    dest = pool / TRACK_DIR / source.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.is_file():
        tmp = dest.with_name(dest.name + ".tmp")
        tmp.write_bytes(source.read_bytes())
        tmp.replace(dest)
    return dest


def parse_words(raw: str) -> tuple[str, list[tuple[float, float | None, str]]]:
    """(kind, [(start, end or None, word)]) from a json3 track. Word offsets mean an
    automatic track; without them words are spread over their event by length."""
    events = [e for e in json.loads(raw).get("events", []) if e.get("segs") and "tStartMs" in e]
    auto = any("tOffsetMs" in g or "acAsrConf" in g for e in events for g in e["segs"])
    words: list[tuple[float, float | None, str]] = []
    for event in events:
        start = event["tStartMs"] / 1000
        length = (event.get("dDurationMs") or 0) / 1000
        if auto:
            # Some tracks split words across segments ("TH", "E "), so a segment that
            # does not start after a space continues the word before it.
            token, at = "", start
            for seg in event["segs"]:
                offset = start + (seg.get("tOffsetMs") or 0) / 1000
                for char in str(seg.get("utf8", "")):
                    if not char.isspace():
                        at = at if token else offset
                        token += char
                    elif token:
                        words.append((at, None, token))
                        token = ""
            if token:
                words.append((at, None, token))
        else:
            tokens = "".join(str(g.get("utf8", "")) for g in event["segs"]).split()
            total = sum(len(t) + 1 for t in tokens)
            at = start
            for token in tokens:
                step = length * (len(token) + 1) / total
                words.append((at, at + step, token))
                at += step
    words.sort(key=lambda w: w[0])
    return ("auto" if auto else "subs"), words


def cmd_cache(args: argparse.Namespace) -> int:
    pool = args.pool.resolve()
    wanted = set(pool_videos(pool))
    sidecar = pool / SIDECAR
    known = {r.get("video_id") for r in jsonl(sidecar) if r.get("status") == "ok"}
    added, bad = 0, 0
    for root in args.search:
        for path in sorted(root.rglob("*.json3")):
            vid = path.name.split(".")[0]
            if vid not in wanted or vid in known or not yf.SAFE_ID.fullmatch(vid):
                continue
            try:
                raw = path.read_bytes()
                kind, words = parse_words(raw.decode("utf-8", "replace"))
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                bad += 1
                continue
            if not words:
                continue
            kept = keep_track(pool, path)
            cv.append_jsonl(sidecar, {
                "video_id": vid, "status": "ok", "caption_kind": kind, "caption_format": "json3",
                "caption_file": str(kept), "caption_sha256": sha256_bytes(raw),
                "caption_source_path": str(path), "words": len(words)})
            known.add(vid)
            added += 1
    print(json.dumps({"added": added, "unreadable": bad, "pool_videos": len(wanted),
                      "with_timed_track": len(known & wanted)}), flush=True)
    return 0


# --- slicing --------------------------------------------------------------------------------

DEFAULT_PARAMS = {"head_s": 0.0, "tail_s": 0.0, "offset_s": 0.0, "max_word_s": 1.0,
                  "per_video_offset": False}
SEARCH = {"head_s": [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3],
          "tail_s": [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3],
          "offset_s": [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6],
          "max_word_s": [0.4, 0.7, 1.0, 1.5]}
VIDEO_OFFSETS = [-0.5, -0.25, 0.0, 0.25, 0.5]
PASS_AT = av.DEFAULT_PASS
# Caption timestamps are approximate and cuts are on faces, so words this close to either
# edge may be counted in or out. Not searched: a wider window can only raise the pass rate,
# so the tuner would always push it to the maximum.
EDGE_S = 0.5
EDGE_TRY_BELOW = 0.5  # a caption this far off is not an edge problem
HOLDOUT_ONE_IN = 3
SEARCH_CLIPS = 600  # the search costs clips x settings; held-out scoring uses all


def slice_words(words, section, params, extra_offset: float = 0.0) -> str:
    """The words whose midpoint falls inside the clip, widened or narrowed by the params."""
    offset = params["offset_s"] + extra_offset
    low, high = section[0] - params["head_s"], section[1] + params["tail_s"]
    out = []
    for i, (start, end, token) in enumerate(words):
        if end is None:
            following = words[i + 1][0] if i + 1 < len(words) else start + params["max_word_s"]
            end = min(following, start + params["max_word_s"])
        middle = (start + max(end, start)) / 2 + offset
        if low <= middle < high:
            out.append(token)
    return " ".join(out)


def held_out(video_id: str) -> bool:
    """Fixed split by video: the parameter search never sees these."""
    return int(hashlib.sha256(video_id.encode()).hexdigest(), 16) % HOLDOUT_ONE_IN == 0


class Judge:
    """Scores sliced caption text against the ASR text. Cached, since a search repeats itself."""

    def __init__(self, tracks: dict[str, list], asr: dict[str, str]):
        self.tracks, self.asr, self.cache = tracks, asr, {}

    def score(self, clip: dict, params: dict, extra: float = 0.0) -> tuple[float, bool, str]:
        words, (low, high) = self.tracks[clip["video_id"]], clip["section"]
        text = slice_words(words, [low, high], params, extra)
        wide = slice_words(words, [low - EDGE_S, high + EDGE_S], params, extra)
        key = (clip["clip_id"], text, wide)
        if key not in self.cache:
            mismatch, ok = self._compare(clip["clip_id"], text)
            best = text
            if not ok and mismatch <= EDGE_TRY_BELOW:
                every = wide.split()
                core = len(slice_words(words, [low + EDGE_S, high - EDGE_S], params, extra).split())
                lead = len(slice_words(words, [low - EDGE_S, low + EDGE_S], params, extra).split())
                for i in range(lead + 1):
                    for j in range(max(len(every) - lead - core, 0) + 1):
                        trial = " ".join(every[i:len(every) - j])
                        got = self._compare(clip["clip_id"], trial)
                        if got[0] < mismatch:
                            (mismatch, ok), best = got, trial
            self.cache[key] = (mismatch, ok, best)
        return self.cache[key]

    def _compare(self, clip_id: str, text: str) -> tuple[float, bool]:
        s = av.score(text, self.asr[clip_id])
        ok = (s["asr_words"] >= av.MIN_SPEECH_WORDS and s["caption_words"] > 0
              and s["mismatch"] <= PASS_AT)
        return s["mismatch"], ok

    def video_offsets(self, clips: list[dict], params: dict) -> dict[str, float]:
        """Leave-one-out: a clip's offset is chosen from the other clips of its video."""
        out = {c["clip_id"]: 0.0 for c in clips}
        if not params.get("per_video_offset"):
            return out
        by_video: dict[str, list[dict]] = {}
        for c in clips:
            by_video.setdefault(c["video_id"], []).append(c)
        for group in by_video.values():
            if len(group) < 4:
                continue
            table = {d: [self.score(c, params, d)[0] for c in group] for d in VIDEO_OFFSETS}
            for i, clip in enumerate(group):
                rest = {d: (sum(v) - v[i]) / (len(group) - 1) for d, v in table.items()}
                best = min(rest, key=rest.get)
                if rest[0.0] - rest[best] > 0.02:
                    out[clip["clip_id"]] = best
        return out

    def evaluate(self, clips: list[dict], params: dict) -> dict:
        if not clips:
            return {"clips": 0, "pass_rate": 0.0, "mean_mismatch": 1.0}
        offsets = self.video_offsets(clips, params)
        scores = [self.score(c, params, offsets[c["clip_id"]]) for c in clips]
        return {"clips": len(clips),
                "pass_rate": round(sum(ok for _, ok, _ in scores) / len(clips), 4),
                "mean_mismatch": round(sum(m for m, _, _ in scores) / len(clips), 4)}


def better(new: dict, old: dict, margin: float) -> bool:
    gain = new["pass_rate"] - old["pass_rate"]
    closer = old["mean_mismatch"] - new["mean_mismatch"]
    return gain >= margin or (gain >= 0 and closer >= margin / 2)


def search(judge: Judge, clips: list[dict], start: dict, rounds: int = 3) -> dict:
    """Coordinate descent over SEARCH, on tune clips only."""
    best, result = dict(start), judge.evaluate(clips, start)
    for _ in range(rounds):
        moved = False
        for name, values in [*SEARCH.items(), ("per_video_offset", [False, True])]:
            for value in values:
                trial = {**best, name: value}
                got = judge.evaluate(clips, trial)
                if better(got, result, 0.002):
                    best, result, moved = trial, got, True
        if not moved:
            break
    return best


def tune(judge: Judge, clips: list[dict], incumbent: dict, event) -> tuple[dict, dict]:
    """Promote searched params only when they also win on the held-out videos."""
    train = [c for c in clips if not held_out(c["video_id"])]
    test = [c for c in clips if held_out(c["video_id"])]
    report = {"tune_clips": len(train), "heldout_clips": len(test), "promoted": False}
    report["incumbent"] = judge.evaluate(test, incumbent)
    if len(train) < 60 or len(test) < 30:
        report["reason"] = "too few clips to tune"
        return incumbent, report
    sample = random.Random(0).sample(train, min(SEARCH_CLIPS, len(train)))
    candidate = search(judge, sample, incumbent)
    report["candidate_params"] = candidate
    report["candidate"] = judge.evaluate(test, candidate)
    if candidate != incumbent and better(report["candidate"], report["incumbent"], 0.01):
        report["promoted"] = True
    event("tune", **report)
    return (candidate if report["promoted"] else incumbent), report


# --- speaker check --------------------------------------------------------------------------
# Only mouth crops survive mining, so this asks whether the mouth moves with the audio.

SIZE = 96
SYNC_VARIANTS = [(signal, lag) for signal in ("motion", "dark", "sum") for lag in (2, 5, 8)]


def mouth_signals(video: Path) -> dict[str, np.ndarray] | None:
    done = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(video), "-f", "rawvideo",
                           "-pix_fmt", "gray", "-"], capture_output=True)
    frames = len(done.stdout) // (SIZE * SIZE)
    if done.returncode or frames < 25:
        return None
    mouth = np.frombuffer(done.stdout[:frames * SIZE * SIZE], np.uint8).reshape(frames, SIZE, SIZE)
    mouth = mouth[:, 40:88, 24:72].astype(np.float32)
    motion = np.concatenate([[0.0], np.abs(np.diff(mouth, axis=0)).mean(axis=(1, 2))])
    dark = (mouth < np.percentile(mouth, 20)).mean(axis=(1, 2))
    return {"motion": motion, "dark": np.abs(np.concatenate([[0.0], np.diff(dark)]))}


def loudness(wav: Path) -> np.ndarray | None:
    done = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(wav), "-ac", "1",
                           "-ar", "16000", "-f", "s16le", "-"], capture_output=True)
    audio = np.frombuffer(done.stdout, np.int16).astype(np.float32)
    frames = len(audio) // 640  # 40 ms, one per video frame
    if done.returncode or frames < 25:
        return None
    return np.log1p(np.sqrt((audio[:frames * 640].reshape(frames, 640) ** 2).mean(axis=1)))


def _flat(x: np.ndarray) -> np.ndarray:
    """Remove slow drift, smooth frame noise, unit variance."""
    x = np.convolve(x, np.ones(3) / 3, mode="same")
    x = x - np.convolve(x, np.ones(25) / 25, mode="same")
    return (x - x.mean()) / (x.std() + 1e-6)


def sync_score(signals: dict, audio: np.ndarray, variant: tuple[str, int]) -> float:
    """How far the best near-zero-lag correlation stands above far-off lags of the same
    clip, in standard deviations. Each clip is its own null, so loud or shaky video cannot
    pass by itself."""
    signal, lag = variant
    names = ("motion", "dark") if signal == "sum" else (signal,)
    n = min(len(audio), len(signals["motion"]))
    sound = _flat(audio[:n])
    corr = sum(np.fft.irfft(np.fft.rfft(_flat(signals[k][:n])) * np.conj(np.fft.rfft(sound)), n)
               for k in names) / (n * len(names))
    near = np.concatenate([corr[:lag + 1], corr[-lag:]])
    far = corr[20:-20] if n > 60 else corr[lag + 1:-lag]
    return float((near.max() - far.mean()) / (far.std() + 1e-6))


def auc(positive: list[float], negative: list[float]) -> float:
    if not positive or not negative:
        return 0.5
    neg = np.sort(np.array(negative))
    pos = np.array(positive)
    return float(((np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")) / 2).mean()
                 / len(neg))


MIN_SYNC_AUC = 0.80
SYNC_FALSE_ACCEPT = 0.10


def calibrate_sync(items: list[tuple[str, dict, np.ndarray]]) -> dict:
    """items: (group, mouth signals, loudness) of clips assumed to show the speaker.
    Negatives give each mouth the next clip's audio. The variant and threshold come from
    the tune groups; the AUC that decides whether to gate comes from the held-out ones."""
    rows = []
    for i, (group, signals, audio) in enumerate(items):
        other = next((a for g, _, a in items[i + 1:] + items[:i] if g != group), None)
        if other is None:
            continue
        rows.append((held_out(group), [sync_score(signals, audio, v) for v in SYNC_VARIANTS],
                     [sync_score(signals, np.resize(other, len(audio)), v) for v in SYNC_VARIANTS]))
    train = [r for r in rows if not r[0]]
    test = [r for r in rows if r[0]]
    if len(train) < 20 or len(test) < 10:
        return {"usable": False, "reason": "too few clips", "clips": len(rows)}
    best = max(range(len(SYNC_VARIANTS)),
               key=lambda v: auc([r[1][v] for r in train], [r[2][v] for r in train]))
    threshold = float(np.quantile([r[2][best] for r in train], 1 - SYNC_FALSE_ACCEPT))
    positive, negative = [r[1][best] for r in test], [r[2][best] for r in test]
    score = auc(positive, negative)
    return {"usable": score >= MIN_SYNC_AUC, "variant": list(SYNC_VARIANTS[best]),
            "threshold": round(threshold, 3), "heldout_auc": round(score, 3),
            "heldout_true_accept": round(float(np.mean([p > threshold for p in positive])), 3),
            "heldout_false_accept": round(float(np.mean([n > threshold for n in negative])), 3),
            "clips": len(rows)}


# --- labeling -------------------------------------------------------------------------------

LABEL_DIR = "labels"


def clip_audio(pool: Path, row: dict) -> Path | None:
    video = pool / row["video_path"]
    return next((video.with_suffix(s) for s in (".flac", ".wav")
                 if video.with_suffix(s).is_file()), None)


def choose_clips(rows: list[dict], sample: int, per_video: int, seed: int) -> list[dict]:
    if not sample:
        return rows
    by_video: dict[str, list[dict]] = {}
    for row in rows:
        by_video.setdefault(row["video_id"], []).append(row)
    order = sorted(by_video)
    random.Random(seed).shuffle(order)
    chosen: list[dict] = []
    for vid in order:
        group = by_video[vid]
        chosen += random.Random(f"{seed}{vid}").sample(group, min(per_video, len(group)))
        if len(chosen) >= sample:
            break
    return chosen


def run_asr(pool: Path, clips: list[dict], args, scratch: Path, event) -> dict[str, str]:
    """ASR text per clip, cached by clip and model so reruns only pay for new clips."""
    cache = pool / LABEL_DIR / "asr.jsonl"
    heard = {r["clip_id"]: r["text"] for r in jsonl(cache) if r.get("model") == args.model.name}
    todo = [c for c in clips if c["clip_id"] not in heard]
    event("asr_start", cached=len(clips) - len(todo), todo=len(todo))
    for begin in range(0, len(todo), args.chunk):
        chunk, wavs, started = todo[begin:begin + args.chunk], [], time.monotonic()
        def extract(clip):
            source, wav = clip_audio(pool, clip), scratch / f"{clip['clip_id']}.wav"
            return wav if source and av.extract_wav(source, wav) else None

        with ThreadPoolExecutor(4) as workers:
            wavs = [w for w in workers.map(extract, chunk) if w]
        got = av.transcribe(wavs, args, scratch) if wavs else {}
        for clip_id, result in got.items():
            if "text" in result:
                heard[clip_id] = result["text"]
                cv.append_jsonl(cache, {"clip_id": clip_id, "model": args.model.name,
                                        "text": result["text"]})
        for wav in wavs:
            wav.unlink(missing_ok=True)
        seconds = sum(c["frames"] for c in chunk) / 25
        event("asr_chunk", done=begin + len(chunk), of=len(todo), failed=len(chunk) - len(got),
              rtf=round(seconds / max(time.monotonic() - started, 1e-6), 1))
    return heard


def sync_items(root: Path, rows: list[dict], video_key: str, group_key: str) -> list[tuple]:
    def one(row):
        video = root / row[video_key]
        audio = next((video.with_suffix(s) for s in (".flac", ".wav")
                      if video.with_suffix(s).is_file()), None)
        if audio is None:
            return None
        signals, sound = mouth_signals(video), loudness(audio)
        if signals is None or sound is None:
            return None
        return (row["clip_id"], str(row[group_key]), signals, sound)
    with ThreadPoolExecutor(4) as pool:
        return [x for x in pool.map(one, rows) if x]


CONTROL_JOIN = 4  # GRID clips are 3 s; four of them are about one pool clip


def join_by_speaker(items: list[tuple], size: int) -> list[tuple]:
    by_speaker: dict[str, list[tuple]] = {}
    for clip_id, speaker, signals, sound in items:
        n = min(len(sound), len(signals["motion"]))
        by_speaker.setdefault(speaker, []).append((clip_id, signals, sound, n))
    out = []
    for group in by_speaker.values():
        for i in range(0, len(group) - size + 1, size):
            part = group[i:i + size]
            out.append((part[0][0],
                        {k: np.concatenate([s[k][:n] for _, s, _, n in part])
                         for k in ("motion", "dark")},
                        np.concatenate([a[:n] for _, _, a, n in part])))
    return out


def load_params(pool: Path) -> dict:
    path = pool / LABEL_DIR / "slicer-params.json"
    if path.is_file():
        return json.loads(path.read_text())
    return {"generation": 0, "by_kind": {}, "history": []}


def cmd_label(args: argparse.Namespace) -> int:
    pool = args.pool.resolve()
    for path in (args.asr_bin, args.model):
        if not path.is_file():
            raise SystemExit(f"not found: {path}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = pool / LABEL_DIR / "runs" / stamp
    run.mkdir(parents=True, exist_ok=True)

    def event(name: str, **fields) -> None:
        row = {"t": datetime.now(timezone.utc).strftime("%H:%M:%SZ"), "event": name, **fields}
        cv.append_jsonl(run / "events.jsonl", row)
        print(json.dumps(row), file=sys.stderr, flush=True)

    if args.uncaptioned and not args.asr_only:
        raise SystemExit("--uncaptioned needs --asr-only: there is no caption to label against")
    tracks, kinds, shas = {}, {}, {}
    for row in jsonl(pool / SIDECAR):
        if row.get("status") != "ok" or not str(row.get("caption_file", "")).endswith(".json3"):
            continue
        path = Path(row["caption_file"])
        if path.is_file():
            kind, words = parse_words(path.read_text(errors="replace"))
            vid = row["video_id"]
            tracks[vid], kinds[vid], shas[vid] = words, kind, row.get("caption_sha256")
    rows = []
    for row in jsonl(pool / MANIFEST):
        if (row["video_id"] in tracks) != args.uncaptioned and yf.SAFE_ID.fullmatch(row["clip_id"]):
            section = row["section"]
            rows.append({**row, "section": json.loads(section) if isinstance(section, str) else section})
    clips = choose_clips(rows, args.sample, args.per_video, args.seed)
    event("start", videos_with_track=len(tracks), eligible_clips=len(rows), chosen=len(clips))
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        heard = run_asr(pool, clips, args, Path(tmp), event)
    if args.asr_only:
        event("asr_only_done", heard=sum(c["clip_id"] in heard for c in clips), clips=len(clips))
        return 0
    clips = [c for c in clips if c["clip_id"] in heard]
    judge = Judge(tracks, heard)

    state = load_params(pool)
    tuning, chosen_params, offsets = {}, {}, {}
    for kind in ("auto", "subs"):
        group = [c for c in clips if kinds[c["video_id"]] == kind]
        if not group:
            continue
        incumbent = {**DEFAULT_PARAMS, **state["by_kind"].get(kind, {})}
        params, tuning[kind] = tune(judge, group, incumbent, event)
        tuning[kind]["defaults"] = judge.evaluate(
            [c for c in group if held_out(c["video_id"])], DEFAULT_PARAMS)
        if tuning[kind]["promoted"]:
            state["generation"] += 1
            state["by_kind"][kind] = params
            state["history"].append({"run": stamp, "kind": kind, "params": params,
                                     "heldout": tuning[kind]["candidate"],
                                     "previous": tuning[kind]["incumbent"]})
        chosen_params[kind] = params
        offsets.update(judge.video_offsets(group, params))
    params_path = pool / LABEL_DIR / "slicer-params.json"
    params_path.with_suffix(".tmp").write_text(json.dumps(state, indent=1))
    params_path.with_suffix(".tmp").replace(params_path)

    items = sync_items(pool, clips, "video_path", "video_id")
    if args.controls:
        controls = [r for r in jsonl(args.controls) if r.get("crop_path")]
        random.Random(args.seed).shuffle(controls)
        known = sync_items(args.controls.parent, controls[:1600], "crop_path", "speaker_id")
        # GRID has too few speakers to split by, so the split is by joined clip.
        sync = calibrate_sync(join_by_speaker(known, CONTROL_JOIN))
        sync["calibrated_on"] = "known talking clips"
    else:
        sync = calibrate_sync([(g, s, a) for _, g, s, a in items])
        sync["calibrated_on"] = "pool clips (speaker unverified)"
    sync["pool_swap"] = calibrate_sync([(g, s, a) for _, g, s, a in items])
    event("speaker_calibration", **sync)
    sync_scores = {}
    if "variant" in sync:
        variant = tuple(sync["variant"])
        sync_scores = {clip_id: round(sync_score(s, a, variant), 3) for clip_id, _, s, a in items}

    labels, counts = [], {"text_pass": 0, "speaker_pass": 0, "accepted": 0, "accepted_s": 0.0,
                      "text_s": 0.0}
    per_video: dict[str, list[int]] = {}
    for clip in clips:
        cid, vid = clip["clip_id"], clip["video_id"]
        params = chosen_params[kinds[vid]]
        mismatch, text_ok, caption = judge.score(clip, params, offsets.get(cid, 0.0))
        sync_value = sync_scores.get(cid)
        speaker_ok = (None if not sync.get("usable") or sync_value is None
                      else sync_value > sync["threshold"])
        accepted = text_ok and speaker_ok is True
        counts["text_pass"] += text_ok
        counts["text_s"] += clip["frames"] / 25 if text_ok else 0
        counts["speaker_pass"] += speaker_ok is True
        counts["accepted"] += accepted
        counts["accepted_s"] += clip["frames"] / 25 if accepted else 0
        per_video.setdefault(vid, []).append(int(text_ok))
        labels.append({
            "clip_id": cid, "video_id": vid, "section": clip["section"], "frames": clip["frames"],
            "text": heard[cid] if text_ok else "", "asr_text": heard[cid], "caption_text": caption,
            "mismatch": mismatch, "text_ok": text_ok, "sync": sync_value, "speaker_ok": speaker_ok,
            "accepted": accepted, "caption_kind": "auto", "caption_track": kinds[vid],
            "caption_sha256": shas[vid], "label_source": "asr+youtube-caption",
            "asr_model": args.model.name, "params_generation": state["generation"]})
    previous = {r["clip_id"]: r for r in jsonl(pool / LABEL_DIR / "clip-labels.jsonl")}
    previous.update({r["clip_id"]: r for r in labels})
    cv.atomic_jsonl(pool / LABEL_DIR / "clip-labels.jsonl", list(previous.values()))

    total_s = sum(c["frames"] for c in clips) / 25
    metrics = {
        "run": stamp, "clips": len(clips), "hours": round(total_s / 3600, 3),
        "asr_model": args.model.name,
        "text_pass_rate": round(counts["text_pass"] / max(len(clips), 1), 4),
        "speaker_pass_rate": (round(counts["speaker_pass"] / max(len(clips), 1), 4)
                              if sync.get("usable") else None),
        "text_verified_hours": round(counts["text_s"] / 3600, 3),
        "accepted_clips": counts["accepted"], "accepted_hours": round(counts["accepted_s"] / 3600, 3),
        "accepted_hour_yield": round(counts["accepted_s"] / max(total_s, 1), 4),
        "params": chosen_params, "params_generation": state["generation"],
        "tuning": tuning, "speaker": sync,
        "videos": len(per_video),
        "videos_with_no_pass": sorted(v for v, r in per_video.items() if len(r) >= 4 and not sum(r)),
    }
    history = list(jsonl(pool / LABEL_DIR / "metrics-history.jsonl"))
    if history and metrics["text_pass_rate"] < history[-1]["text_pass_rate"] - 0.10:
        metrics["warning"] = "text pass rate fell more than 10 points since the previous run"
        event("drift", now=metrics["text_pass_rate"], before=history[-1]["text_pass_rate"])
    (run / "metrics.json").write_text(json.dumps(metrics, indent=1))
    cv.append_jsonl(pool / LABEL_DIR / "metrics-history.jsonl",
                    {k: v for k, v in metrics.items() if k not in ("tuning", "videos_with_no_pass")})
    event("done", metrics=str(run / "metrics.json"), text_pass_rate=metrics["text_pass_rate"],
          accepted=counts["accepted"])
    return 0


def caption_index(pool: Path) -> dict[str, dict]:
    """Caption metadata per video, from every sidecar the pool carries.

    The corpus lane writes one row per video (captions-by-video.jsonl) and one row
    per clip (captions.jsonl). The YouTube lane writes cue-timed tracks
    (captions-youtube.jsonl). A cue-timed track wins over a corpus transcript
    because it carries timings a pseudo-labeller can align against.
    """
    index: dict[str, dict] = {}
    for row in jsonl(pool / VIDEO_SIDECAR):
        vid = str(row.get("video_id") or "")
        if vid:
            index[vid] = row
    for row in jsonl(pool / CLIP_SIDECAR):
        vid = str(row.get("video_id") or "")
        if not vid or vid in index:
            continue
        index[vid] = {
            "video_id": vid,
            "caption_kind": row.get("caption_kind"),
            "caption_sha256": row.get("caption_sha256"),
            "caption_chars": row.get("caption_chars"),
            "caption_source": row.get("caption_source"),
            "has_cue_timings": row.get("has_cue_timings"),
        }
    for row in jsonl(pool / SIDECAR):
        vid = str(row.get("video_id") or "")
        if not vid or row.get("status") != "ok":
            continue
        index[vid] = {
            "video_id": vid,
            "caption_kind": row.get("caption_kind"),
            "caption_sha256": row.get("caption_sha256"),
            "caption_chars": row.get("caption_chars"),
            "caption_source": row.get("caption_file"),
            "caption_text_path": row.get("caption_text_path"),
            "has_cue_timings": True,
        }
    return index


def cmd_attach(args: argparse.Namespace) -> int:
    """Copy caption_kind and caption_sha256 onto the pool manifest rows."""
    pool = args.pool.resolve()
    captions = caption_index(pool)
    if not captions:
        print("no caption sidecar rows", flush=True)
        return 0
    lock = pool / ".lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        rows = list(jsonl(pool / MANIFEST))
        touched = 0
        for row in rows:
            cap = captions.get(str(row.get("video_id") or ""))
            if not cap:
                continue
            if row.get("caption_kind") == cap.get("caption_kind") and \
                    row.get("caption_sha256") == cap.get("caption_sha256") and \
                    row.get("caption_text_path") == cap.get("caption_text_path"):
                continue
            row["caption_kind"] = cap.get("caption_kind")
            row["caption_sha256"] = cap.get("caption_sha256")
            row["caption_chars"] = cap.get("caption_chars")
            row["caption_source"] = cap.get("caption_source")
            row["caption_text_path"] = cap.get("caption_text_path")
            row["has_cue_timings"] = bool(cap.get("has_cue_timings"))
            touched += 1
        if touched:
            cv.atomic_jsonl(pool / MANIFEST, rows)
    print(f"attached captions to {touched} pool rows", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="fetch caption tracks for pool videos")
    fetch.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    fetch.add_argument("--work", type=Path,
                       default=Path("/Volumes/sddhub/agents/tmp/vsr-en-ssl-captions"))
    fetch.add_argument("--lang", default="en")
    fetch.add_argument("--limit", type=int, default=0, help="max videos this pass")
    fetch.add_argument("--shard", default="", help="I/N: take every Nth pending video")
    fetch.add_argument("--sleep", type=float, nargs=2, default=list(DEFAULT_SLEEP))
    fetch.add_argument("--max-minutes", type=float, default=0)
    fetch.add_argument("--seed", type=int, default=0)

    attach = sub.add_parser("attach", help="copy caption metadata onto pool rows")
    attach.add_argument("--pool", type=Path, default=DEFAULT_POOL)

    corpus = sub.add_parser("corpus", help="rebuild the corpus-transcript caption sidecar")
    corpus.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    corpus.add_argument("--corpus-dir", type=Path,
                        default=Path("/Volumes/sddhub/agents/tmp/comilla-yt-bulk"))
    corpus.add_argument("--corpus-glob", default="ranked-*.jsonl")

    cache = sub.add_parser("cache", help="copy timed tracks from earlier work dirs into the pool")
    cache.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    cache.add_argument("--search", type=Path, nargs="+", required=True)

    label = sub.add_parser("label", help="slice, verify with ASR and speaker check, self-tune")
    label.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    label.add_argument("--asr-bin", type=Path, required=True)
    label.add_argument("--model", type=Path, required=True)
    label.add_argument("--backend", default="cpu", choices=["cpu", "cpu_accel", "metal", "auto"],
                       help="anything but cpu needs the mps:gpu lease")
    label.add_argument("--threads", type=int, default=4)
    label.add_argument("--batch-size", type=int, default=8)
    label.add_argument("--chunk", type=int, default=64)
    label.add_argument("--uncaptioned", action="store_true",
                       help="with --asr-only, transcribe the clips whose video has no caption track")
    label.add_argument("--sample", type=int, default=0, help="about N clips, whole videos at a time")
    label.add_argument("--per-video", type=int, default=12, help="clips per video when sampling")
    label.add_argument("--seed", type=int, default=0)
    label.add_argument("--asr-only", action="store_true",
                       help="fill the ASR cache and stop, so the GPU lease covers only ASR")
    label.add_argument("--controls", type=Path,
                       help="manifest.jsonl of known talking clips (GRID) for the speaker check")

    args = parser.parse_args(argv)
    args.started = time.monotonic()
    args.sleep = tuple(args.sleep) if hasattr(args, "sleep") else DEFAULT_SLEEP
    if args.command == "cache":
        return cmd_cache(args)
    if args.command == "label":
        return cmd_label(args)
    if args.command == "fetch":
        return cmd_fetch(args)
    if args.command == "corpus":
        return cmd_corpus(args)
    return cmd_attach(args)


if __name__ == "__main__":
    raise SystemExit(main())
