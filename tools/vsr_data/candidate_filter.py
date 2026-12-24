# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Score YouTube-Commons rows for VSR-likelihood before any video fetch.

    uv run tools/vsr_data/candidate_filter.py ROWS.jsonl SCORED.jsonl [--lang en]

The pilot (PR #70) fetched 12 random corpus rows and got 3 usable clips: 8 of 11
processed videos were not talking-head content. This filter ranks rows on what
the corpus already knows — title, channel name, transcript text and word_count —
so bulk fetches spend yt-dlp calls on likely candidates. It cannot see faces;
expect roughly the pilot's ~25% usable yield even after filtering, better only
if the keyword signals correlate with talking-head uploads.

Hard gates match youtube_fetch.py (Creative Commons license, language fields,
safe video_id, a minimum transcript length). It also rejects known screen,
gameplay and hands-only tutorial formats from the first bulk crop ledgers.
Everything else is a weighted, deterministic heuristic; every point adjustment
is recorded in `vsr_reasons`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from youtube_fetch import SAFE_ID, language_ok, license_ok

# Rough speech rate for the duration proxy; word_count is the only length signal
# the corpus carries (no duration field).
WORDS_PER_MINUTE = 150.0
DEFAULT_MIN_WORDS = 60  # under ~25 s of speech a 5 s+ window is a coin flip

# Title/channel phrases. Positives are formats where a face talks to camera for
# minutes; negatives are formats where lips are absent (music, gameplay, film
# footage with narration) or speech is sparse. Kept deliberately conservative:
# a missed candidate costs one cheap row, a false positive costs three yt-dlp
# calls plus a section download.
POSITIVE = (
    "podcast", "interview", "lecture", "speech", "presentation", "keynote",
    "sermon", "webinar", "panel discussion", "debate", "vlog", "commentary",
    "video essay", "explained", "how to", "tutorial", "lesson", "review",
    "talk show", "stand-up", "standup", "reaction", "qa ", "q&a", " AMA",
)
NEGATIVE = (
    "music video", "official video", "official audio", "lyric", "lyrics",
    "song", "album", "visualizer", "audio only", "audiobook", "audio book",
    "gameplay", "walkthrough", "let's play", "lets play", "minecraft",
    "fortnite", "roblox", "trailer", "teaser", "compilation", "animation",
    "cartoon", "movie", "film", "episode", "season ", "kids", "children",
    "documentary", "story time", "bedtime", "highlights", "top 10", "top ten",
    "vevo", "unboxing", "prank", "fails", "compilation",
)


# Hard gates learned from the zero/low-face outcomes in bulk-s0 and bulk-s1.
# Keep these separate from NEGATIVE: the latter remains a tunable soft prior,
# while no amount of "interview" or "tutorial" wording makes a screencast a
# suitable single-face VSR clip.
VISUAL_NEGATIVE = (
    "screencast", "screen recording", "after effects", "photoshop",
    "blender", "wordpress", "excel", "quickbooks",
    " coding ", " programming ", " software ", "windows 10", "windows 11",
    "android", "elden ring", "destiny ", "pokemon", "pokémon",
    "garry's mod", "garrys mod", "rubik's cube", "rubiks cube",
    "piano", "guitar", "drum", "cooking", "recipe", "cupcake",
    "woodworking", "concrete", "knitting", "crochet", "origami",
    "gym", "workout", "exercise", "yoga", " drone ", "timelapse",
    "slideshow", "wikipedia audio", "text-to-speech",
)
# Product demonstrations and recipes often show only hands or prepared food.
VISUAL_SOFT = (" recipe ", "cooking", "workout", "exercise", "yoga")

_WORD = re.compile(r"[A-Za-z']+")
_SENTENCE_END = re.compile(r"[.!?]")
_PRONOUNS = {
    "i", "you", "we", "he", "she", "they", "me", "him", "her", "us", "them",
    "my", "your", "our", "his", "its", "their", "mine", "yours", "ours",
    "this", "that", "these", "those", "what", "who", "how", "why", "when",
}


def _keyword_hits(text: str, phrases: tuple[str, ...]) -> list[str]:
    lowered = f" {text.lower()} "
    return [p for p in phrases if p.lower() in lowered]


def _transcript_features(text: str) -> tuple[float, float, float]:
    """(punctuation density, pronoun density, unique-word ratio) over `text`."""
    words = [w.lower() for w in _WORD.findall(text)]
    if not words:
        return 0.0, 0.0, 0.0
    n = len(words)
    punct = len(_SENTENCE_END.findall(text)) / n
    pronouns = sum(1 for w in words if w in _PRONOUNS) / n
    unique = len(set(words)) / n
    return punct, pronouns, unique


def hard_visual_negative(row: dict) -> list[str]:
    """Title/channel cues that should never outrank a talking-head keyword.

    These are operational gates, not a claim that the corpus lacks other
    unsuitable formats. They come from zero/low-face rows in the first two
    bulk crop ledgers. ``score_row`` omits these rows from ranked output.
    """
    title = str(row.get("title") or "")
    channel = str(row.get("channel") or "")
    hits = _keyword_hits(f"{title} {channel}", VISUAL_NEGATIVE)
    if _keyword_hits(title, VISUAL_SOFT) and not _keyword_hits(title, POSITIVE):
        hits += _keyword_hits(title, VISUAL_SOFT)
    return hits


def score_row(row: dict, lang: str = "en", *, min_words: int = DEFAULT_MIN_WORDS) -> dict | None:
    """Score one corpus row, or return None when a hard gate rejects it.

    The returned dict is the input row plus `vsr_score` (0..1), `vsr_reasons`
    (human-readable adjustments) and `vsr_est_minutes` (word_count proxy).
    """
    vid = str(row.get("video_id", ""))
    if not vid or not SAFE_ID.fullmatch(vid):
        return None
    if not license_ok(row):
        return None
    if not language_ok(row, lang):
        return None
    try:
        word_count = int(row.get("word_count") or 0)
    except (TypeError, ValueError):
        word_count = 0
    if word_count < min_words:
        return None
    negatives = hard_visual_negative(row)
    if negatives:
        return None

    score = 0.5
    reasons: list[str] = []  # visual negatives are hard-gated above

    title = str(row.get("title") or "")
    channel = str(row.get("channel") or "")
    for hit in _keyword_hits(title, POSITIVE):
        score += 0.10
        reasons.append(f"title:+{hit.strip()}")
    for hit in _keyword_hits(channel, POSITIVE):
        score += 0.05
        reasons.append(f"channel:+{hit.strip()}")
    for hit in _keyword_hits(title, NEGATIVE):
        score -= 0.15
        reasons.append(f"title:-{hit.strip()}")
    for hit in _keyword_hits(channel, NEGATIVE):
        score -= 0.08
        reasons.append(f"channel:-{hit.strip()}")

    est_minutes = word_count / WORDS_PER_MINUTE
    if word_count >= 300:
        score += 0.05
        reasons.append("long transcript")
    elif word_count < 120:
        score -= 0.10
        reasons.append("short transcript")

    punct, pronouns, unique = _transcript_features(str(row.get("text") or ""))
    if pronouns >= 0.04:
        score += 0.10
        reasons.append("conversational pronouns")
    elif pronouns < 0.015:
        score -= 0.05
        reasons.append("few pronouns")
    if unique < 0.40 and len(_WORD.findall(str(row.get("text") or ""))) >= 100:
        score -= 0.10
        reasons.append("repetitive transcript")
    if punct >= 0.03:
        score += 0.05
        reasons.append("punctuated transcript")

    score = min(1.0, max(0.0, score))
    out = dict(row)
    out["vsr_score"] = round(score, 4)
    out["vsr_reasons"] = reasons
    out["vsr_est_minutes"] = round(est_minutes, 1)
    return out


def rank_rows(rows: list[dict], lang: str = "en", *, min_words: int = DEFAULT_MIN_WORDS,
              min_score: float = 0.0, limit: int | None = None) -> list[dict]:
    """Score, filter and sort rows. Deterministic: score desc, then video_id asc."""
    scored = [s for s in (score_row(r, lang, min_words=min_words) for r in rows) if s]
    scored = [s for s in scored if s["vsr_score"] >= min_score]
    scored.sort(key=lambda s: (-s["vsr_score"], str(s.get("video_id", ""))))
    return scored[:limit] if limit else scored


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rows", type=Path, help="JSONL of YouTube-Commons rows")
    parser.add_argument("out", type=Path, help="ranked JSONL output")
    parser.add_argument("--lang", default="en")
    parser.add_argument("--min-words", type=int, default=DEFAULT_MIN_WORDS)
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    rows = [json.loads(line) for line in args.rows.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    ranked = rank_rows(rows, args.lang, min_words=args.min_words,
                       min_score=args.min_score, limit=args.limit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ranked), encoding="utf-8")
    dropped = len(rows) - len(ranked)
    print(f"{len(ranked)} candidates kept, {dropped} dropped/gated -> {args.out}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
