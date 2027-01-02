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

# Title keywords, split by what the mined corpus actually measured.
#
# The harvest mined 438 English candidates with a known source duration and
# scored the pool seconds each one produced, normalised to pool seconds per
# 100 s of source video:
#
#   podcast 38.9   how to 58.9   reaction 55.8   vlog 41.7   qa 73.3
#   q&a 29.8       ama 27.0      review 25.9     interview 10.8
#   debate 8.5     sermon 4.0     speech 0.0      tutorial 3.2 demo 2.0
#   lesson 0.4     lecture 0.1    webinar 0.0     explained 0.0 presentation 0.0
#
# Grouped by the format the words name, the cohort splits cleanly:
#
#   strong words  n=38  50.2 s/100s  0.168 pool h per video
#   no keyword    n=376 29.3 s/100s  0.073 pool h per video
#   neutral words n=10  28.8 s/100s  0.044 pool h per video
#   weak words    n=18   8.1 s/100s  0.035 pool h per video
#   screen words  n=39   2.2 s/100s  0.010 pool h per video
#
# The screen group is an order of magnitude worse than the plain corpus and
# the split held inside every seat that mined both kinds, so it is a property
# of the format rather than of the era. A screen word in the title is a hard
# gate. The face words only move the ranking: the strong ones are worth more
# than the plain corpus, the weak ones less than it.
#
# The bonus is counted once per title, not once per keyword. Adding +0.10 for
# every keyword hit let a title with three stacked keywords outrank a title
# with one, and in the re-ranked candidate list the stacked titles were
# overwhelmingly screen formats: the head of the list held 25.8% stacked
# titles against 4.0% in the older list, and those titles produced 2.2 s per
# 100 s against 28.6 s for the rest.
TITLE_SCREEN = (
    "tutorial", "lesson", "lecture", "webinar", "explained", "explainer",
    "presentation", "demo", "walkthrough",
)
TITLE_STRONG = ("podcast", "reaction", "vlog", "how to")
# Slightly below the plain corpus: review 25.9 and 20.5 in two independent
# reads against 29.3 and 29.5 for a title with no keyword at all. ama 27.0
# and 23.9. Too close to call a hard penalty, enough to rank last among the
# classes that are not weak.
TITLE_MIDDLE = ("review", "ama")
# Measured at the plain-corpus rate, so they neither help nor hurt: q&a 29.8
# against 29.3 for a title with no keyword at all.
TITLE_NEUTRAL = ("q&a", "qa ", "commentary", "talk show",
                 "stand-up", "standup", "keynote", "video essay")
# Multi-face formats, which the single-face crop gate rejects:
# interview 10.8, debate 8.5, sermon 4.0 against 29.3 for the plain corpus.
TITLE_WEAK = ("interview", "debate", "sermon", "speech", "panel discussion")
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
# Screen titles name a format whose picture is a slide, a whiteboard or a
# screencast, so the face gate has nothing to lock onto. Word boundaries
# matter: "demo" is a substring of "democracy" and "lesson" of "lessoned".
_SCREEN_TITLE = re.compile(
    r"\b(tutorials?|lessons?|lectures?|webinars?|explained|explainer"
    r"|presentations?|demos?|demonstrations?|walk\s?throughs?)\b", re.IGNORECASE,
)
_PRONOUNS = {
    "i", "you", "we", "he", "she", "they", "me", "him", "her", "us", "them",
    "my", "your", "our", "his", "its", "their", "mine", "yours", "ours",
    "this", "that", "these", "those", "what", "who", "how", "why", "when",
}


def _keyword_hits(text: str, phrases: tuple[str, ...]) -> list[str]:
    lowered = f" {text.lower()} "
    return [p for p in phrases if p.lower() in lowered]


def _title_screen_hits(title: str) -> list[str]:
    """Screen-format words in a title.

    A title that names the format rather than the topic ("lecture 26: ...",
    "jump rope double under tutorial") points at a slide, a whiteboard or a
    screencast. The mined English cohort produced 2.2 pool seconds per 100 s
    of source video for these against 29.3 for titles without one, and the
    split held inside every seat that mined both kinds, so the format itself
    is the cause and not the era of the upload.
    """
    return [m.group(0).lower() for m in _SCREEN_TITLE.finditer(title)]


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

    title = str(row.get("title") or "")
    channel = str(row.get("channel") or "")

    screen = _title_screen_hits(title)
    if screen:
        # A screen title is a hard gate: the mined cohort produced 2.2 pool
        # seconds per 100 s of source video for these against 29.3 for the
        # plain corpus, and the split held inside every seat that mined both.
        return None

    score = 0.5
    reasons: list[str] = []  # visual negatives are hard-gated above

    # The keyword bonus is counted once per title, not once per keyword.
    # Stacking used to let a title with three keywords outrank a title with
    # one, and in the re-ranked candidate list the stacked titles were mostly
    # screen formats: 2.2 pool seconds per 100 s against 28.6 for the rest.
    #
    # The class weights are set from the measured yield of the cohort the
    # harvest actually mined, so a title that names a format the crop gate
    # cannot handle is ranked below a title that names nothing at all:
    #
    #   strong title word   47.1 s/100s   0.098 pool h per video
    #   no title word       28.9 s/100s   0.069 pool h per video
    #   weak title word      5.1 s/100s   0.023 pool h per video
    #
    # A title naming both a strong and a weak word keeps the strong bonus and
    # takes the weak penalty, so "podcast interview" still ranks above a
    # plain title.
    strong_title = _keyword_hits(title, TITLE_STRONG)
    if strong_title:
        score += 0.25
        reasons.append(f"title:+{strong_title[0].strip()}")
    strong_channel = _keyword_hits(channel, TITLE_STRONG)
    if strong_channel:
        score += 0.08
        reasons.append(f"channel:+{strong_channel[0].strip()}")
    middle_title = _keyword_hits(title, TITLE_MIDDLE)
    if middle_title:
        score -= 0.05
        reasons.append(f"title:middle:{middle_title[0].strip()}")
    middle_channel = _keyword_hits(channel, TITLE_MIDDLE)
    if middle_channel:
        score -= 0.02
        reasons.append(f"channel:middle:{middle_channel[0].strip()}")
    weak_title = _keyword_hits(title, TITLE_WEAK)
    if weak_title:
        score -= 0.15
        reasons.append(f"title:weak:{weak_title[0].strip()}")
    weak_channel = _keyword_hits(channel, TITLE_WEAK)
    if weak_channel:
        score -= 0.05
        reasons.append(f"channel:weak:{weak_channel[0].strip()}")
    for hit in _keyword_hits(title, NEGATIVE):
        score -= 0.15
        reasons.append(f"title:-{hit.strip()}")
    for hit in _keyword_hits(channel, NEGATIVE):
        score -= 0.08
        reasons.append(f"channel:-{hit.strip()}")

    est_minutes = word_count / WORDS_PER_MINUTE
    # Transcript length is the second measured signal, and it is a wall-clock
    # signal as much as a yield signal: the pool seconds a video produces grow
    # with its length, and the fixed per-video cost of the fetch is amortised
    # over more source seconds.
    #
    #   word_count      n     pool s per 100 s source    pool h per video
    #   < 300          66              19.9                     0.008
    #   300 - 600     138              16.2                     0.011
    #   600 - 1000    106              24.2                     0.028
    #   1000 - 1500    61              25.2                     0.036
    #   1500 - 2500    62              25.5                     0.064
    #   2500 - 4000    57              30.0                     0.107
    #   >= 4000        74              25.3                     0.267
    if word_count >= 600:
        score += 0.05
        reasons.append("long transcript")
    else:
        # Below 600 words the rate drops to 16-20 pool seconds per 100 s of
        # source video against 24-30 above it. Longer transcripts do not earn
        # more than this: the rate is flat from 1000 words up, so a length
        # bonus above the threshold would only spend wall time.
        score -= 0.05
        reasons.append("short transcript")

    # The transcript features carry a small weight only. The mined cohort
    # behind each of them produced pool seconds at the plain-corpus rate, so
    # they do not separate the good rows from the bad ones; what they must not
    # do is outrank the title class, which does separate them.
    punct, pronouns, unique = _transcript_features(str(row.get("text") or ""))
    if pronouns >= 0.04:
        score += 0.03
        reasons.append("conversational pronouns")
    elif pronouns < 0.015:
        score -= 0.02
        reasons.append("few pronouns")
    if unique < 0.40 and len(_WORD.findall(str(row.get("text") or ""))) >= 100:
        score -= 0.03
        reasons.append("repetitive transcript")
    # The punctuation bonus is gone on purpose. The mined cohort that earned
    # it produced 10.9 pool seconds per 100 s of source video against 28.6
    # for the rest, so it was ranking the wrong rows up.
    _ = punct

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

    rows = [json.loads(line) for line in args.rows.read_text(encoding="utf-8").split("\n")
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
