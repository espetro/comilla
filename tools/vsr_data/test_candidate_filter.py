# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Regression tests for the candidate filter's keyword classes.

    uv run tools/vsr_data/test_candidate_filter.py

The English harvest measured the pool seconds each mined candidate produced and
found that the yield follows the format the title names, not the era of the
upload: a screen title produced 2.2 pool seconds per 100 s of source video
against 29.3 for a title with no keyword, and a title naming a multi-face
format produced 8.1. The filter therefore gates screen titles and ranks the
face keywords by measured class instead of counting keyword hits.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import candidate_filter as cf  # noqa: E402


class KeywordClasses(unittest.TestCase):
    LICENSE = "Creative Commons Attribution license (reuse allowed)"
    TALK = " ".join(
        f"So today I want to talk about reason number {i} and what you think "
        f"of the idea we discussed yesterday."
        for i in range(80)
    )

    def row(self, **kw):
        base = {
            "video_id": "abc123",
            "license": self.LICENSE,
            "transcription_language": "en",
            "original_language": "en",
            "title": "",
            "channel": "",
            "text": self.TALK,
            "word_count": 800,
        }
        base.update(kw)
        return base

    def score(self, **kw):
        scored = cf.score_row(self.row(**kw))
        self.assertIsNotNone(scored)
        return scored["vsr_score"]

    def test_screen_titles_are_gated(self):
        for title in (
            "Lecture 26: Weak Duality Theorem",
            "Jump Rope Double Under Tutorial",
            "Requirements Bazaar Webinar",
            "Trump's Budget Explained",
            "Book presentation: Nudging's Contributions to Good Governance",
            "Excel walkthrough for beginners",
            "Piano demonstration",
        ):
            with self.subTest(title=title):
                self.assertIsNone(cf.score_row(self.row(title=title)))

    def test_screen_gate_uses_word_boundaries(self):
        # "demo" is inside "democracy" and "presentation" inside
        # "presentational", so a title that only looks like a screen format
        # must survive.
        self.assertIsNotNone(cf.score_row(self.row(title="Democracy in Europe")))
        self.assertIsNotNone(
            cf.score_row(self.row(title="A presentational talk on democracy"))
        )

    def test_screen_gate_looks_at_the_title_only(self):
        # Channel screen words measured at the plain-corpus rate, so they are
        # not a gate.
        self.assertIsNotNone(
            cf.score_row(self.row(title="A talk about numbers",
                                  channel="Farhat Lectures. The # 1 CPA Channel"))
        )

    def test_explanation_is_not_a_screen_word(self):
        # The one measured exception: "DOCTOR Reacts ... X-ray explanation"
        # produced 999 pool seconds.
        self.assertIsNotNone(
            cf.score_row(self.row(title="DOCTOR Reacts to Marcus & Kristin's ACCIDENT"))
        )

    def test_keyword_bonus_counts_once_per_title(self):
        one = self.score(title="A podcast about the weather")
        stacked = self.score(title="A podcast and a vlog and a reaction to the weather")
        self.assertEqual(one, stacked)

    def test_strong_words_outrank_plain_titles(self):
        strong = self.score(title="My podcast about the weather")
        plain = self.score(title="A talk about numbers")
        self.assertGreater(strong, plain)

    def test_weak_words_rank_below_plain_titles(self):
        weak = self.score(title="A long interview with two people")
        plain = self.score(title="A talk about numbers")
        self.assertLess(weak, plain)

    def test_neutral_words_do_not_move_the_score(self):
        neutral = self.score(title="A talk show about numbers")
        plain = self.score(title="A talk about numbers")
        self.assertEqual(neutral, plain)

    def test_middle_words_rank_slightly_below_plain(self):
        # review measured 25.9 and 20.5 pool seconds per 100 s of source video
        # against 29.3 and 29.5 for a title with no keyword at all.
        middle = self.score(title="My review of the camera")
        plain = self.score(title="A talk about numbers")
        self.assertLess(middle, plain)

    def test_long_transcripts_rank_above_short_ones(self):
        # Measured pool h per video by transcript length: 0.008 under 300
        # words, 0.011 at 300-600, 0.028 at 600-1000, 0.107 at 2500-4000.
        # The rate is flat from 1000 words up, so the term only separates the
        # short end from the rest.
        short = self.score(word_count=200)
        medium = self.score(word_count=800)
        long = self.score(word_count=3000)
        self.assertLess(short, medium)
        self.assertLessEqual(medium, long)

    def test_reasons_record_the_class(self):
        scored = cf.score_row(self.row(title="My podcast about the weather"))
        self.assertTrue(any(r.startswith("title:+podcast") for r in scored["vsr_reasons"]))
        weak = cf.score_row(self.row(title="A long interview with two people"))
        self.assertTrue(any(r.startswith("title:weak:") for r in weak["vsr_reasons"]))


class RankedOutput(unittest.TestCase):
    """`rank_rows` must drop the gated rows and stay deterministic."""

    LICENSE = "Creative Commons Attribution license (reuse allowed)"
    TALK = " ".join(
        f"So today I want to talk about reason number {i} and what you think "
        f"of the idea we discussed yesterday."
        for i in range(80)
    )

    def row(self, **kw):
        base = {
            "video_id": "abc123",
            "license": self.LICENSE,
            "transcription_language": "en",
            "original_language": "en",
            "title": "",
            "channel": "",
            "text": self.TALK,
            "word_count": 800,
        }
        base.update(kw)
        return base

    def test_gated_rows_leave_the_ranked_output(self):
        rows = [
            self.row(video_id="keep", title="My podcast about the weather"),
            self.row(video_id="drop", title="Lecture 26: Weak Duality Theorem"),
        ]
        ranked = cf.rank_rows(rows, "en")
        self.assertEqual([r["video_id"] for r in ranked], ["keep"])

    def test_rank_is_stable_under_input_order(self):
        rows = [
            self.row(video_id=f"v{i:02d}", title="My podcast about the weather") for i in range(5)
        ] + [self.row(video_id="v99", title="A talk about numbers")]
        first = cf.rank_rows(rows, "en")
        second = cf.rank_rows(list(reversed(rows)), "en")
        self.assertEqual([r["video_id"] for r in first], [r["video_id"] for r in second])


if __name__ == "__main__":
    unittest.main()
