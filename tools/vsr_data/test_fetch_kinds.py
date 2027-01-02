# /// script
# requires-python = "==3.12.*"
# dependencies = ["mediapipe==1.5.0", "numpy>=2,<3", "sentencepiece>=0.2,<0.3"]
# ///
"""Regression tests for the fetch-failure classification the harvest lane depends on.

    uv run tools/vsr_data/test_fetch_kinds.py

yt-dlp prints the same cookie hint for a per-video access gate (age, members-only,
geo) as for a real bot check. When the gate was classified as a bot check, one
age-gated video stopped the seat with exit 75 and the seat supervisor read it as a
rate limit and froze every seat for sixty minutes. The properties that matter are
checked here: the gate is its own kind, a real bot check stays a bot check, and a
per-video gate never counts against the lane.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ssl_pool as sp  # noqa: E402

AGE_GATE = ("ERROR: [youtube] J55H10p1a9A: Sign in to confirm your age. This video may be "
            "inappropriate for some users. Use --cookies-from-browser or --cookies for the "
            "authentication. See  https://github.com/yt-dlp/yt-dlp/wiki/FAQ#how-do-i-pass-cookies-to-yt-dlp"
            "  for how to manually pass cookies.")
MEMBERS_ONLY = ("ERROR: [youtube] aHHSeC8esTE: This video is available to this channel's members "
                 "on level: General Support (or any higher level). Join this channel to get access "
                 "to members-only content and other exclusive perks.")
GEO_BLOCK = "ERROR: [youtube] x: This video is not available in your country"
REAL_BOT_CHECK = ("ERROR: [youtube] 6AiP6vM8wW4: Sign in to confirm you’re not a bot. This helps "
                  "protect our community.")


class FetchKindTest(unittest.TestCase):
    def test_per_video_gates_are_not_a_bot_check(self):
        self.assertEqual(sp.fetch_failure_kind(AGE_GATE), "restricted")
        self.assertEqual(sp.fetch_failure_kind(MEMBERS_ONLY), "restricted")
        self.assertEqual(sp.fetch_failure_kind(GEO_BLOCK), "restricted")

    def test_a_real_bot_check_stays_a_bot_check(self):
        self.assertEqual(sp.fetch_failure_kind(REAL_BOT_CHECK), "botcheck")
        self.assertEqual(sp.fetch_failure_kind("ERROR: HTTP Error 429: Too Many Requests"), "botcheck")

    def test_dead_and_unknown_videos_keep_their_kinds(self):
        self.assertEqual(sp.fetch_failure_kind("ERROR: [youtube] x: Video unavailable"), "unavailable")
        self.assertEqual(sp.fetch_failure_kind("ERROR: The video is no longer available"), "unavailable")
        self.assertEqual(sp.fetch_failure_kind("ERROR: network unreachable"), "transient")

    def test_a_missing_media_file_is_a_dead_video(self):
        self.assertEqual(sp.fetch_failure_kind(
            "ERROR: unable to download video data: HTTP Error 404: Not Found"), "unavailable")
        self.assertEqual(sp.fetch_failure_kind(
            "ERROR: [youtube] x: Requested format is not available"), "unavailable")

    def test_a_refused_client_is_not_a_dead_video(self):
        self.assertEqual(sp.fetch_failure_kind(
            "ERROR: unable to download video data: HTTP Error 403: Forbidden"), "transient")

    def test_download_result_reports_the_gate_kind(self):
        with tempfile.TemporaryDirectory() as tmp, \
                unittest.mock.patch.object(sp.yf, "watch_urls", return_value=["one"]), \
                unittest.mock.patch.object(sp.time, "sleep"), \
                unittest.mock.patch.object(sp.yf, "run_ytdlp",
                                           return_value=unittest.mock.Mock(returncode=1, stderr=AGE_GATE,
                                                                            stdout="")):
            result = sp.download_result("J55H10p1a9A", Path(tmp))
        self.assertIsNone(result.source)
        self.assertEqual(result.kind, "restricted")

    def test_a_gate_does_not_count_against_the_lane(self):
        self.assertFalse(sp.lane_failure(None, False, sp.FetchResult(None, "restricted")))
        self.assertFalse(sp.lane_failure(None, False, sp.FetchResult(None, "unavailable")))
        self.assertTrue(sp.lane_failure(None, False, sp.FetchResult(None, "botcheck")))
        self.assertTrue(sp.lane_failure(None, False, sp.FetchResult(None, "transient")))
        self.assertTrue(sp.lane_failure(None, False, None))

    def test_a_gate_is_terminal_and_never_mined_again(self):
        self.assertTrue(sp.terminal_failure({"status": "failed", "fetch": "restricted"}))
        self.assertTrue(sp.terminal_failure({"status": "failed", "fetch": "unavailable"}))
        self.assertFalse(sp.terminal_failure({"status": "failed", "fetch": "botcheck"}))
        self.assertFalse(sp.terminal_failure({"status": "done", "fetch": "restricted"}))
        self.assertIn("restricted", sp.TERMINAL_FETCH)


if __name__ == "__main__":
    unittest.main(verbosity=2)
