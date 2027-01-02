# /// script
# requires-python = "==3.12.*"
# dependencies = ["mediapipe==1.5.0", "numpy>=2,<3", "sentencepiece>=0.2,<0.3"]
# ///
"""uv run tools/vsr_data/test_ssl_async.py

The downloader, the miner's crop and the decision model are faked; the pool writes are real.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import ssl_async as sa  # noqa: E402
import ssl_pool as sp  # noqa: E402
import youtube_fetch as yf  # noqa: E402


class Async(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pool, self.work = self.root / "pool", self.root / "work"
        self.sources = self.root / "sources.jsonl"
        self.sources.write_text("".join(json.dumps({"video_id": f"v{i}"}) + "\n" for i in range(5)))
        self.failing: set[str] = set()
        self.mined: list[str] = []

    def fetch(self, video_id, work):
        if video_id in self.failing:
            return sp.FetchResult(None, "botcheck", "confirm")
        path = work / f"{video_id}.mp4"
        path.write_bytes(b"x")
        return sp.FetchResult(path)

    def mine(self, row, source, pool, landmarks, **kwargs):
        self.mined.append(row["video_id"])
        return [], {"video_id": row["video_id"], "status": "done", "duration_s": 10.0,
                    "pool_s": 5.0, "labeled_s": 0.0, "overlap_s": 0.0, "segments": 1,
                    "rejected": {}}

    def run_miner(self, *extra, score=0.9):
        args = sa.parser().parse_args([str(self.sources), str(self.pool), "--work",
                                       str(self.work), "--min-free-gib", "0", *extra])
        with unittest.mock.patch.object(sp, "download_result", self.fetch), \
                unittest.mock.patch.object(sp, "mine_video", self.mine), \
                unittest.mock.patch.object(sp, "usable", lambda row, statuses: None), \
                unittest.mock.patch.object(sp, "corpus_statuses", lambda register: {}), \
                unittest.mock.patch.object(sa, "look", lambda s, n: {"usable_max": score}), \
                unittest.mock.patch.object(yf, "DEFAULT_SLEEP", (0, 0)):
            return asyncio.run(sa.run(args, None, None))

    def test_mines_every_row_once_and_deletes_downloads(self):
        self.assertEqual(self.run_miner(), 0)
        self.assertEqual(self.mined, ["v0", "v1", "v2", "v3", "v4"])
        self.assertEqual(list(self.work.glob("v*")), [])
        self.assertEqual(self.run_miner(), 0)
        self.assertEqual(len(self.mined), 5)

    def test_stops_after_consecutive_fetch_failures(self):
        self.failing = {"v1", "v2", "v3"}
        self.assertEqual(self.run_miner("--max-fetch-failures", "3"), 75)
        self.assertEqual(self.mined, ["v0"])

    def test_shadow_gate_never_skips(self):
        self.run_miner("--gate", "shadow", score=0.0)
        self.assertEqual(len(self.mined), 5)
        logged = (self.work / "gate.jsonl").read_text().splitlines()
        self.assertEqual(json.loads(logged[0])["pool_s"], 5.0)

    def test_skip_gate_drops_low_scores(self):
        self.run_miner("--gate", "skip", score=0.05)
        self.assertEqual(self.mined, [])
        self.assertEqual(list(self.work.glob("v*")), [])
        self.run_miner("--gate", "skip", score=0.9)
        self.assertEqual(self.mined, [])  # a skipped video is not downloaded again

    def test_unreachable_model_keeps_the_video(self):
        with unittest.mock.patch.object(sa.cv, "media_duration", side_effect=OSError("down")):
            self.assertIn("error", sa.look(self.sources, 2))


if __name__ == "__main__":
    unittest.main()
