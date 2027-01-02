"""Regression tests for rank_corpus_shards (fresh English candidate ranking).

Runs under both ``pytest`` and plain ``python3`` (stdlib unittest only):

    python3 tools/vsr_data/test_rank_corpus_shards.py

The tool decides which YouTube-Commons videos the harvest may mine next, so
the properties that matter are checked here: the shard spec parses the way the
operator writes it, the excluded id list is read from several files and
survives a malformed line, and the kept set is the best rows in the same rank
order the candidate filter uses.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rank_corpus_shards as rcs  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


class ResolveShardsTest(unittest.TestCase):
    def test_ranges_and_lists(self) -> None:
        self.assertEqual(rcs.resolve_shards("0"), [0])
        self.assertEqual(rcs.resolve_shards("0-3"), [0, 1, 2, 3])
        self.assertEqual(rcs.resolve_shards("0-2,5,7-8"), [0, 1, 2, 5, 7, 8])

    def test_duplicates_and_blanks_are_dropped(self) -> None:
        self.assertEqual(rcs.resolve_shards("2,2, 3 ,"), [2, 3])
        self.assertEqual(rcs.resolve_shards(""), [])


class LoadExcludedTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="rcs-test-"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_reads_several_files_and_skips_bad_lines(self) -> None:
        first = self.tmp / "used-ids.jsonl"
        second = self.tmp / "pool-report.jsonl"
        _write_jsonl(first, [{"video_id": "aaa"}, {"video_id": "bbb"}])
        second.write_text('{"video_id": "ccc"}\nnot json\n{"video_id": "ddd"}\n\n',
                          encoding="utf-8")
        excluded = rcs.load_excluded([str(first), str(second), str(self.tmp / "missing.jsonl")])
        self.assertEqual(excluded, {"aaa", "bbb", "ccc", "ddd"})

    def test_rows_without_video_id_are_ignored(self) -> None:
        path = self.tmp / "used-ids.jsonl"
        _write_jsonl(path, [{"status": "done"}, {"video_id": ""}, {"video_id": "zzz"}])
        self.assertEqual(rcs.load_excluded([str(path)]), {"zzz"})


class TopCandidatesTest(unittest.TestCase):
    def _row(self, video_id: str, score: float) -> dict:
        return {"video_id": video_id, "vsr_score": score, "text": "x"}

    def test_keeps_the_best_rows_in_rank_order(self) -> None:
        top = rcs.TopCandidates(3)
        top.offer(self._row("v-low", 0.10))
        top.offer(self._row("v-high", 0.90))
        top.offer(self._row("v-mid", 0.50))
        # The fourth row is the worst so far, so it does not survive the cap.
        top.offer(self._row("v-mid2", 0.20))
        ranked = [row["video_id"] for row in top.ranked()]
        self.assertEqual(len(top), 3)
        self.assertEqual(ranked, ["v-high", "v-mid", "v-mid2"])

    def test_ties_break_on_video_id(self) -> None:
        top = rcs.TopCandidates(3)
        for video_id in ("v-c", "v-a", "v-b"):
            top.offer(self._row(video_id, 0.5))
        self.assertEqual([r["video_id"] for r in top.ranked()], ["v-a", "v-b", "v-c"])

    def test_keep_zero_keeps_nothing(self) -> None:
        top = rcs.TopCandidates(0)
        top.offer(self._row("v", 1.0))
        self.assertEqual(len(top), 0)
        self.assertEqual(top.ranked(), [])

    def test_keep_larger_than_the_input_keeps_everything(self) -> None:
        top = rcs.TopCandidates(100)
        for i in range(10):
            top.offer(self._row(f"v{i:02d}", i / 100))
        self.assertEqual(len(top), 10)
        self.assertEqual([r["video_id"] for r in top.ranked()][0], "v09")


if __name__ == "__main__":
    unittest.main(verbosity=2)
