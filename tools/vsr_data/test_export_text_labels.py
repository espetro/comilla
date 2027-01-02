"""Regression tests for export_text_labels (quarantined text-only tier).

Runs under both ``pytest`` and plain ``python3`` (stdlib unittest only):

    python3 tools/vsr_data/test_export_text_labels.py
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import export_text_labels as etl  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _label(clip_id: str, *, text_ok: bool = True, text: str = "hello world",
           frames: int = 250, sync: float = 2.0, mismatch: float = 0.05) -> dict:
    return {
        "clip_id": clip_id,
        "video_id": "vid-" + clip_id[-1],
        "section": [0.0, frames / 25.0],
        "frames": frames,
        "text": text,
        "asr_text": text,
        "caption_text": text,
        "text_ok": text_ok,
        "accepted": False,
        "speaker_ok": None,
        "sync": sync,
        "mismatch": mismatch,
        "caption_kind": "auto",
        "caption_sha256": "sha-" + clip_id,
        "caption_track": "en",
        "asr_model": "parakeet-test",
        "label_source": "asr+youtube-caption",
    }


def _manifest(clip_id: str, *, ext: str = "wav", video: bool = True) -> dict:
    rel = f"youtube-commons/vid/{clip_id}.mp4"
    return {
        "clip_id": clip_id,
        "video_id": "vid-" + clip_id[-1],
        "video_path": rel,
        "audio": ext,
        "frames": 250,
        "section": [0.0, 10.0],
        "unlabeled": True,
    }


class ExportTextLabelsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="etl-test-"))
        self.pool = self.tmp / "pool"
        (self.pool / "labels").mkdir(parents=True)
        self.media = self.pool / "youtube-commons" / "vid"
        self.media.mkdir(parents=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _touch_media(self, clip_id: str, audio_ext: str | None) -> None:
        (self.media / f"{clip_id}.mp4").write_bytes(b"video")
        if audio_ext:
            (self.media / f"{clip_id}.{audio_ext}").write_bytes(b"audio")

    def test_export_filters_joins_and_is_idempotent(self) -> None:
        # A: wav sibling, B: flac sibling, both fully usable.
        self._touch_media("clipA", "wav")
        self._touch_media("clipB", "flac")
        # E has video but no audio; D has a manifest but no video file.
        self._touch_media("clipE", None)

        _write_jsonl(self.pool / "pool_manifest.jsonl", [
            _manifest("clipA", ext="wav"),
            _manifest("clipB", ext="flac"),
            _manifest("clipD", ext="wav"),
            _manifest("clipE", ext="wav"),
        ])
        _write_jsonl(self.pool / "labels" / "clip-labels.jsonl", [
            _label("clipA", frames=250),
            _label("clipB", frames=500),
            _label("clipC"),  # text_ok but missing from manifest
            _label("clipD"),  # manifest present, video missing on disk
            _label("clipE"),  # video present, audio missing
            _label("clipF", text_ok=False),  # failed text gate
            _label("clipG", text="   "),  # text_ok with empty text
        ])

        summary = etl.export(str(self.pool), 25.0)
        counts = summary["counts"]

        self.assertEqual(counts["label_rows_total"], 7)
        self.assertEqual(counts["text_ok_rows"], 6)
        self.assertEqual(counts["empty_text_after_text_ok"], 1)
        self.assertEqual(counts["exported_rows"], 2)
        self.assertEqual(counts["excluded_unmatched_manifest"], 1)
        self.assertEqual(counts["excluded_missing_video"], 1)
        self.assertEqual(counts["excluded_missing_audio"], 1)
        self.assertEqual(counts["accepted_true_in_source"], 0)
        self.assertEqual(summary["excluded_samples"]["unmatched"], ["clipC"])

        labels_path = self.pool / "labels" / "pseudo-text-labels.jsonl"
        summary_path = self.pool / "labels" / "pseudo-text-summary.json"
        rows = [json.loads(line) for line in labels_path.read_text().splitlines()]
        self.assertEqual([r["clip_id"] for r in rows], ["clipA", "clipB"])

        by_id = {r["clip_id"]: r for r in rows}
        self.assertTrue(by_id["clipA"]["video_exists"])
        self.assertTrue(by_id["clipA"]["audio_exists"])
        self.assertEqual(by_id["clipA"]["audio_path"].endswith("clipA.wav"), True)
        self.assertEqual(by_id["clipB"]["audio_path"].endswith("clipB.flac"), True)
        for row in rows:
            self.assertEqual(row["tier"], "text_verified")
            self.assertFalse(row["speaker_verified"])
            self.assertFalse(row["sync_gate_used"])
            self.assertFalse(row["sync_usable"])
            self.assertEqual(row["label_source"], "asr+youtube-caption-textonly")
            self.assertTrue(row["text"].strip())

        # 250 + 500 frames at 25 fps = 30 s = 1/120 h.
        self.assertAlmostEqual(summary["hours"]["duration_hours_frames"], 30 / 3600, places=10)
        self.assertEqual(summary["hours"]["frames_total"], 750)
        self.assertIn("sync_mismatch_pearson", summary)

        # Idempotency: re-run must reproduce both files byte-for-byte.
        labels_bytes = labels_path.read_bytes()
        summary_bytes = summary_path.read_bytes()
        etl.export(str(self.pool), 25.0)
        self.assertEqual(labels_path.read_bytes(), labels_bytes)
        self.assertEqual(summary_path.read_bytes(), summary_bytes)

    def test_resolve_audio_falls_back_to_other_extension(self) -> None:
        workdir = Path(tempfile.mkdtemp(prefix="etl-audio-"))
        old_cwd = os.getcwd()
        try:
            (workdir / "clip.flac").write_bytes(b"x")
            os.chdir(workdir)
            rel, exists = etl.resolve_audio("clip.mp4", "wav")
            self.assertTrue(exists)
            self.assertEqual(rel, "clip.flac")
        finally:
            os.chdir(old_cwd)
            shutil.rmtree(workdir, ignore_errors=True)

    def test_empty_inputs_write_empty_outputs(self) -> None:
        _write_jsonl(self.pool / "pool_manifest.jsonl", [])
        _write_jsonl(self.pool / "labels" / "clip-labels.jsonl", [])
        summary = etl.export(str(self.pool), 25.0)
        self.assertEqual(summary["counts"]["exported_rows"], 0)
        self.assertEqual((self.pool / "labels" / "pseudo-text-labels.jsonl").read_text(), "")
        # Summary must still be valid JSON.
        json.loads((self.pool / "labels" / "pseudo-text-summary.json").read_text())


if __name__ == "__main__":
    unittest.main(verbosity=2)
