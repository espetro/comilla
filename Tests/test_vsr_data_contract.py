"""Converter tests for the auto_avsr data contract (M3.4).

Stdlib only, so ``python -m unittest discover -s Tests`` stays torch-free and
numpy-free. The synthetic export bundle is written by hand: no ffmpeg, no
MediaPipe, no network.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "tools" / "vsr_data" / "auto_avsr.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("comilla_auto_avsr", MODULE_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


aa = _load_module()

sys.path.insert(0, str(ROOT))
from training.crops import (  # noqa: E402
    LOAD_CROP_HW,
    PRODUCTION_CROP_HW,
    parse_label_line,
)


def write_export(
    root: Path,
    rows: list[tuple[str, int]],
    dataset: str = "comilla",
    with_audio: bool = False,
) -> Path:
    """Write an export bundle in the layout ``tools/vsr_data/crop_video.py`` produces."""
    label_lines: list[str] = []
    for stem, frames in rows:
        media = root / dataset / f"{dataset}_video" / f"{stem}.mp4"
        media.parent.mkdir(parents=True, exist_ok=True)
        media.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 32)
        if with_audio:
            (root / dataset / f"{dataset}_video" / f"{stem}.wav").write_bytes(b"RIFF" + b"0" * 32)
        text = root / dataset / f"{dataset}_text" / f"{stem}.txt"
        text.parent.mkdir(parents=True, exist_ok=True)
        text.write_text("spoken words\n", encoding="utf-8")
        label_lines.append(f"{dataset},{dataset}_video/{stem}.mp4,{frames},3 4 5")
    labels = root / "labels"
    labels.mkdir(parents=True, exist_ok=True)
    (labels / "train.csv").write_text("\n".join(label_lines) + "\n", encoding="utf-8")
    return root


class LabelRowTests(unittest.TestCase):
    def test_row_has_four_fields(self):
        row = aa.parse_label_row("comilla,comilla_video_seg16s/a.mp4,25,3 4 5")
        self.assertEqual(row.dataset, "comilla")
        self.assertEqual(row.rel_path, "comilla_video_seg16s/a.mp4")
        self.assertEqual(row.input_length, 25)
        self.assertEqual(row.token_ids, (3, 4, 5))

    def test_row_round_trips(self):
        row = aa.parse_label_row("comilla,comilla_video_seg16s/a.mp4,25,3 4 5")
        self.assertEqual(row.to_line(), "comilla,comilla_video_seg16s/a.mp4,25,3 4 5")

    def test_extra_comma_is_rejected(self):
        with self.assertRaises(aa.LabelError):
            aa.parse_label_row("comilla,comilla_video_seg16s/a.mp4,25,3 4,5")

    def test_missing_field_is_rejected(self):
        with self.assertRaises(aa.LabelError):
            aa.parse_label_row("comilla,comilla_video_seg16s/a.mp4,25")

    def test_quoted_token_field_is_accepted(self):
        row = aa.parse_label_row('comilla,comilla_video_seg16s/a.mp4,25,"3 4 5"')
        self.assertEqual(row.token_ids, (3, 4, 5))

    def test_bad_token_is_rejected(self):
        with self.assertRaises(aa.LabelError):
            aa.parse_label_row("comilla,comilla_video_seg16s/a.mp4,25,3 x 5")

    def test_bad_frame_count_is_rejected(self):
        with self.assertRaises(aa.LabelError):
            aa.parse_label_row("comilla,comilla_video_seg16s/a.mp4,0,3 4 5")
        with self.assertRaises(aa.LabelError):
            aa.parse_label_row("comilla,comilla_video_seg16s/a.mp4,many,3 4 5")

    def test_label_file_reports_the_line_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.csv"
            path.write_text("comilla,a.mp4,10,1\nbad,row\n", encoding="utf-8")
            with self.assertRaises(aa.LabelError) as caught:
                aa.read_label_file(path)
            self.assertIn(":2:", str(caught.exception))


class ConvertTests(unittest.TestCase):
    def test_convert_writes_the_upstream_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            export = write_export(work / "export", [("clip_000", 25), ("clip_001", 30)])
            root = work / "tree"
            report = aa.convert_export(export, root, check_frames=False)
            self.assertTrue(report.ok, report.errors)
            self.assertEqual(report.clips, 2)

            label = root / "labels" / aa.label_name("comilla", "train")
            self.assertTrue(label.is_file())
            lines = label.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            first = aa.parse_label_row(lines[0])
            self.assertEqual(first.dataset, "comilla")
            self.assertTrue(first.rel_path.startswith("comilla_video_seg16s/"))
            self.assertEqual(first.input_length, 25)
            self.assertEqual(first.token_ids, (3, 4, 5))

            media = root / "comilla" / "comilla_video_seg16s" / "clip_000.mp4"
            self.assertTrue(media.is_file())
            text = root / "comilla" / "comilla_text_seg16s" / "clip_000.txt"
            self.assertTrue(text.is_file())

            verified = aa.verify_tree(root, label_file=label.name)
            self.assertTrue(verified.ok, [p.__dict__ for p in verified.problems])
            self.assertEqual(verified.rows, 2)

    def test_convert_refuses_a_clip_longer_than_one_segment(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            export = write_export(
                work / "export", [("short", 25), ("long", aa.MAX_SEGMENT_FRAMES + 1)]
            )
            report = aa.convert_export(export, work / "tree", check_frames=False)
            self.assertFalse(report.ok)
            self.assertEqual(len(report.errors), 1)
            self.assertIn("more than one 16 s segment", report.errors[0])
            self.assertEqual(report.clips, 1)

    def test_convert_reports_a_missing_media_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            export = write_export(work / "export", [("clip_000", 25)])
            (export / "comilla" / "comilla_video" / "clip_000.mp4").unlink()
            report = aa.convert_export(export, work / "tree", check_frames=False)
            self.assertFalse(report.ok)
            self.assertIn("missing media", report.errors[0])

    def test_convert_carries_same_stem_wavs_for_ssl(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            export = write_export(
                work / "export", [("clip_000", 25), ("clip_001", 30)], with_audio=True
            )
            root = work / "tree"
            report = aa.convert_export(export, root, check_frames=False)
            self.assertTrue(report.ok, report.errors)
            self.assertEqual(len(report.audio), 2)
            for stem in ("clip_000", "clip_001"):
                mp4 = root / "comilla" / "comilla_video_seg16s" / f"{stem}.mp4"
                # ssl_raven's PairDataset resolves audio as path[:-4] + ".wav".
                self.assertEqual(Path(str(mp4)[:-4] + ".wav"), mp4.with_suffix(".wav"))
                self.assertTrue(mp4.with_suffix(".wav").is_file())

    def test_convert_without_wavs_still_succeeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            export = write_export(work / "export", [("clip_000", 25)])
            report = aa.convert_export(export, work / "tree", check_frames=False)
            self.assertTrue(report.ok, report.errors)
            self.assertEqual(report.audio, [])

    def test_convert_move_mode_moves_the_wav_too(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            export = write_export(work / "export", [("clip_000", 25)], with_audio=True)
            report = aa.convert_export(export, work / "tree", copy=False, check_frames=False)
            self.assertTrue(report.ok, report.errors)
            self.assertEqual(len(report.audio), 1)
            self.assertFalse(
                (export / "comilla" / "comilla_video" / "clip_000.wav").exists()
            )

    def test_convert_without_an_export_directory_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = aa.convert_export(Path(tmp) / "nothing", Path(tmp) / "tree")
            self.assertFalse(report.ok)
            self.assertIn("no labels directory", report.errors[0])


class VerifyTests(unittest.TestCase):
    def test_missing_media_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels = root / "labels"
            labels.mkdir(parents=True)
            (labels / aa.label_name("comilla", "train")).write_text(
                "comilla,comilla_video_seg16s/gone.mp4,10,1 2\n", encoding="utf-8"
            )
            report = aa.verify_tree(root, label_file=aa.label_name("comilla", "train"))
            self.assertFalse(report.ok)
            self.assertIn("missing media", report.problems[0].reason)

    def test_rel_path_outside_the_video_dir_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels = root / "labels"
            labels.mkdir(parents=True)
            (labels / aa.label_name("comilla", "train")).write_text(
                "comilla,comilla_video/clip.mp4,10,1 2\n", encoding="utf-8"
            )
            report = aa.verify_tree(root, label_file=aa.label_name("comilla", "train"))
            self.assertFalse(report.ok)
            reasons = [problem.reason for problem in report.problems]
            self.assertTrue(any("rel_path" in reason for reason in reasons), reasons)


class UpstreamNamingTests(unittest.TestCase):
    def test_names_follow_upstream(self):
        self.assertEqual(
            aa.label_name("comilla", "train"),
            "comilla_train_transcript_lengths_seg16s.csv",
        )
        self.assertEqual(aa.video_dirname("comilla"), "comilla_video_seg16s")
        self.assertEqual(aa.text_dirname("comilla"), "comilla_text_seg16s")

    def test_upstream_geometry(self):
        self.assertEqual(aa.STORED_CROP_HW, (96, 96))
        self.assertEqual(aa.LOAD_CROP_HW, (88, 88))
        self.assertEqual(aa.MAX_SEGMENT_FRAMES, 400)
        self.assertEqual(PRODUCTION_CROP_HW, (96, 96))
        self.assertEqual(LOAD_CROP_HW, (88, 88))


class PilotLabelParsingTests(unittest.TestCase):
    def test_pilot_parser_matches_the_upstream_schema(self):
        dataset, rel_path, frames, tokens = parse_label_line(
            "comilla,comilla_video_seg16s/a.mp4,25,3 4 5"
        )
        self.assertEqual(dataset, "comilla")
        self.assertEqual(rel_path, "comilla_video_seg16s/a.mp4")
        self.assertEqual(frames, 25)
        self.assertEqual(tokens, (3, 4, 5))

    def test_pilot_parser_rejects_a_fifth_field(self):
        with self.assertRaises(ValueError):
            parse_label_line("comilla,comilla_video_seg16s/a.mp4,25,3 4,5")


class PilotReadsAConvertedTreeTests(unittest.TestCase):
    def test_inspect_root_accepts_a_converted_tree(self):
        from training.crops import inspect_root

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            export = write_export(work / "export", [("clip_000", 25), ("clip_001", 30)])
            root = work / "tree"
            report = aa.convert_export(export, root, check_frames=False)
            self.assertTrue(report.ok, report.errors)
            contract = inspect_root(root, aa.label_name("comilla", "train"))
            self.assertTrue(contract.ok)
            self.assertEqual(len(contract.records), 2)
            record = contract.records[0]
            self.assertTrue(record.path.is_file())
            self.assertEqual(record.path.parent.name, "comilla_video_seg16s")
            self.assertEqual(record.input_length, 25)
            self.assertEqual(record.token_ids, (3, 4, 5))

    def test_pilot_reads_a_real_media_file(self):
        from training.crops import read_media

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.mp4"
            path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 32)
            frames, payload = read_media(path)
            self.assertEqual(frames, 0)
            self.assertEqual(len(payload), 44)


if __name__ == "__main__":
    unittest.main()
