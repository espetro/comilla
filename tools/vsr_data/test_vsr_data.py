# /// script
# requires-python = "==3.12.*"
# dependencies = ["mediapipe==1.5.0", "numpy>=2,<3", "sentencepiece>=0.2,<0.3"]
# ///
"""uv run tools/vsr_data/test_vsr_data.py

Every input is generated here: a drawn face, ffmpeg's testsrc, a fake transcript and a toy
tokenizer. The first run downloads the pinned face model. The Swift parity test needs swiftc.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import errno
import importlib.util
import json
import hashlib
import os
import math
import time
import signal
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import wave
import unittest.mock
from pathlib import Path

import cv2
import numpy as np
import sentencepiece

sys.path.insert(0, str(Path(__file__).parent))
import asr_validate as av
import archive_fetch as af
import ami_faces as amif
import archive_wave as aw
import backfill_audio as ba
import bulk_wave as bw
import candidate_filter as cf
import consolidate
import crop_video as cv
import dataset_manifest as dm
import export_history
import hours_en
import ingest_grid as ig
import ingest_ami as ia
import harvest_queue as hq
import kaggle_export as ke
import miner
import miner_config as mc
import refetch_audio as ra
import ssl_pool as sp_
import ssl_wave as sw
import peertube_fetch as pf
import wave_report as wr
import peertube_wave as pw
import pool_merge as pm
import pool_labels
import pseudo_label as pl
import ssl_captions
import trim_overhang as to
import youtube_fetch as yf

REGISTER = """## Corpora
| Dataset | License | Status |
|---|---|---|
| Fixture | self-generated | accepted |
| Maybe | unknown | candidate |
| Sound | CC0 | accepted as audio source |

## Other
| Dataset | Status |
|---|---|
| NotACorpus | accepted |
"""

SWIFT_PROBE = """
extension MouthTracker {
    static func probe(_ buffer: CVPixelBuffer, _ anchors: [SIMD2<Double>]) -> Data {
        let transform = Similarity(from: anchors, to: reference)
        return crop(buffer, center: transform.apply(anchors[2]), transform: transform)!
    }
}

var buffer: CVPixelBuffer?
CVPixelBufferCreate(nil, 320, 240, kCVPixelFormatType_32BGRA, nil, &buffer)
CVPixelBufferLockBaseAddress(buffer!, [])
let input = [UInt8](FileHandle.standardInput.readDataToEndOfFile())
let base = CVPixelBufferGetBaseAddress(buffer!)!.assumingMemoryBound(to: UInt8.self)
let stride = CVPixelBufferGetBytesPerRow(buffer!)
for y in 0..<240 {
    for x in 0..<320 {
        for c in 0..<3 { base[y * stride + x * 4 + c] = input[y * 320 + x] }
    }
}
CVPixelBufferUnlockBaseAddress(buffer!, [])
let n = CommandLine.arguments.dropFirst().map { Double($0)! }
FileHandle.standardOutput.write(MouthTracker.probe(buffer!, [[n[0], n[1]], [n[2], n[3]], [n[4], n[5]]]))
"""


def drawn_face(shift: int = 0, mouth: int = 6) -> np.ndarray:
    """A cartoon that MediaPipe accepts as a face."""
    image = np.full((480, 640, 3), 60, np.uint8)
    x = 320 + shift
    cv2.ellipse(image, (x, 240), (120, 160), 0, 0, 360, (150, 180, 225), -1)
    for eye in (x - 48, x + 48):
        cv2.ellipse(image, (eye, 200), (26, 12), 0, 0, 360, (245, 245, 245), -1)
        cv2.circle(image, (eye, 200), 10, (40, 30, 20), -1)
        cv2.ellipse(image, (eye, 180), (34, 8), 0, 180, 360, (30, 40, 60), 5)
    cv2.line(image, (x, 205), (x - 15, 265), (110, 140, 190), 4)
    cv2.line(image, (x - 15, 265), (x + 10, 268), (110, 140, 190), 4)
    cv2.ellipse(image, (x, 315), (48, 12 + mouth), 0, 0, 360, (90, 90, 180), -1)
    cv2.ellipse(image, (x, 315), (40, mouth), 0, 0, 360, (40, 30, 80), -1)
    return cv2.GaussianBlur(image, (7, 7), 2)


def encode(path: Path, images: list[np.ndarray], fps: int) -> None:
    height, width = images[0].shape[:2]
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                    "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p", str(path)],
                   input=b"".join(i.tobytes() for i in images), check=True)


def read_gray(path: Path) -> np.ndarray:
    return np.stack([frame[..., 0] for _, frame in cv.frames(path)])


class Geometry(unittest.TestCase):
    ANCHORS = np.array([[120.3, 90.1], [190.7, 101.4], [148.2, 171.9]])

    def test_centre_of_training_crop_is_the_device_crop(self):
        gray = np.random.default_rng(1).integers(0, 256, (240, 320)).astype(np.uint8)
        np.testing.assert_array_equal(cv.cut(gray, self.ANCHORS)[4:92, 4:92], cv.cut(gray, self.ANCHORS, 88))

    @unittest.skipUnless(shutil.which("swiftc"), "needs swiftc (macOS)")
    def test_crop_matches_mouth_tracker_swift(self):
        gray = np.random.default_rng(2).integers(0, 256, (240, 320)).astype(np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "main.swift"
            tracker = (cv.REPO / "Sources/Comilla/MouthTracker.swift").read_text()
            source.write_text(tracker + SWIFT_PROBE)
            binary = Path(folder) / "probe"
            subprocess.run(["swiftc", "-swift-version", "5", "-o", str(binary), str(source)], check=True)
            # The second case hangs off the frame edge.
            for anchors in (self.ANCHORS, self.ANCHORS + [130.0, 60.0]):
                swift = subprocess.run([str(binary), *map(str, anchors.ravel())], input=gray.tobytes(),
                                       capture_output=True, check=True).stdout
                expected = np.frombuffer(swift, np.uint8).reshape(88, 88).astype(int)
                # 32BGRA goes through float gray weights in Swift, so allow one level of rounding.
                self.assertLessEqual(np.abs(cv.cut(gray, anchors, 88) - expected).max(), 1)

    def test_crop_inside_fraction_scores_edge_crops_and_invalid_anchors(self):
        centered = np.array([[285.0, 180.0], [355.0, 180.0], [320.0, 300.0]])
        edge = np.array([[5.0, 180.0], [75.0, 180.0], [40.0, 300.0]])
        invalid = centered.copy()
        invalid[0, 0] = np.nan
        self.assertEqual(cv.crop_inside_fraction((640, 480), centered), 1.0)
        self.assertLess(cv.crop_inside_fraction((640, 480), edge), 0.9)
        batch = cv.crop_inside_fractions((640, 480), np.stack([centered, invalid]))
        np.testing.assert_allclose(batch, [1.0, 0.0])

    def test_window_is_trailing_and_translation_follows_the_frame(self):
        tracker = cv.Tracker()
        for i in range(20):
            smoothed = tracker.smooth(i * 0.04, self.ANCHORS + i)
        self.assertIn(len(tracker.history), (6, 7))
        np.testing.assert_allclose(smoothed, self.ANCHORS + 19)

    def test_resample_to_25_fps_and_gap(self):
        crops = [(i / 50, i) for i in range(50)]
        self.assertEqual(len(cv.resample(crops)), 25)
        with self.assertRaises(cv.Skip):
            cv.resample(crops[:10] + crops[30:])


class FaceMeasurementGeometry(unittest.TestCase):
    def measurement(self, x: float, size: float, yaw: float | None = 0.0) -> cv.FaceMeasurement:
        anchors = np.array([[x - size / 2, 100.0], [x + size / 2, 100.0], [x, 180.0]])
        return cv.FaceMeasurement(anchors=anchors, center=np.array([x, 140.0]), size=size,
                                  eye_distance=size, yaw=yaw, pitch=0.0, roll=0.0, valid=True)

    def test_rotation_pose_extracts_yaw_pitch_roll(self):
        angle = math.radians(20)
        yaw_matrix = np.array([[math.cos(angle), 0, math.sin(angle), 0], [0, 1, 0, 0],
                               [-math.sin(angle), 0, math.cos(angle), 0], [0, 0, 0, 1]])
        yaw, pitch, roll = cv.rotation_pose(yaw_matrix)
        self.assertAlmostEqual(yaw, 20, places=5)
        self.assertAlmostEqual(pitch, 0, places=5)
        self.assertAlmostEqual(roll, 0, places=5)

    def test_target_selector_tracks_by_proximity_instead_of_face_count(self):
        selector = cv.TargetSelector()
        target = self.measurement(100, 80)
        background = self.measurement(400, 30)
        self.assertIs(selector.select([target, background], 0.0), target)
        moved = self.measurement(112, 80)
        self.assertIs(selector.select([background, moved], 0.04), moved)
        self.assertIsNone(selector.select([background], 0.08))
        self.assertIs(selector.select([background], 1.2), background)
        self.assertEqual(selector.switches, 1)

    def test_mirrored_measurement_flips_image_x_eye_order_and_yaw(self):
        original = self.measurement(100, 80, yaw=-15)
        mirrored = cv.mirrored_measurement(original, 640)
        self.assertLess(mirrored.anchors[0, 0], mirrored.anchors[1, 0])
        self.assertAlmostEqual(mirrored.yaw, 15)
        self.assertAlmostEqual(mirrored.center[0], 639 - original.center[0])

    def test_pose_gate_only_rejects_when_configured(self):
        measurement = self.measurement(100, 80, yaw=30)
        self.assertTrue(cv.pose_acceptable(measurement, cv.FacePolicy()))
        self.assertFalse(cv.pose_acceptable(measurement, cv.FacePolicy(max_yaw=20)))
        self.assertTrue(cv.pose_acceptable(measurement, cv.FacePolicy(max_yaw=40)))


class InputRobustness(unittest.TestCase):
    def test_black_bars_are_trimmed(self):
        frame = np.zeros((360, 640, 3), np.uint8)
        frame[:, 160:480] = 128
        self.assertEqual(cv.picture_area(frame), (160, 0, 480, 360))

    def test_thin_bars_and_black_frames_are_left_alone(self):
        frame = np.zeros((360, 640, 3), np.uint8)
        self.assertEqual(cv.picture_area(frame), (0, 0, 640, 360))
        frame[8:352, 8:632] = 128
        self.assertEqual(cv.picture_area(frame), (0, 0, 640, 360))

    def test_quarter_turn_swaps_the_probed_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            flat, turned = Path(tmp, "flat.mp4"), Path(tmp, "turned.mp4")
            base = ["ffmpeg", "-v", "error", "-y"]
            subprocess.run(base + ["-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=1",
                                   str(flat)], check=True)
            subprocess.run(base + ["-display_rotation", "90", "-i", str(flat), "-c", "copy",
                                   str(turned)], check=True)
            self.assertEqual(cv.probe_video(flat)[:2], (320, 240))
            self.assertEqual(cv.probe_video(turned)[:2], (240, 320))


class Converter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = Path(tempfile.mkdtemp())
        cls.register = cls.folder / "register.md"
        cls.register.write_text(REGISTER)
        encode(cls.folder / "face.mp4", [drawn_face(i % 5, 4 + i % 7) for i in range(30)], 30)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(cls.folder / "face.mp4"),
                        "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-shortest",
                        "-c:v", "copy", "-c:a", "aac", str(cls.folder / "face_audio.mp4")], check=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=25",
                        "-t", "1", "-pix_fmt", "yuv420p", str(cls.folder / "noface.mp4")], check=True)
        cls.landmarks = cv.Landmarks(cv.model_path(Path.home() / ".cache" / "comilla"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder)

    def manifest(self, name: str, *rows: dict) -> Path:
        base = {"video_path": "face.mp4", "transcript": "Put red at G9, now.", "language": "en",
                "speaker_id": "s1", "license": "self-generated", "provenance_id": "Fixture", "split": "train"}
        path = self.folder / name
        path.write_text("".join(json.dumps({**base, **r}) + "\n" for r in rows))
        return path

    def test_min_crop_inside_rejects_edge_mapped_crops(self):
        class FixedLandmarks:
            def __init__(self, anchors):
                self.anchors = anchors

            def measure(self, rgb):
                return [cv.FaceMeasurement(anchors=self.anchors, center=self.anchors.mean(axis=0), size=100.0,
                                           eye_distance=70.0, yaw=0.0, pitch=0.0, roll=0.0, valid=True)]

        centered = np.array([[285.0, 180.0], [355.0, 180.0], [320.0, 300.0]])
        edge = np.array([[-30.0, 180.0], [40.0, 180.0], [5.0, 300.0]])
        policy = cv.FacePolicy(min_crop_inside=0.98)
        result = cv.crop_clip_measure(self.folder / "face.mp4", FixedLandmarks(centered), 0.9, 400, policy)
        self.assertEqual(result.stats["crop_inside_median"], 1.0)
        with self.assertRaises(cv.Skip):
            cv.crop_clip_measure(self.folder / "face.mp4", FixedLandmarks(edge), 0.9, 400, policy)

    def test_end_to_end(self):
        (self.folder / "text").write_text("PUT RED AT G9 NOW\nSET BLUE BY A2 SOON\n" * 20)
        sentencepiece.SentencePieceTrainer.train(
            input=str(self.folder / "text"), model_prefix=str(self.folder / "spm"),
            vocab_size=30, model_type="unigram", hard_vocab_limit=False, minloglevel=2)
        spm = sentencepiece.SentencePieceProcessor(model_file=str(self.folder / "spm.model"))
        (self.folder / "units.txt").write_text(
            "".join(f"{spm.IdToPiece(i)} {i + 1}\n" for i in range(spm.GetPieceSize())))
        tokenizer = cv.Tokenizer(self.folder / "spm.model", self.folder / "units.txt")
        manifest = self.manifest("ok.jsonl", {"clip_id": "good"},
                                 {"clip_id": "bad", "video_path": "noface.mp4"})
        out = self.folder / "out"
        result = cv.convert(manifest, out, landmarks=self.landmarks, tokenizer=tokenizer, register=self.register)
        self.assertEqual(result, (1, 1))
        video = read_gray(out / "fixture/fixture_video/good.mp4")
        self.assertEqual(video.shape, (25, 96, 96))  # 30 frames at 30 fps
        # The drawn lips are centred: their dark opening sits in the middle of the crop.
        self.assertLess(video[:, 44:52, 44:52].mean(), video[:, 8:16, 44:52].mean() - 40)
        self.assertEqual((out / "fixture/fixture_text/good.txt").read_text(), "PUT RED AT G9 NOW")
        dataset, path, length, ids = (out / "labels/train.csv").read_text().strip().split(",")
        self.assertEqual((dataset, path, length), ("fixture", "fixture_video/good.mp4", "25"))
        self.assertTrue(all(i.isdigit() for i in ids.split()))
        self.assertIn("one face", json.loads((out / "skipped.jsonl").read_text())["reason"])
        rows = [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()]
        self.assertEqual(rows[0]["audio"], "none")  # face.mp4 has no audio stream
        self.assertFalse((out / "fixture/fixture_video/good.wav").exists())

    def test_frames_falls_back_to_ffmpeg_when_opencv_cannot_open(self):
        class DeadCapture:
            def isOpened(self):
                return False

            def get(self, _prop):
                return 0.0

            def read(self):
                return False, None

            def release(self):
                pass

        with unittest.mock.patch("cv2.VideoCapture", return_value=DeadCapture()):
            decoded = list(cv.frames(self.folder / "face.mp4"))
        self.assertEqual(len(decoded), 30)
        self.assertEqual(decoded[0][1].shape, (480, 640, 3))
        self.assertAlmostEqual(decoded[1][0] - decoded[0][0], 1 / 30, places=3)

    def test_section_is_decoded_directly_without_a_cut_intermediate(self):
        section = self.folder / "sectioned.mp4"
        encode(section, [drawn_face(i % 3, 5 + i % 4) for i in range(75)], 25)
        manifest = self.manifest("sectioned.jsonl", {
            "clip_id": "sectioned", "video_path": "sectioned.mp4", "section": [1.0, 2.0],
        })
        out = self.folder / "out-sectioned"
        done, skipped = cv.convert(manifest, out, landmarks=self.landmarks, register=self.register)
        self.assertEqual((done, skipped), (1, 0))
        rows = [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()]
        self.assertEqual(rows[0]["frames"], 25)
        self.assertGreaterEqual(rows[0]["face_coverage"], 0.9)

    def test_cut_section_rows_do_not_apply_the_source_span_again(self):
        (self.folder / "videos").mkdir(exist_ok=True)
        encode(self.folder / "videos" / "precut.mp4",
               [drawn_face(i % 3, 5 + i % 4) for i in range(25)], 25)
        shutil.copyfile(self.folder / "videos" / "precut.mp4", self.folder / "videos" / "named.mp4")
        # One row as the fetchers wrote it before video_kind, one explicit.
        manifest = self.manifest(
            "precut.jsonl",
            {"clip_id": "precut", "video_path": "videos/precut.mp4", "section": [4156.85, 4157.85]},
            {"clip_id": "other", "video_path": "videos/named.mp4", "video_kind": "section",
             "section": [4156.85, 4157.85]})
        out = self.folder / "out-precut"
        self.assertEqual(cv.convert(manifest, out, landmarks=self.landmarks, register=self.register),
                         (2, 0))
        rows = [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()]
        self.assertEqual([r["frames"] for r in rows], [25, 25])
        self.assertEqual(rows[0]["section"], [4156.85, 4157.85])  # kept as provenance

    def test_source_rows_share_one_file_and_decode_their_own_spans(self):
        (self.folder / "downloads").mkdir(exist_ok=True)
        encode(self.folder / "downloads" / "hearing.mp4",
               [drawn_face(i % 3, 5 + i % 4) for i in range(100)], 25)
        base = {"video_path": "downloads/hearing.mp4", "video_kind": "source"}
        manifest = self.manifest("shared.jsonl",
                                 {**base, "clip_id": "first", "section": [0.0, 1.0]},
                                 {**base, "clip_id": "second", "section": [2.0, 3.5]})
        out = self.folder / "out-shared"
        self.assertEqual(cv.convert(manifest, out, landmarks=self.landmarks, register=self.register),
                         (2, 0))
        rows = [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()]
        self.assertEqual([r["frames"] for r in rows], [25, 38])

    def test_section_audio_can_come_from_a_separate_aligned_wav(self):
        section = self.folder / "sectioned-video.mp4"
        encode(section, [drawn_face(i % 3, 5 + i % 4) for i in range(75)], 25)
        aligned = self.folder / "aligned.wav"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                        "sine=frequency=440:duration=3", str(aligned)], check=True)
        manifest = self.manifest("separate-audio.jsonl", {
            "clip_id": "separate-audio", "video_path": "sectioned-video.mp4",
            "audio_path": "aligned.wav", "section": [1.0, 2.0],
        })
        out = self.folder / "out-separate-audio"
        done, skipped = cv.convert(manifest, out, landmarks=self.landmarks, register=self.register)
        self.assertEqual((done, skipped), (1, 0))
        rows = [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()]
        self.assertEqual(rows[0]["audio"], "flac")
        wav = out / "fixture/fixture_video/separate-audio.flac"
        self.assertTrue(wav.is_file())
        probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                "-of", "csv=p=0", str(wav)], capture_output=True, text=True, check=True)
        self.assertAlmostEqual(float(probe.stdout.strip()), 1.0, delta=0.08)

    def test_audio_track_is_kept_as_same_stem_flac(self):
        manifest = self.manifest("audio.jsonl", {"clip_id": "talk", "video_path": "face_audio.mp4"})
        out = self.folder / "out-audio"
        self.assertEqual(cv.convert(manifest, out, landmarks=self.landmarks, register=self.register),
                         (1, 0))
        wav = out / "fixture/fixture_video/talk.flac"
        self.assertTrue(wav.is_file())
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                                "-show_entries", "stream=sample_rate,channels",
                                "-of", "csv=p=0", str(wav)], capture_output=True, text=True,
                               check=True).stdout.strip()
        self.assertEqual(probe.split(","), ["16000", "1"])
        duration = float(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(wav)], capture_output=True, text=True, check=True).stdout)
        self.assertAlmostEqual(duration, 25 / 25, delta=0.1)  # 25 frames at 25 fps
        row = json.loads((out / "manifest.jsonl").read_text())
        self.assertEqual(row["audio"], "flac")

    def test_flac_write_survives_a_short_final_audio_frame(self):
        source = self.folder / "tone.webm"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                        "sine=frequency=440:duration=30", "-c:a", "libopus", str(source)], check=True)
        out = self.folder / "tone.flac"
        cv.write_audio(source, out, 13.032, 3.0)
        probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                "-of", "csv=p=0", str(out)], capture_output=True, text=True, check=True)
        self.assertAlmostEqual(float(probe.stdout.strip()), 3.0, delta=0.08)

    def test_av1_round_trip_is_decodable_and_compact(self):
        base = np.linspace(30, 220, 96, dtype=np.uint8)[None, :]
        frame = np.repeat(base, 96, axis=0)
        crops = np.stack([np.roll(frame, index, axis=1) for index in range(5)])
        out = self.folder / "av1.mp4"
        cv.write_video(out, crops)
        decoded = read_gray(out)
        self.assertEqual(decoded.shape, crops.shape)
        self.assertLess(np.abs(decoded.astype(int) - crops.astype(int)).mean(), 2.0)
        self.assertLess(out.stat().st_size, crops.nbytes // 10)
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(out)],
                               capture_output=True, text=True, check=True)
        self.assertEqual(probe.stdout.strip(), "av1")
        self.assertTrue(cv.is_pre_cropped(out))

    def test_provenance_gate(self):
        for row in ({"provenance_id": "Maybe"}, {"provenance_id": "Unknown"},
                    {"provenance_id": "Sound"},
                    {"provenance_id": "NotACorpus"}, {"video_path": None}, {"speaker_id": "a,b"}):
            with self.subTest(row), self.assertRaises(SystemExit):
                cv.load_manifest(self.manifest("bad.jsonl", row), self.register)

    def test_resume_does_not_need_deleted_sources(self):
        out = self.folder / "resume"
        cv.convert(self.manifest("resume.jsonl", {"clip_id": "good"}), out,
                   landmarks=self.landmarks, register=self.register)
        first = json.loads((out / "manifest.jsonl").read_text())
        original = self.folder / "face.mp4"
        original.rename(self.folder / "face-away.mp4")
        try:
            done, skipped = cv.convert(
                self.manifest("resume.jsonl", {"clip_id": "good"},
                              {"clip_id": "new", "video_path": "face-away.mp4"}),
                out, landmarks=self.landmarks, register=self.register)
        finally:
            (self.folder / "face-away.mp4").rename(original)
        self.assertEqual((done, skipped), (2, 0))
        self.assertEqual((out / "manifest.jsonl").read_text().count("\n"), 2)
        skipped_path = out / "skipped.jsonl"
        skipped_text = skipped_path.read_text() if skipped_path.is_file() else ""
        self.assertEqual([json.loads(line) for line in skipped_text.splitlines() if line.strip()], [])
        self.assertTrue(first["crop_path"])

    def test_real_register_parses(self):
        statuses = cv.corpus_statuses(cv.REGISTER)
        for name in ("GRID", "AMI Meeting Corpus", "Lombard GRID", "DeepLips"):
            self.assertTrue(statuses[name].startswith("accepted"), name)
        self.assertEqual(statuses[export_history.PROVENANCE_ID], "candidate")


class AmiIngest(unittest.TestCase):
    def fixture_tree(self, folder: Path) -> Path:
        annot = folder / "annotations" / "manual"
        (annot / "corpusResources").mkdir(parents=True)
        (annot / "words").mkdir()
        (annot / "segments").mkdir()
        (annot / "movement").mkdir()
        (annot / "corpusResources" / "meetings.xml").write_text("""<root>
          <meeting observation="ES2002a">
            <speaker nxt_agent="A" camera="Closeup1"/>
            <speaker nxt_agent="B" camera="Closeup4"/>
            <speaker nxt_agent="C" camera="Closeup2"/>
            <speaker nxt_agent="D" camera="Closeup3"/>
          </meeting>
          <meeting observation="ES2002d">
            <speaker nxt_agent="A" camera="Closeup3"/>
            <speaker nxt_agent="B" camera="Closeup4"/>
            <speaker nxt_agent="C" camera="Closeup1"/>
            <speaker nxt_agent="D" camera="Closeup2"/>
          </meeting>
        </root>""", encoding="utf-8")
        for meeting in ("ES2002a", "ES2002d"):
            for camera in range(1, 5):
                video = folder / "video" / meeting / f"{meeting}.Closeup{camera}.avi"
                video.parent.mkdir(parents=True, exist_ok=True)
                video.write_bytes(b"video")
            for letter in "ABCD":
                (annot / "words" / f"{meeting}.{letter}.words.xml").write_text(
                    '<root><w starttime="1.0" endtime="1.4">hello</w>'
                    '<w starttime="1.4" endtime="1.9">there</w></root>', encoding="utf-8")
                (annot / "segments" / f"{meeting}.{letter}.segments.xml").write_text(
                    '<root><segment transcriber_start="1.0" transcriber_end="1.9"/></root>',
                    encoding="utf-8")
        return annot

    def test_parse_camera_map_uses_meeting_specific_assignments(self):
        with tempfile.TemporaryDirectory() as tmp:
            annot = self.fixture_tree(Path(tmp))
            mapping = ia.parse_camera_map(annot / "corpusResources" / "meetings.xml")
        self.assertEqual(mapping["ES2002a"]["B"], 4)
        self.assertEqual(mapping["ES2002a"]["C"], 2)
        self.assertEqual(mapping["ES2002d"]["A"], 3)
        self.assertEqual(mapping["ES2002d"]["C"], 1)

    def test_build_manifest_points_each_speaker_at_the_metadata_camera(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.fixture_tree(folder)
            rows = ia.build_manifest(folder, ["ES2002a", "ES2002d"])
        by_speaker = {row["speaker_id"]: row["video_path"] for row in rows}
        self.assertIn("ES2002a.Closeup4.avi", by_speaker["ES2002a_B"])
        self.assertIn("ES2002a.Closeup2.avi", by_speaker["ES2002a_C"])
        self.assertIn("ES2002d.Closeup3.avi", by_speaker["ES2002d_A"])
        self.assertIn("ES2002d.Closeup1.avi", by_speaker["ES2002d_C"])
        self.assertTrue(all(row["transcript"] == "hello there" for row in rows))

    def test_cut_row_writes_only_the_canonical_av1_flac_section(self):
        row = {"clip_id": "ES2002a_A_u0001p1", "speaker_id": "ES2002a_A",
               "video_path": "/tmp/source.avi", "section": [1.0, 2.0], "transcript": "hello"}
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            Path(cmd[-1]).parent.mkdir(parents=True, exist_ok=True)
            Path(cmd[-1]).write_bytes(b"section")
            return subprocess.CompletedProcess(cmd, 0)

        with tempfile.TemporaryDirectory() as tmp:
            with unittest.mock.patch.object(ia.subprocess, "run", fake_run):
                cut = ia.cut_row(row, Path(tmp))
            self.assertEqual(len(calls), 1)
            command = calls[0]
            self.assertIn("libsvtav1", command)
            self.assertIn("flac", command)
            self.assertNotIn("libx264", command)
            self.assertTrue(command[-1].endswith(".mkv"))
            self.assertTrue(cut["video_path"].endswith(".mkv"))
            self.assertFalse((Path(tmp) / "sections" / "ES2002a_A_u0001p1.mp4").exists())

    def test_parse_movements(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.xml"
            path.write_text('<root><movement starttime="2" endtime="5" type="off_camera"/>'
                            '<movement starttime="5" endtime="8" type="sit"/></root>', encoding="utf-8")
            rows = ia.parse_movements(path)
        self.assertEqual([(r["start"], r["end"], r["type"]) for r in rows], [(2.0, 5.0, "off_camera"), (5.0, 8.0, "sit")])


class AmiFaceResegmentation(unittest.TestCase):
    def test_scan_shards_are_round_robin_not_hash_clustered(self):
        units = [{"meeting": f"m{i // 4}", "speaker": letter}
                 for i, letter in enumerate("ABCD" * 4)]
        shards = [amif.shard_units(units, (i, 4)) for i in range(4)]
        self.assertEqual([len(shard) for shard in shards], [4, 4, 4, 4])
        self.assertEqual([unit["speaker"] for unit in shards[0]], list("AAAA"))

    def test_close_holes_only_bridges_short_internal_dropouts(self):
        times = np.arange(20, dtype=np.float32) * 0.04
        valid = np.ones(20, dtype=bool)
        valid[3:7] = False  # 0.16 s between surrounding valid frames
        valid[12:19] = False  # long hole at the end
        closed = amif.close_holes(times, valid)
        self.assertTrue(closed[3:7].all())
        self.assertFalse(closed[12:19].any())

    def test_pose_gate_rejects_crops_that_leave_the_source_frame(self):
        times = np.arange(3, dtype=np.float32)
        centered = np.array([[285.0, 180.0], [355.0, 180.0], [320.0, 300.0]], dtype=np.float32)
        edge = np.array([[-30.0, 180.0], [40.0, 180.0], [5.0, 300.0]], dtype=np.float32)
        trace = {
            "time": times,
            "target_valid": np.ones(3, dtype=bool),
            "anchors": np.stack([centered, edge, centered]),
            "yaw": np.zeros(3, dtype=np.float32),
            "pitch": np.zeros(3, dtype=np.float32),
            "eye_distance": np.full(3, 20.0, dtype=np.float32),
        }
        valid = amif.pose_gate(trace, [], max_yaw=40, max_pitch=35, min_eye_px=12,
                               min_crop_inside=0.98, frame_size=(640, 480))
        self.assertEqual(valid.tolist(), [True, False, True])

    def test_pose_gate_uses_hard_movement_exclusions_and_stricter_notes(self):
        times = np.arange(4, dtype=np.float32)
        trace = {
            "time": times,
            "target_valid": np.ones(4, dtype=bool),
            "yaw": np.array([10.0, 30.0, 10.0, 30.0], dtype=np.float32),
            "pitch": np.zeros(4, dtype=np.float32),
            "eye_distance": np.full(4, 20.0, dtype=np.float32),
        }
        movements = [
            {"start": 0.0, "end": 1.0, "type": "sit"},
            {"start": 1.0, "end": 2.0, "type": "take_notes"},
            {"start": 2.0, "end": 4.0, "type": "off_camera"},
        ]
        valid = amif.pose_gate(trace, movements, max_yaw=40, max_pitch=35, min_eye_px=12)
        self.assertEqual(valid.tolist(), [True, False, False, False])
        self.assertFalse(valid[2])  # off_camera wins even when the detector sees a face

    def test_scan_and_resegment_one_generated_closeup(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            annot = AmiIngest().fixture_tree(folder)
            video = folder / "video" / "ES2002a" / "ES2002a.Closeup1.avi"
            video.unlink()
            encode(video, [drawn_face(i % 3, 5 + i % 4) for i in range(50)], 25)
            unit = {"meeting": "ES2002a", "speaker": "A", "camera": 1, "video": video}
            landmarks = cv.Landmarks(cv.model_path(Path.home() / ".cache" / "comilla"))
            result = amif.scan_unit(unit, folder, landmarks)
            self.assertEqual(result["status"], "scanned", result)
            trace_path, _ = amif.trace_paths(folder, "ES2002a", "A")
            with np.load(trace_path) as trace:
                self.assertEqual(int(trace["format_version"][0]), amif.TRACE_VERSION)
                self.assertIn("mouth_open", trace.files)
                arrays = {name: trace[name] for name in trace.files}
            arrays["format_version"][:] = 1
            np.savez_compressed(trace_path, **arrays)
            self.assertEqual(amif.scan_unit(unit, folder, landmarks)["status"], "scanned")
            with np.load(trace_path) as trace:
                self.assertEqual(int(trace["format_version"][0]), amif.TRACE_VERSION)
                arrays = {name: trace[name] for name in trace.files}

            rows, stats = amif.resegment(folder, ["ES2002a"], min_eye_px=12, min_clip_s=0.8)
            self.assertTrue(rows, stats)
            row = next(row for row in rows if row["speaker_id"] == "ES2002a_A")
            self.assertEqual(row["transcript"], "hello there")
            self.assertEqual(row["section"], [1.0, 1.9])
            self.assertIn("ES2002a.Closeup1.avi", row["video_path"])
            self.assertIn("trace_yaw_median", row)
            self.assertIn("trace_mouth_open_p90", row)

            arrays["mouth_open"][:] = 0.0
            np.savez_compressed(trace_path, **arrays)
            occluded, occluded_stats = amif.resegment(folder, ["ES2002a"], min_eye_px=12, min_clip_s=0.8)
            self.assertFalse(occluded)
            self.assertGreater(next(s for s in occluded_stats if s["unit"] == "ES2002a_A")["mouth_low_rows"], 0)


class SslPrepare(unittest.TestCase):
    """ops/vsr_train/ssl_prepare.py pairing for already-cropped mouth videos."""

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            "ssl_prepare", Path(__file__).resolve().parents[2] / "ops" / "vsr_train" / "ssl_prepare.py")
        cls.sp = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.sp
        spec.loader.exec_module(cls.sp)
        cls.folder = Path(tempfile.mkdtemp())
        cls.crops = (np.arange(50 * 96 * 96, dtype=np.uint16).reshape(50, 96, 96) % 256).astype(np.uint8)
        cv.write_video(cls.folder / "crop.mp4", cls.crops)
        with wave.open(str(cls.folder / "crop.wav"), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(b"\0\0" * 16000 * 2)  # exactly the 50 frames' 2.0 s
        encode(cls.folder / "full.mp4", [drawn_face(0, 6) for _ in range(25)], 25)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder)

    def test_is_pre_cropped_tells_square_crops_from_full_frames(self):
        self.assertTrue(cv.is_pre_cropped(self.folder / "crop.mp4"))
        self.assertFalse(cv.is_pre_cropped(self.folder / "full.mp4"))
        self.assertFalse(cv.is_pre_cropped(self.folder / "missing.mp4"))

    def test_pre_cropped_clip_returns_25fps_crops_without_face_detection(self):
        out, coverage, _ = cv.pre_cropped_clip(self.folder / "crop.mp4", 400)
        self.assertEqual(coverage, 1.0)
        self.assertEqual(out.shape[1:], (96, 96))
        self.assertEqual(len(out), 50)
        difference = np.abs(out.astype(int) - self.crops.astype(int))
        self.assertLess(difference.mean(), 0.5)  # canonical AV1 q30 is lossy but visually close
        self.assertLessEqual(difference.max(), 4)

    def test_pair_audio_reencodes_a_matching_legacy_sibling_wav_to_flac(self):
        target = self.folder / "out" / "clip.flac"
        self.sp.pair_audio(self.folder / "crop.mp4", target, 0.0, 2.0, True)
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                                "-show_entries", "stream=codec_name,sample_rate,channels",
                                "-of", "csv=p=0", str(target)], capture_output=True, text=True, check=True)
        self.assertEqual(probe.stdout.strip(), "flac,16000,1")

    def test_pair_audio_rejects_a_duration_mismatch(self):
        with self.assertRaises(cv.Skip):
            self.sp.pair_audio(self.folder / "crop.mp4", self.folder / "out" / "clip.flac",
                               0.0, 3.0, True)

    def test_pair_audio_without_sibling_extracts_from_the_video(self):
        clip = self.folder / "nosib.mp4"
        clip.write_bytes((self.folder / "crop.mp4").read_bytes())
        # crop.mp4 has no audio stream, so extraction must fail loudly, not silently.
        with self.assertRaises(OSError):
            self.sp.pair_audio(clip, self.folder / "out" / "nosib.flac", 0.0, 2.0, True)


class BackfillAudio(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = Path(tempfile.mkdtemp())
        cls.landmarks = cv.Landmarks(cv.model_path(Path.home() / ".cache" / "comilla"))
        encode(cls.folder / "face_audio.mp4",
               [drawn_face(i % 5, 4 + i % 7) for i in range(30)], 30)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(cls.folder / "face_audio.mp4"),
                        "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-shortest",
                        "-c:v", "copy", "-c:a", "aac", str(cls.folder / "section.mp4")], check=True)
        encode(cls.folder / "face_only.mp4",
               [drawn_face(i % 5, 4 + i % 7) for i in range(30)], 30)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder)

    def pair(self, name: str, work_rows: list[dict], accepted: list[dict]):
        work, batch = self.folder / f"{name}-work", self.folder / f"{name}-batch"
        (work / "videos").mkdir(parents=True)
        (work / "videos" / "section.mp4").write_bytes((self.folder / "section.mp4").read_bytes())
        (work / "videos" / "face_only.mp4").write_bytes((self.folder / "face_only.mp4").read_bytes())
        (work / "manifest.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in work_rows))
        if accepted is not None:
            batch.mkdir(parents=True, exist_ok=True)
            (batch / "manifest.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in accepted))
        return work, batch

    @staticmethod
    def work_row(clip_id: str, video: str = "videos/section.mp4") -> dict:
        return {"clip_id": clip_id, "video_path": video, "transcript": "hello there",
                "language": "en", "speaker_id": "s1", "license": "self-generated",
                "provenance_id": "Fixture", "split": "train"}

    def test_pending_section_gets_speculative_flac(self):
        work, batch = self.pair("pend", [self.work_row("pend-1")], [])
        report: list[dict] = []
        counts = ba.backfill_pair(work, batch, self.landmarks, report)
        self.assertEqual(counts["pending"], 1)
        wav = batch / "fixture/fixture_video/pend-1.flac"
        self.assertTrue(wav.is_file())
        self.assertEqual(report[0]["status"], "written")
        # Rerun is a no-op.
        counts = ba.backfill_pair(work, batch, self.landmarks, [])
        self.assertEqual(counts["present"], 1)

    def test_accepted_crop_gets_exact_length_flac(self):
        work, batch = self.pair(
            "acc",
            [self.work_row("acc-1"), self.work_row("mute-1", "videos/face_only.mp4")],
            [{"clip_id": "acc-1", "crop_path": "fixture/fixture_video/acc-1.mp4", "frames": 25},
             {"clip_id": "mute-1", "crop_path": "fixture/fixture_video/mute-1.mp4", "frames": 25}])
        crops = batch / "fixture/fixture_video"
        crops.mkdir(parents=True)
        for clip in ("acc-1", "mute-1"):
            cv.write_video(crops / f"{clip}.mp4",
                           np.zeros((25, 96, 96), np.uint8))
        report: list[dict] = []
        counts = ba.backfill_pair(work, batch, self.landmarks, report)
        self.assertEqual(counts["accepted"], 1)
        self.assertEqual(counts["no_audio"], 1)
        duration = float(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(crops / "acc-1.flac")],
            capture_output=True, text=True, check=True).stdout)
        self.assertAlmostEqual(duration, 1.0, delta=0.1)
        self.assertFalse((crops / "mute-1.flac").exists())

    def test_no_face_section_is_marked_not_fatal(self):
        work, batch = self.pair("noface", [self.work_row("nf-1", "videos/missing.mp4")], [])
        (work / "videos" / "missing.mp4").write_bytes(b"")  # unreadable: Skip, not crash
        report: list[dict] = []
        counts = ba.backfill_pair(work, batch, self.landmarks, report)
        # An empty file fails inside frames(); either way it is counted, not raised.
        self.assertIn(counts["no_face"] + counts["error"], (1,))
        self.assertEqual(len(report), 1)


class YoutubeFetch(unittest.TestCase):
    JSON3 = json.dumps({"events": [
        {"tStartMs": 0, "dDurationMs": 0, "segs": []},
        {"tStartMs": 1000, "dDurationMs": 2000, "segs": [{"utf8": "hello "}, {"utf8": "world"}]},
        {"tStartMs": 3200, "dDurationMs": 1500, "segs": [{"utf8": "again\n"}]},
        {"tStartMs": 9000, "dDurationMs": 3000, "segs": [{"utf8": "later clip"}]},
    ]})

    VTT = """WEBVTT

00:00:01.000 --> 00:00:03.000
<i>hello world</i>

00:00:05.500 --> 00:00:07.000
second cue
"""

    def test_parse_json3(self):
        cues = yf.parse_json3(self.JSON3)
        self.assertEqual([(c.start, c.end, c.text) for c in cues],
                         [(1.0, 3.0, "hello world"), (3.2, 4.7, "again"), (9.0, 12.0, "later clip")])

    def test_parse_vtt(self):
        cues = yf.parse_vtt(self.VTT)
        self.assertEqual([(c.start, c.end, c.text) for c in cues],
                         [(1.0, 3.0, "hello world"), (5.5, 7.0, "second cue")])

    def test_windows_group_and_pad(self):
        cues = yf.parse_json3(self.JSON3)
        windows = yf.windows_from_cues(cues, min_s=4.0, max_s=14.0)
        # First two cues are 0.2 s apart and merge into one ~4.45 s window; the third is separate.
        self.assertEqual(len(windows), 1)  # "later clip" is only 3.3 s < min_s
        self.assertAlmostEqual(windows[0].start, 0.7)
        self.assertAlmostEqual(windows[0].end, 5.0)
        self.assertEqual(windows[0].text, "hello world again")

    def test_rolling_captions_end_where_the_next_line_starts(self):
        # YouTube auto captions: each line stays up while the next one is being spoken,
        # with a newline-only event in between.
        def event(start, end, text):
            return {"tStartMs": start, "dDurationMs": end - start, "segs": [{"utf8": text}]}

        cues = yf.parse_json3(json.dumps({"events": [
            event(10000, 16500, "one two"), event(13990, 16500, "\n"),
            event(14000, 21000, "three four"), event(18000, 25000, "five six"),
            event(22000, 26000, "seven eight")]}))
        windows = yf.windows_from_cues(cues, min_s=5.0, max_s=9.0)
        self.assertEqual([(w.start, round(w.end, 2), w.text) for w in windows if w.text == "one two three four"],
                         [(9.7, 18.05, "one two three four")])
        # The following window must not reach back into the previous line.
        self.assertIn((18.0, 26.3, "five six seven eight"),
                      [(w.start, round(w.end, 2), w.text) for w in windows])

    def test_padding_stays_inside_the_gap_between_manual_captions(self):
        cues = [yf.Cue(0.0, 3.9, "before"), yf.Cue(4.0, 8.0, "first"),
                yf.Cue(8.1, 11.0, "second"), yf.Cue(11.1, 12.0, "after")]
        windows = yf.windows_from_cues(cues, min_s=6.0, max_s=7.0)
        self.assertEqual([(w.start, round(w.end, 2), w.text) for w in windows],
                         [(3.9, 11.15, "first second")])

    def test_cues_starting_together_do_not_clamp_each_other(self):
        cues = [yf.Cue(2.0, 8.0, "speaker one"), yf.Cue(2.0, 8.0, "speaker two")]
        windows = yf.windows_from_cues(cues, min_s=5.0)
        self.assertEqual([(w.start, w.end, w.text) for w in windows],
                         [(1.7, 8.3, "speaker one speaker two")])

    def test_license_and_language_gates(self):
        row = {"license": "Creative Commons Attribution license (reuse allowed)",
               "transcription_language": "en", "original_language": "en"}
        self.assertTrue(yf.license_ok(row))
        self.assertTrue(yf.language_ok(row, "en"))
        self.assertFalse(yf.language_ok({**row, "transcription_language": "de"}, "en"))
        self.assertFalse(yf.language_ok({**row, "original_language": "de"}, "en"))
        self.assertTrue(yf.language_ok({**row, "original_language": "de"}, "en",
                                       strict_original=False))
        self.assertFalse(yf.license_ok({**row, "license": "Standard YouTube License"}))

    def test_pick_caption_track_prefers_manual_and_json3(self):
        info = {"subtitles": {"en": [{"ext": "vtt"}]},
                "automatic_captions": {"en": [{"ext": "json3"}, {"ext": "vtt"}], "de": [{"ext": "vtt"}]}}
        self.assertEqual(yf.pick_caption_track(info, "en"), ("subs", "vtt"))
        self.assertEqual(yf.pick_caption_track({"automatic_captions": info["automatic_captions"]}, "en"),
                         ("auto", "json3"))
        self.assertIsNone(yf.pick_caption_track(info, "es"))

    def test_storyboard_tiles_only_fetches_overlapping_fragments(self):
        sheet = np.zeros((10, 20, 3), dtype=np.uint8)  # 2 tiles of 10x10
        ok, encoded = cv2.imencode(".jpg", sheet)
        self.assertTrue(ok)
        payload = encoded.tobytes()

        class FakeResponse:
            def read(self):
                return payload

        frags = [{"url": f"http://x/{i}.jpg", "duration": 20.0} for i in range(3)]
        info = {"formats": [{"format_id": "sb0", "width": 10, "height": 10,
                             "rows": 1, "columns": 2, "fps": 0.1,
                             "fragments": frags}]}
        windows = [yf.Window(0.0, 5.0, "a"), yf.Window(45.0, 55.0, "b")]
        fetched = []

        def fake_urlopen(url, timeout=30):
            fetched.append(url)
            return FakeResponse()

        with unittest.mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            gathered = yf.storyboard_tiles(info, windows)
        self.assertIsNotNone(gathered)
        tiles, step = gathered
        # frag0 [0,20) overlaps window a's widened span; frag2 [40,60) overlaps b's.
        self.assertEqual(fetched, ["http://x/0.jpg", "http://x/2.jpg"])
        self.assertEqual(len(tiles), 4)
        self.assertAlmostEqual(step, 10.0)
        self.assertEqual([t for t, _ in tiles], [0.0, 10.0, 40.0, 50.0])

    def test_storyboard_face_scores_none_without_storyboard(self):
        scores = yf.storyboard_face_scores({}, [yf.Window(0.0, 5.0, "a")],
                                           Path(tempfile.gettempdir()))
        self.assertEqual(scores, {0: None})

    def test_prefilter_skip_only_when_every_window_scores_low(self):
        self.assertTrue(yf.prefilter_skip({0: 0.0, 1: 0.1, 2: 0.05}, 0.34))
        self.assertFalse(yf.prefilter_skip({0: 0.0, 1: 0.5}, 0.34))
        self.assertFalse(yf.prefilter_skip({0: 0.0, 1: None}, 0.34))
        self.assertFalse(yf.prefilter_skip({}, 0.34))


class FakeYtdlp:
    """Stands in for run_ytdlp: serves one video's info, captions and sections, and records calls."""

    def __init__(self, block: str = ""):
        self.calls, self.block = [], block

    def __call__(self, args, timeout=600):
        self.calls.append(args)
        if self.block:
            return subprocess.CompletedProcess(args, 1, "", f"WARNING: x\nERROR: [youtube] v: {self.block}")
        if "-J" in args:
            info = {"duration": 60, "subtitles": {"es": [{"ext": "json3"}]}}
            return subprocess.CompletedProcess(args, 0, json.dumps(info), "")
        template = args[args.index("-o") + 1]
        if "--write-subs" in args:
            events = [{"tStartMs": s, "dDurationMs": 8000, "segs": [{"utf8": "una frase"}]}
                      for s in (1000, 20000)]
            Path(template).parent.joinpath("vid.es.json3").write_text(json.dumps({"events": events}))
        else:
            for i, arg in enumerate(args):
                if arg == "--download-sections":
                    start = float(args[i + 1].lstrip("*").split("-")[0])
                    Path(template.replace("%(section_start)s", str(start))
                         .replace("%(ext)s", "mp4")).write_bytes(b"video")
        return subprocess.CompletedProcess(args, 0, "", "")


class HarvestQueue(unittest.TestCase):
    ROW = {"video_id": "vid", "channel_id": "chan", "license": "Creative Commons Attribution",
           "transcription_language": "es", "original_language": "es"}

    def fetch(self, work: Path, ytdlp: FakeYtdlp, prefilter: float | None = None) -> dict:
        args = argparse.Namespace(
            lang="es", allow_original_mismatch=False, min_s=5.0, max_s=14.0, sleep=(0, 0),
            windows_per_video=3, format="b", split="train", cache_dir=work / "cache",
            face_prefilter=prefilter, model_cache=Path(tempfile.gettempdir()))
        with unittest.mock.patch.object(yf, "run_ytdlp", ytdlp):
            return yf.fetch_row(dict(self.ROW), work / "w", args, __import__("random").Random(0))

    def test_one_extraction_one_section_call_then_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = FakeYtdlp()
            report = self.fetch(Path(tmp), first)
            self.assertEqual((report["status"], report["clips"]), ("done", 2))
            self.assertEqual(len(first.calls), 3)  # -J, captions, both sections
            self.assertEqual(first.calls[2].count("--download-sections"), 2)
            self.assertIn("--load-info-json", first.calls[2])
            self.assertEqual(set(report["timings_s"]), {"info", "captions", "sections"})
            for video in (Path(tmp) / "w" / "videos").glob("*.mp4"):
                video.unlink()  # as after a crop
            second = FakeYtdlp()
            report = self.fetch(Path(tmp), second)
            self.assertEqual((report["clips"], report["cache_hits"]), (2, 2))
            self.assertFalse(any("--download-sections" in c or "-J" in c for c in second.calls))

    def test_face_prefilter_skips_only_on_positive_low_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            for scores, expected in (({0: 0.0, 1: 0.02}, "skipped"),
                                     ({0: 0.0, 1: 0.5}, "done"),
                                     ({0: None, 1: None}, "done")):
                with self.subTest(scores=scores), \
                        unittest.mock.patch.object(yf, "storyboard_face_scores",
                                                    return_value=scores):
                    ytdlp = FakeYtdlp()
                    report = self.fetch(Path(tmp) / str(expected) / str(scores), ytdlp,
                                        prefilter=0.1)
                    self.assertEqual(report["status"], expected)
                    self.assertIn("prefilter", report)
                    self.assertEqual(any("--download-sections" in c for c in ytdlp.calls),
                                     expected == "done")

    def test_block_is_not_a_video_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            for message, kind in (("Please sign in. This helps protect our community.", "bot_check"),
                                  ("HTTP Error 429: Too Many Requests", "rate_limited")):
                with self.assertRaises(yf.Blocked) as caught:
                    self.fetch(Path(tmp), FakeYtdlp(message))
                self.assertEqual(caught.exception.kind, kind)
            report = self.fetch(Path(tmp), FakeYtdlp("Video unavailable"))
            self.assertIn("Video unavailable", report["reason"])

    def test_ledger_backs_off_then_gives_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = hq.Ledger(Path(tmp) / "h.sqlite")
            self.assertEqual(ledger.add([self.ROW, self.ROW]), 1)
            self.assertIsNotNone(ledger.claim(0))
            failure = {"video_id": "vid", "status": "failed", "reason": "gone"}
            ledger.settle_fetch(dict(failure), now=0, max_attempts=2, backoff_s=10)
            self.assertIsNone(ledger.claim(9))
            self.assertIsNotNone(ledger.claim(10))
            ledger.settle_fetch(dict(failure), now=10, max_attempts=2, backoff_s=10)
            self.assertEqual(ledger.count("failed"), 1)
            self.assertIn("gone", hq.report_text(ledger))

    def test_diagnose(self):
        spanish = "es que la verdad es que no se puede con los de la calle"
        base = {"verdict": "reject", "language": "es", "caption": spanish, "reasons": ["text_mismatch"],
                "caption_words": 13, "asr_words": 13, "asr_text": spanish}
        self.assertEqual(hq.diagnose(base), "word_differences_large")
        english = "and the truth is that you can not do this with them"
        self.assertEqual(hq.diagnose({**base, "asr_text": english}), "asr_language_drift")
        self.assertEqual(hq.diagnose({**base, "caption": english, "asr_text": english}),
                         "caption_other_language")
        self.assertEqual(hq.diagnose({**base, "asr_words": 3, "asr_text": "vale"}), "asr_heard_much_less")
        self.assertEqual(hq.diagnose({**base, "reasons": ["no_speech"]}), "no_speech")
        self.assertEqual(hq.diagnose({**base, "verdict": "pass"}), "ok")

    def test_run_records_every_clip(self):
        def tool(ledger, stage, command):
            data = Path(command[4] if stage == "crop" else command[3])
            if stage == "crop":
                rows = hq.jsonl(Path(command[3]))
                (data).mkdir(parents=True, exist_ok=True)
                (data / "manifest.jsonl").write_text(json.dumps(rows[0]) + "\n")
                (data / "skipped.jsonl").write_text(json.dumps(
                    {"clip_id": rows[1]["clip_id"], "reason": "one face in 0% of frames"}) + "\n")
            else:
                clip_id = hq.jsonl(data / "manifest.jsonl")[0]["clip_id"]
                Path(command[command.index("--out") + 1]).write_text(json.dumps(
                    {"clip_id": clip_id, "verdict": "pass", "reasons": []}) + "\n")
            return 0

        with tempfile.TemporaryDirectory() as tmp:
            candidates = Path(tmp) / "c.jsonl"
            candidates.write_text(json.dumps(self.ROW) + "\n")
            work = str(Path(tmp) / "w")
            self.assertEqual(hq.main(["add", work, str(candidates)]), 0)
            with unittest.mock.patch.object(yf, "run_ytdlp", FakeYtdlp()), \
                    unittest.mock.patch.object(yf, "sleep_between", lambda *a: None), \
                    unittest.mock.patch.object(hq, "run_tool", tool):
                code = hq.main(["run", work, "--lang", "es", "--asr-bin", "bin", "--model", "m"])
            self.assertEqual(code, 0)
            ledger = hq.Ledger(Path(work) / "harvest.sqlite")
            self.assertEqual(ledger.count("done"), 1)
            outcomes = ledger.db.execute(
                "SELECT stage, outcome FROM events WHERE clip_id IS NOT NULL ORDER BY rowid").fetchall()
            self.assertEqual(outcomes, [("crop", "accepted"), ("crop", "rejected"), ("stt", "pass")])


class ArchiveFetch(unittest.TestCase):
    SRT = """1
00:00:01,000 --> 00:00:03,500
first line of the hearing

2
00:00:04,000 --> 00:00:08,000
second cue continues the sentence
"""

    def test_permissive_license_gate(self):
        self.assertTrue(af.permissive_license("http://creativecommons.org/licenses/publicdomain/"))
        self.assertTrue(af.permissive_license("https://creativecommons.org/publicdomain/zero/1.0/"))
        self.assertTrue(af.permissive_license("http://creativecommons.org/publicdomain/mark/1.0/"))
        self.assertTrue(af.permissive_license("https://creativecommons.org/licenses/by/4.0/"))
        self.assertTrue(af.permissive_license("https://creativecommons.org/licenses/by/3.0/"))
        for bad in ("https://creativecommons.org/licenses/by-nc/4.0/",
                    "https://creativecommons.org/licenses/by-sa/4.0/",
                    "https://creativecommons.org/licenses/by-nc-nd/4.0/",
                    "https://creativecommons.org/licenses/by-nd/4.0/", "", None):
            self.assertFalse(af.permissive_license(bad))

    def test_parse_vtt_reads_srt(self):
        cues = yf.parse_vtt(self.SRT)
        self.assertEqual([(c.start, c.end, c.text) for c in cues],
                         [(1.0, 3.5, "first line of the hearing"),
                          (4.0, 8.0, "second cue continues the sentence")])

    def test_pick_video_prefers_main_mp4_over_derivatives(self):
        files = [{"name": "a.asf.mp4", "size": "90000000"},
                 {"name": "a_512kb.mp4", "size": "50000000"},
                 {"name": "a.mp4", "size": "800000000"},
                 {"name": "a.ogv", "size": "130000000"},
                 {"name": "dir/a.mp4", "size": "10"},
                 {"name": "a_files.xml", "size": "10"}]
        self.assertEqual(af.pick_video(files)["name"], "a.mp4")
        # no mp4 -> smallest remaining video
        self.assertEqual(af.pick_video([files[3], files[4].copy(),
                                        {"name": "b.mkv", "size": "700000000"}])["name"], "a.ogv")
        self.assertEqual(af.pick_video([files[3], {"name": "b.mkv", "size": "700"}])["name"],
                         "b.mkv")
        self.assertEqual(af.pick_video([{"name": "b.mp4", "size": "500"},
                                        {"name": "c.mp4", "size": "900"}])["name"], "b.mp4")
        self.assertIsNone(af.pick_video([{"name": "a.txt", "size": "1"}]))

    def test_pick_subtitle_prefers_uploaded_over_asr(self):
        files = [{"name": "x.asr.srt", "size": "100"},
                 {"name": "x.en.srt", "size": "300"},
                 {"name": "x.mp4", "size": "999"}]
        self.assertEqual(af.pick_subtitle(files)["name"], "x.en.srt")
        self.assertEqual(af.pick_subtitle([files[0]])["name"], "x.asr.srt")
        self.assertIsNone(af.pick_subtitle([files[2]]))

    def test_caption_kind_marks_asr(self):
        self.assertEqual(af.caption_kind("gov.house.x.asr.srt"), "auto")
        self.assertEqual(af.caption_kind("gov.house.x.auto.srt"), "auto")
        self.assertEqual(af.caption_kind("gov.house.x.en.srt"), "subs")

    def test_pick_subtitle_treats_dot_auto_as_machine(self):
        files = [{"name": "x.auto.srt", "size": "100"},
                 {"name": "x.en.srt", "size": "300"}]
        self.assertEqual(af.pick_subtitle(files)["name"], "x.en.srt")
        self.assertEqual(af.caption_kind(af.pick_subtitle(files)["name"]), "subs")

    def test_load_report_statuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fetch_report.jsonl"
            path.write_text(
                '{"identifier": "a", "status": "done"}\n'
                '{"identifier": "b", "status": "failed"}\n'
                '{"identifier": "c", "status": "skipped"}\n', encoding="utf-8")
            self.assertEqual(af.load_report_statuses(path),
                             {"a": "done", "b": "failed", "c": "skipped"})
            self.assertEqual(af.load_report_statuses(Path(tmp) / "none.jsonl"), {})


class ArchiveWave(unittest.TestCase):
    def test_staging_register_promotes_only_the_gov_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = aw.staging_register(Path(tmp))
            statuses = cv.corpus_statuses(out)
            self.assertTrue(cv.is_accepted(statuses[aw.GOV_ROW]))
            self.assertIn("staging", statuses[aw.GOV_ROW])
            self.assertEqual(statuses["Internet Archive permissive uploads"], "candidate")
            self.assertEqual(cv.corpus_statuses(cv.REGISTER)[aw.GOV_ROW], "candidate")

    def test_staging_register_is_stable(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            first = aw.staging_register(work)
            second = aw.staging_register(work)
            self.assertEqual(first, second)


class SectionContract(unittest.TestCase):
    def test_video_kind_wins_and_legacy_cut_names_are_recognised(self):
        row = {"clip_id": "spk-item-1", "section": [10, 20]}
        for path in ("videos/spk-item-1.mp4", "sections/spk-item-1.mkv"):
            self.assertIsNone(cv.section_span({**row, "video_path": path}))
        for path in ("downloads/item.mp4", "/ami/ES2002a.Closeup1.avi", "videos/item.mp4"):
            self.assertEqual(cv.section_span({**row, "video_path": path}), (10.0, 20.0))
        self.assertIsNone(cv.section_span({**row, "video_path": "a.mp4", "video_kind": "section"}))
        self.assertEqual(cv.section_span({**row, "video_path": "videos/spk-item-1.mp4",
                                          "video_kind": "source"}), (10.0, 20.0))
        self.assertIsNone(cv.section_span({"video_path": "a.mp4"}))


class ArchiveWholeSource(unittest.TestCase):
    """archive_fetch/archive_wave read sections from whole sources; no network."""

    LICENSE = "http://creativecommons.org/licenses/publicdomain/"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.work = self.root / "work"
        self.work.mkdir()
        self.candidates = self.root / "candidates.jsonl"
        self.candidates.write_text(json.dumps(
            {"identifier": "gov.house.test", "licenseurl": self.LICENSE}) + "\n")

    def fetch(self, *extra: str, size: int = 10) -> int:
        def download(url, dest, *_args, **_kwargs):
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"x" * size)
            return True

        metadata = {"metadata": {"licenseurl": self.LICENSE},
                    "files": [{"name": "h.mp4", "size": str(size)},
                              {"name": "h.asr.srt", "size": "1"}]}
        windows = [argparse.Namespace(start=s, end=s + 8, text="the committee will come to order")
                   for s in (100.0, 200.0)]
        with unittest.mock.patch.object(af, "http_json", return_value=metadata), \
                unittest.mock.patch.object(af, "fetch_text", return_value=""), \
                unittest.mock.patch.object(af, "windows_from_cues", return_value=windows), \
                unittest.mock.patch.object(af, "download_source", side_effect=download), \
                unittest.mock.patch.object(af, "cut_section",
                                           side_effect=AssertionError("no intermediate")), \
                unittest.mock.patch.object(af.shutil, "which", return_value="ffmpeg"):
            return af.main([str(self.candidates), str(self.work), "--windows-per-item", "2",
                            "--sleep", "0", "0", *extra])

    def test_fetch_emits_source_rows_and_keeps_the_download(self):
        self.assertEqual(self.fetch(), 0)
        rows = aw.jsonl(self.work / "manifest.jsonl")
        self.assertEqual([r["video_path"] for r in rows], ["downloads/gov.house.test.mp4"] * 2)
        self.assertEqual([r["video_kind"] for r in rows], ["source"] * 2)
        self.assertEqual(cv.section_span(rows[1]), (200.0, 208.0))
        self.assertTrue((self.work / "downloads" / "gov.house.test.mp4").is_file())
        self.assertFalse(list((self.work / "videos").iterdir()))

    def test_resume_after_a_lost_report_does_not_duplicate_rows(self):
        self.fetch()
        (self.work / "fetch_report.jsonl").write_text("")  # killed before the report row
        self.assertEqual(self.fetch("--resume"), 0)
        self.assertEqual(len(aw.jsonl(self.work / "manifest.jsonl")), 2)
        self.assertEqual(len(aw.jsonl(self.work / "fetch_report.jsonl")), 1)

    def test_disk_pause_leaves_the_item_for_the_next_run(self):
        self.assertEqual(self.fetch("--min-free-gib", str(1024 * 1024)), 75)
        self.assertEqual(aw.jsonl(self.work / "fetch_report.jsonl"), [])
        self.assertFalse((self.work / "downloads").exists())

    def shared_source(self) -> Path:
        source = self.work / "downloads" / "item.mp4"
        source.parent.mkdir()
        source.write_bytes(b"x")
        (self.work / "manifest.jsonl").write_text("".join(json.dumps(
            {"clip_id": c, "video_path": "downloads/item.mp4", "video_kind": "source"}) + "\n"
            for c in ("a", "b", "c")))
        return source

    def test_shared_source_is_released_only_when_every_row_is_settled(self):
        source = self.shared_source()
        out = self.root / "data" / "batch"
        out.mkdir(parents=True)
        (out / "manifest.jsonl").write_text(json.dumps({"clip_id": "a"}) + "\n")
        (out / "skipped.jsonl").write_text(json.dumps({"clip_id": "b"}) + "\n")
        aw.release_sources(self.work, self.root / "data", "batch")
        self.assertTrue(source.is_file())
        (self.work / "prefilter-skipped.jsonl").write_text(json.dumps({"clip_id": "c"}) + "\n")
        aw.release_sources(self.work, self.root / "data", "batch")
        self.assertFalse(source.exists())

    def test_failed_crop_keeps_the_source_and_stops_before_fetching(self):
        source = self.shared_source()
        args = argparse.Namespace(work=self.work, data_root=self.root / "data", batch="batch",
                                  min_free_gib=0, min_eye_frac=0.0, max_items=1, chunk=1,
                                  windows_per_item=1, sleep=[0, 0], candidates=self.candidates)
        pending = self.work / "crop-pending.jsonl"
        with unittest.mock.patch.object(aw, "prefilter_pending", return_value=(pending, 0)), \
                unittest.mock.patch.object(aw, "crop_pending", return_value=3), \
                unittest.mock.patch.object(aw.subprocess, "run",
                                           side_effect=AssertionError("fetched")):
            self.assertEqual(aw.wave(args), 3)
        self.assertTrue(source.is_file())

    def test_a_chunk_where_every_row_is_skipped_does_not_wedge_the_wave(self):
        source = self.shared_source()
        pending = self.work / "crop-pending.jsonl"
        shutil.copyfile(self.work / "manifest.jsonl", pending)
        out = self.root / "data" / "batch"
        out.mkdir(parents=True)
        (out / "skipped.jsonl").write_text(
            "".join(json.dumps({"clip_id": c}) + "\n" for c in ("a", "b", "c")))
        with unittest.mock.patch.object(aw.subprocess, "run",
                                        return_value=subprocess.CompletedProcess([], 1)):
            self.assertEqual(aw.crop_pending(self.work, self.root / "data", "batch", 0,
                                             self.root / "register.md"), 0)
        aw.release_sources(self.work, self.root / "data", "batch")
        self.assertFalse(source.exists())

    def test_face_gate_samples_only_the_section(self):
        video = self.root / "v.mp4"
        # 2 s of black, then 2 s of a face.
        encode(video, [np.zeros_like(drawn_face(0, 5))] * 50 + [drawn_face(0, 5)] * 50, 25)
        seen = []

        def landmarks(rgb):
            seen.append(float(rgb.mean()))

        self.assertEqual(aw.face_metrics(video, landmarks, span=(2.0, 4.0))["samples"], 6)
        self.assertGreater(min(seen), 10)


class CandidateFilter(unittest.TestCase):
    LICENSE = "Creative Commons Attribution license (reuse allowed)"
    TALK = " ".join(
        f"So today I want to talk about reason number {i} and what you think "
        f"of the idea we discussed yesterday."
        for i in range(80))
    SONG = ("la la la na na na hey hey hey ") * 200

    def row(self, **kw):
        base = {"video_id": "abc123", "license": self.LICENSE,
                "transcription_language": "en", "original_language": "en",
                "title": "", "channel": "", "text": self.TALK, "word_count": 800}
        base.update(kw)
        return base

    def test_hard_gates(self):
        self.assertIsNone(cf.score_row(self.row(license="Standard YouTube License")))
        self.assertIsNone(cf.score_row(self.row(transcription_language="de")))
        self.assertIsNone(cf.score_row(self.row(original_language="de")))
        self.assertIsNone(cf.score_row(self.row(video_id="bad id!")))
        self.assertIsNone(cf.score_row(self.row(word_count=10)))
        self.assertIsNone(cf.score_row(self.row(word_count=None)))

    def test_talking_head_scores_above_music(self):
        talk = cf.score_row(self.row(title="Podcast interview: a long conversation"))
        music = cf.score_row(self.row(title="Song official music video",
                                      text=self.SONG, word_count=2000))
        self.assertIsNotNone(talk)
        self.assertIsNotNone(music)
        self.assertGreater(talk["vsr_score"], music["vsr_score"])
        self.assertTrue(any("podcast" in r or "interview" in r for r in talk["vsr_reasons"]))

    def test_repetitive_transcript_penalized(self):
        repetitive = cf.score_row(self.row(text=self.SONG, word_count=2000))
        varied = cf.score_row(self.row())
        self.assertLess(repetitive["vsr_score"], varied["vsr_score"])

    def test_est_minutes_uses_word_count(self):
        scored = cf.score_row(self.row(word_count=750))
        self.assertEqual(scored["vsr_est_minutes"], 5.0)

    def test_rank_is_deterministic(self):
        rows = [self.row(video_id=f"v{i:02d}", title="interview") for i in range(10)]
        rows.append(self.row(video_id="v00a", title="official music video"))
        first = cf.rank_rows(rows, "en")
        second = cf.rank_rows(list(reversed(rows)), "en")
        self.assertEqual([r["video_id"] for r in first], [r["video_id"] for r in second])
        self.assertEqual(first[0]["vsr_score"], max(r["vsr_score"] for r in first))

    def test_min_score_and_limit(self):
        rows = [self.row(video_id="good", title="podcast interview"),
                self.row(video_id="bad", title="official music video", text=self.SONG,
                         word_count=2000)]
        ranked = cf.rank_rows(rows, "en", min_score=0.6)
        self.assertEqual([r["video_id"] for r in ranked], ["good"])
        self.assertEqual(len(cf.rank_rows(rows, "en", limit=1)), 1)

    def test_visual_negatives_are_hard_gates(self):
        for title in ("WordPress tutorial interview", "Elden Ring walkthrough review",
                      "My piano lesson", "Excel webinar"):
            with self.subTest(title=title):
                self.assertIsNone(cf.score_row(self.row(title=title)))
        self.assertIsNotNone(cf.score_row(self.row(title="Vlog interview: my daily routine")))

    def test_resume_statuses(self):
        work = Path(tempfile.mkdtemp())
        try:
            report = work / "fetch_report.jsonl"
            report.write_text(
                json.dumps({"video_id": "a", "status": "done"}) + "\n"
                + json.dumps({"video_id": "b", "status": "failed"}) + "\n"
                + json.dumps({"video_id": "c", "status": "skipped"}) + "\n")
            statuses = yf.load_report_statuses(report)
            self.assertEqual(statuses, {"a": "done", "b": "failed", "c": "skipped"})
            self.assertEqual(yf.load_report_statuses(work / "missing.jsonl"), {})
        finally:
            shutil.rmtree(work)


class BulkWave(unittest.TestCase):
    def test_low_disk_pauses_before_fetch(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = argparse.Namespace(data_root=root, min_free_gib=1024 * 1024)
            self.assertEqual(bw.wave(args), 75)

    def test_crop_pending_deletes_only_processed_sections(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            work = root / "work"
            videos = work / "videos"
            videos.mkdir(parents=True)
            (work / "manifest.jsonl").write_text(json.dumps(
                {"clip_id": "one", "video_path": "videos/one.mp4"}) + "\n")
            (root / "data" / "batch").mkdir(parents=True)
            (videos / "one.mp4").write_bytes(b"section")
            (videos / "unlisted.mp4").write_bytes(b"not in ledger")
            with unittest.mock.patch.object(bw.subprocess, "run",
                                            return_value=subprocess.CompletedProcess([], 0)):
                self.assertEqual(bw.crop_pending(work, root / "data", "batch", 0), 0)
            self.assertFalse((videos / "one.mp4").exists())
            self.assertTrue((videos / "unlisted.mp4").exists())


class SslPoolSegments(unittest.TestCase):
    """Caption-free segmentation: face presence, shot changes, cap and minimum."""

    @staticmethod
    def probes(pattern: str) -> list:
        """One probe per 0.5 s: f = face, c = face after a shot change, . = no face."""
        return [sp_.Probe(i * 0.5, c != ".", c == "c") for i, c in enumerate(pattern)]

    def test_face_loss_ends_a_segment_at_the_last_face_seen(self):
        self.assertEqual(sp_.segments(self.probes("..ffffff..fffff")),
                         [(1.0, 3.5), (5.0, 7.0)])

    def test_shot_change_splits_without_reaching_across_the_cut(self):
        self.assertEqual(sp_.segments(self.probes("fffffcffff")), [(0.0, 2.0), (2.5, 4.5)])

    def test_short_spans_are_dropped(self):
        self.assertEqual(sp_.segments(self.probes("ffff.ff")), [])

    def test_long_spans_are_cut_into_equal_parts_under_the_cap(self):
        out = sp_.segments(self.probes("f" * 67))  # 33 s
        self.assertEqual(len(out), 3)
        self.assertEqual(out[0][0], 0.0)
        self.assertAlmostEqual(out[-1][1], 33.0)
        for (start, end), (following, _) in zip(out, out[1:]):
            self.assertAlmostEqual(end, following)
            self.assertLessEqual(end - start, sp_.MAX_SEGMENT_S)

    def test_overlap_counts_each_second_once(self):
        self.assertAlmostEqual(
            sp_.overlap_seconds([(0, 10), (20, 30)], [(5, 8), (7, 22), (29, 40)]), 8.0)

    def test_face_jump_is_a_cut(self):
        face = np.array([[100.0, 100.0], [150.0, 100.0], [125.0, 160.0]])
        self.assertFalse(sp_.jumped(face, face + 10))
        self.assertTrue(sp_.jumped(face, face + 200))
        self.assertTrue(sp_.jumped(face, face * 2))

    def test_provenance_and_license_gate(self):
        row = {"video_id": "abc", "speaker_id": "s", "license": "Creative Commons Attribution",
               "provenance_id": "YouTube-Commons"}
        statuses = {"YouTube-Commons": "accepted", "Maybe": "candidate"}
        self.assertIsNone(sp_.usable(row, statuses))
        self.assertIsNotNone(sp_.usable({**row, "license": "Standard YouTube License"}, statuses))
        self.assertIsNotNone(sp_.usable({**row, "provenance_id": "Maybe"}, statuses))
        self.assertIsNotNone(sp_.usable({**row, "speaker_id": "../x"}, statuses))


    def test_volume_mount_detection_and_required_volumes(self):
        self.assertIsNone(sp_.volume_mount(Path("/tmp/example")))
        self.assertEqual(sp_.volume_mount(Path("/Volumes/sddhub/agents/tmp")),
                         Path("/Volumes/sddhub"))
        with unittest.mock.patch.object(sp_.os.path, "ismount", return_value=False):
            with self.assertRaises(sp_.cv.Skip):
                sp_.require_volumes(Path("/Volumes/sddhub/agents/tmp"))
        with unittest.mock.patch.object(sp_.os.path, "ismount", return_value=True):
            sp_.require_volumes(Path("/Volumes/sddhub/agents/tmp"), Path("/tmp/example"))

    def test_fetch_failure_classification_separates_lane_and_terminal_failures(self):
        self.assertEqual(sp_.fetch_failure_kind(
            "ERROR: Sign in to confirm you're not a bot. This helps protect our community."), "botcheck")
        self.assertEqual(sp_.fetch_failure_kind("ERROR: HTTP Error 429: Too Many Requests"), "botcheck")
        self.assertEqual(sp_.fetch_failure_kind(
            "See https://github.com/yt-dlp/yt-dlp/wiki/FAQ#how-do-i-pass-cookies-to-yt-dlp"),
            "botcheck")
        self.assertEqual(sp_.fetch_failure_kind("ERROR: [youtube] x: Video unavailable"), "unavailable")
        self.assertEqual(sp_.fetch_failure_kind("ERROR: The video is no longer available"), "unavailable")
        self.assertEqual(sp_.fetch_failure_kind("ERROR: network unreachable"), "transient")

    def test_download_result_reports_the_lane_threat_first(self):
        errors = iter(["ERROR: Video unavailable", "ERROR: Sign in to confirm you're not a bot"])
        with tempfile.TemporaryDirectory() as tmp, \
                unittest.mock.patch.object(sp_.yf, "watch_urls", return_value=["one", "two"]), \
                unittest.mock.patch.object(sp_.time, "sleep"), \
                unittest.mock.patch.object(sp_.yf, "run_ytdlp",
                                           side_effect=lambda *a, **k: subprocess.CompletedProcess(
                                               a[0], 1, "", next(errors))) as run:
            result = sp_.download_result("vid", Path(tmp))
        self.assertEqual(run.call_count, 2)
        self.assertIsNone(result.source)
        self.assertEqual(result.kind, "botcheck")

    def test_terminal_unavailable_videos_do_not_count_against_the_lane_or_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = root / "sources.jsonl"
            row = {"video_id": "dead", "speaker_id": "spk", "license": "Creative Commons",
                   "provenance_id": "YouTube-Commons", "labeled": []}
            cv.atomic_jsonl(sources, [row])
            (root / "pool").mkdir()
            args = argparse.Namespace(sources=sources, shard=(0, 1), max_videos=10, max_minutes=0,
                                      min_free_gib=0, max_fetch_failures=1, retry_terminal=False)
            statuses = {"YouTube-Commons": "accepted"}
            failure = sp_.FetchResult(None, "unavailable", "ERROR: Video unavailable")
            with unittest.mock.patch.object(sp_, "download_result", return_value=failure), \
                    unittest.mock.patch.object(sp_.time, "sleep"):
                self.assertEqual(sp_.mine_sources(args, root / "pool", root / "work", statuses,
                                                  object(), None), 0)
                reports = sp_.jsonl(root / "pool" / sp_.REPORT)
                self.assertEqual(reports[0]["fetch"], "unavailable")
                self.assertIn("fetch unavailable", reports[0]["reason"])
                self.assertEqual(sp_.mine_sources(args, root / "pool", root / "work", statuses,
                                                  object(), None), 0)
            self.assertEqual(len(sp_.jsonl(root / "pool" / sp_.REPORT)), 1)  # no retry, no duplicate

    def test_new_candidates_skip_used_and_non_cc_videos(self):
        row = {"video_id": "a", "channel_id": "ch", "license": "Creative Commons Attribution",
               "transcription_language": "en", "original_language": "en"}
        out = sp_.new_sources([row, {**row, "video_id": "-b"}, {**row, "video_id": "c"},
                               {**row, "video_id": "d", "license": "Standard"}], {"c"}, 10)
        self.assertEqual([r["video_id"] for r in out], ["a", "-b"])
        self.assertEqual(out[0]["speaker_id"], "ch")


    def test_preferred_channels_come_first(self):
        row = {"license": "Creative Commons Attribution",
               "transcription_language": "en", "original_language": "en"}
        rows = [{**row, "video_id": v, "channel_id": v.upper()} for v in ("a", "b", "c")]
        out = sp_.new_sources(rows, set(), 2, frozenset({"C"}))
        self.assertEqual([r["video_id"] for r in out], ["c", "a"])

    def test_record_keeps_other_miners_rows_and_replaces_its_own(self):
        with tempfile.TemporaryDirectory() as tmp:
            pool = Path(tmp)
            sp_.record(pool, [{"video_id": "a", "n": 1}], {"video_id": "a"})
            sp_.record(pool, [{"video_id": "b", "n": 2}], {"video_id": "b"})
            reports = sp_.record(pool, [{"video_id": "a", "n": 3}], {"video_id": "a"})
            self.assertEqual([r["n"] for r in sp_.jsonl(pool / sp_.MANIFEST)], [2, 3])
            self.assertEqual([r["video_id"] for r in reports], ["a", "b", "a"])

    def test_the_labeled_manifest_refuses_pool_rows(self):
        self.assertEqual(dm.refusal({"unlabeled": True}, {}), "unlabeled SSL pool clip")


class SslPoolMine(unittest.TestCase):
    """A local video goes through the real crop chain; the face model is faked."""

    def full_video(self) -> Path:
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)
        encode(folder / "silent.mp4", [drawn_face(0, 6) for _ in range(100)], 25)
        source = folder / "full.mp4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(folder / "silent.mp4"),
                        "-f", "lavfi", "-i", "sine=duration=4", "-c:v", "copy", "-shortest",
                        str(source)], check=True)
        return source

    def test_rows_are_unlabeled_pairs_the_ssl_reader_takes(self):
        source = self.full_video()
        folder = source.parent
        face = np.array([[100.0, 100.0], [150.0, 100.0], [125.0, 160.0]])
        row = {"video_id": "vid", "speaker_id": "spk", "license": "CC", "labeled": [[0, 1]],
               "provenance_id": "Fixture"}
        rows, report = sp_.mine_video(row, source, folder / "pool", lambda rgb: face)
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["unlabeled"])
        self.assertNotIn("transcript", rows[0])
        crop = folder / "pool" / rows[0]["video_path"]
        self.assertTrue(cv.is_pre_cropped(crop))
        self.assertAlmostEqual(cv.media_duration(cv.preferred_audio_path(crop)), rows[0]["frames"] / 25, 1)
        self.assertAlmostEqual(report["overlap_s"], 1.0, 1)
        self.assertEqual(sp_.MANIFEST, "pool_manifest.jsonl")  # labeled tools glob manifest.jsonl

    def test_crop_executor_keeps_serial_order_rows_and_files(self):
        source = self.full_video()
        face = np.array([[100.0, 100.0], [150.0, 100.0], [125.0, 160.0]])
        row = {"video_id": "vid", "speaker_id": "spk", "license": "CC", "provenance_id": "Fixture"}
        spans = [(0.0, 1.5), (9.0, 11.0), (1.5, 2.0), (2.0, 4.0)]  # the second is past the end
        results = []
        with unittest.mock.patch.object(sp_, "segments", return_value=spans), \
                unittest.mock.patch.object(sp_, "_worker_landmarks", lambda rgb: face), \
                concurrent.futures.ThreadPoolExecutor(4) as executor:
            for name, pool in (("serial", None), ("parallel", executor)):
                root = source.parent / name
                rows, report = sp_.mine_video(row, source, root, lambda rgb: face, executor=pool)
                files = {p.relative_to(root).as_posix(): p.read_bytes()
                         for p in root.rglob("*") if p.is_file()}
                results.append((rows, report, files))
        self.assertEqual(results[0], results[1])
        self.assertEqual([r["clip_id"][-7:] for r in results[0][0]], ["ssl0001", "ssl0003", "ssl0004"])
        self.assertEqual(sum(results[0][1]["rejected"].values()), 1)

    def test_crop_workers_exit_when_the_miner_is_killed(self):
        model = cv.model_path(Path.home() / ".cache" / "comilla")
        script = ("import os, sys, time; from pathlib import Path; "
                  "sys.path.insert(0, sys.argv[1]); import ssl_pool; "
                  "pool = ssl_pool.crop_pool(1, Path(sys.argv[2])); "
                  "print(pool.submit(os.getpid).result(), flush=True); time.sleep(60)")
        miner = subprocess.Popen([sys.executable, "-c", script, str(Path(__file__).parent), str(model)],
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.addCleanup(miner.stdout.close)
        worker = int(miner.stdout.readline())
        miner.kill()
        miner.wait()
        for _ in range(100):
            try:
                os.kill(worker, 0)
            except ProcessLookupError:
                return
            time.sleep(0.1)
        os.kill(worker, signal.SIGKILL)
        self.fail("crop worker outlived the miner")

    def test_crop_workers_is_bounded(self):
        self.assertEqual(sp_.crop_workers("4"), 4)
        for text in ("0", "5", "-1", "two"):
            with self.assertRaises(argparse.ArgumentTypeError):
                sp_.crop_workers(text)


class PoolMerge(unittest.TestCase):
    """Remote pool batches merge once, media included, without overwriting target bytes."""

    def make_batch(self, root: Path, clip: str = "spk-vid-ssl0001", video: str = "vid") -> dict:
        row = {"clip_id": clip, "video_id": video, "speaker_id": "spk", "unlabeled": True,
               "license": "CC", "provenance_id": "Fixture", "frames": 100,
               "video_path": f"fixture/fixture_ssl_video/{clip}.mp4", "audio": "flac"}
        media = root / row["video_path"]
        media.parent.mkdir(parents=True, exist_ok=True)
        media.write_bytes(b"video" + clip.encode())
        media.with_suffix(".flac").write_bytes(b"audio" + clip.encode())
        cv.atomic_jsonl(root / sp_.MANIFEST, [row])
        cv.atomic_jsonl(root / sp_.REPORT, [{"video_id": video, "status": "done",
                                             "pool_s": 4.0, "segments": 1}])
        return row

    def test_merge_copies_rows_media_and_report_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "remote"
            target = Path(tmp) / "target"
            source.mkdir()
            target.mkdir()
            row = self.make_batch(source)
            result = pm.merge_pool(source, target)
            self.assertEqual(result["rows_imported"], 1)
            self.assertEqual(result["seconds_imported"], 4.0)
            self.assertTrue((target / row["video_path"]).is_file())
            self.assertTrue((target / row["video_path"]).with_suffix(".flac").is_file())
            merged = sp_.jsonl(target / sp_.MANIFEST)
            self.assertEqual([r["clip_id"] for r in merged], [row["clip_id"]])
            reports = sp_.jsonl(target / sp_.REPORT)
            self.assertEqual(reports[0]["merge_source"], str(source.resolve()))
            second = pm.merge_pool(source, target)
            self.assertEqual(second["rows_imported"], 0)
            self.assertEqual(second["rows_skipped"], 1)
            self.assertEqual(len(sp_.jsonl(target / sp_.MANIFEST)), 1)

    def test_pack_round_trips_a_remote_pool_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "remote"
            target = root / "target"
            source.mkdir()
            target.mkdir()
            row = self.make_batch(source)
            packed = pm.pack_pool(source, root / "batch.tar.gz")
            self.assertEqual(packed["rows"], 1)
            incoming = root / "incoming"
            incoming.mkdir()
            with tarfile.open(root / "batch.tar.gz") as tar:
                tar.extractall(incoming, filter="data")
            result = pm.merge_pool(incoming / "pool", target)
            self.assertEqual(result["rows_imported"], 1)
            self.assertEqual((target / row["video_path"]).read_bytes(), b"video" + row["clip_id"].encode())
            transfer = json.loads((incoming / "pool" / "transfer.json").read_text())
            self.assertEqual(transfer["kind"], "ssl-pool-transfer-v1")

    def test_missing_audio_and_unsafe_paths_do_not_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "remote"
            target = Path(tmp) / "target"
            source.mkdir()
            target.mkdir()
            row = self.make_batch(source)
            (source / row["video_path"]).with_suffix(".flac").unlink()
            result = pm.merge_pool(source, target)
            self.assertEqual(result["rows_imported"], 0)
            self.assertIn("missing audio", result["skipped"][0]["reason"])
            self.assertEqual(sp_.jsonl(target / sp_.MANIFEST), [])
            with self.assertRaises(ValueError):
                pm.safe_relative("../escape.mp4")


class SslWave(unittest.TestCase):
    """Wave planner: disjoint shards over untouched ids, safe command emission."""

    @staticmethod
    def row(video: str, channel: str = "ch") -> dict:
        return {"video_id": video, "channel_id": channel,
                "license": "Creative Commons Attribution license (reuse allowed)",
                "transcription_language": "en", "original_language": "en"}

    def test_shards_are_disjoint_and_skip_used(self):
        rows = [self.row(v) for v in ("a", "b", "c", "d", "e", "f")]
        shards = sw.plan(rows, {"b", "f"}, 2, 10, frozenset())
        flat = [r["video_id"] for shard in shards for r in shard]
        self.assertEqual(sorted(flat), ["a", "c", "d", "e"])
        self.assertEqual(len(flat), len(set(flat)), "seats must be disjoint")

    def test_used_loader_reads_reports_pool_and_wave_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pool = root / "pool"
            pool.mkdir()
            (pool / "videos.jsonl").write_text(json.dumps({"video_id": "p1"}) + "\n")
            work = root / "tmp"
            (work / "vsr-en-ssl-w9").mkdir(parents=True)
            (work / "vsr-en-ssl-w9" / "sources-w9.jsonl").write_text(
                json.dumps({"video_id": "w1"}) + "\n")
            (work / "vsr-en-test" / "downloads").mkdir(parents=True)
            (work / "vsr-en-test" / "downloads" / "fetch_report.jsonl").write_text(
                json.dumps({"video_id": "r1"}) + "\n")
            used = sw.load_used(pool, root / "missing.jsonl", work)
            self.assertEqual(used, {"p1", "w1", "r1"})

    def test_plan_claims_the_wave_dir_and_writes_mine_ready_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidates = root / "ranked.jsonl"
            candidates.write_text("".join(json.dumps(self.row(v)) + "\n"
                                          for v in ("a", "b", "c", "d")))
            out = root / "wave-9"
            (root / "pool").mkdir()
            args = argparse.Namespace(candidates=candidates, out_dir=out, seats=2, per_seat=2,
                                      pool=root / "pool", used_ids=root / "missing.jsonl",
                                      work_root=root / "nowork")
            self.assertEqual(sw.cmd_plan(args), 0)
            seat0 = [json.loads(l) for l in (out / "sources-seat0.jsonl").open()]
            seat1 = [json.loads(l) for l in (out / "sources-seat1.jsonl").open()]
            flat = seat0 + seat1
            self.assertEqual(sorted(r["video_id"] for r in flat), ["a", "b", "c", "d"])
            self.assertTrue(seat0 and seat1 and
                            not {r["video_id"] for r in seat0} & {r["video_id"] for r in seat1})
            statuses = {"YouTube-Commons": "accepted"}
            for row in flat:
                self.assertIsNone(sp_.usable(row, statuses), f"not mine-ready: {row}")
            again = argparse.Namespace(**{**vars(args), "out_dir": out})
            self.assertEqual(sw.cmd_plan(again), 75, "a held wave dir must refuse a second plan")

    def test_emit_prints_enqueue_commands_without_running_them(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "sources-seat0.jsonl").write_text(json.dumps({"video_id": "a"}) + "\n")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = sw.cmd_emit(argparse.Namespace(out_dir=out, pool=out / "pool",
                                                      max_minutes=720.0, max_runtime=50400))
            self.assertEqual(code, 0)
            commands = buf.getvalue()
            self.assertIn("coordinate enqueue --slot yt-fetch --lane batch", commands)
            self.assertIn("--max-videos 0", commands)
            self.assertIn("ssl_pool.py mine", commands)


MINER_CONFIGS = Path(__file__).resolve().parents[2] / "ops" / "miner"


def miner_settings(root: Path, **overrides) -> dict:
    data = {
        "device": {"name": "fixture"},
        "paths": {k: str(root / k) for k in ("pool_root", "work_root", "cache_root", "model_cache")},
        "workers": {"acquire": 1, "segment": 2, "publish": 1},
        "limits": {"min_free_gib": 1, "max_videos": 0, "max_minutes": 0, "max_staged": 2,
                   "idle_exit_s": 0},
        "queue": {"scheduler": "coordinate", "acquire_slot": "yt-fetch",
                  "segment_slot": "cpu-crop", "publish_slot": "cpu-crop"},
    }
    for dotted, value in overrides.items():
        table, key = dotted.split("__")
        data.setdefault(table, {})[key] = value
    return data


class MinerConfig(unittest.TestCase):
    def test_example_configs_load(self):
        names = {mc.load(path).device for path in MINER_CONFIGS.glob("*.toml")}
        self.assertEqual(names, {"kinosmac", "kinosmac-pro"})

    def test_bad_values_name_the_key(self):
        root = Path("/data/miner")
        for overrides, message in (
                ({"paths__pool_root": "relative/pool"}, "paths.pool_root"),
                ({"paths__work_root": "/data/miner/pool_root/work"}, "contain each other"),
                ({"workers__segment": 0}, "workers.segment"),
                ({"workers__publish": True}, "workers.publish"),
                ({"limits__min_free_gib": 0}, "limits.min_free_gib"),
                ({"limits__max_fetch_failures": 0}, "limits.max_fetch_failures"),
                ({"limits__min_free_gb": 5}, "unknown key limits.min_free_gb"),
                ({"queue__scheduler": "cron"}, "queue.scheduler"),
                ({"queue__segment_slot": ""}, "queue.segment_slot"),
                ({"device__require_mounts": "/Volumes/x"}, "device.require_mounts")):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(mc.ConfigError, message):
                mc.parse(miner_settings(root, **overrides))
        missing = miner_settings(root)
        del missing["paths"]["model_cache"]
        with self.assertRaisesRegex(mc.ConfigError, "missing paths.model_cache"):
            mc.parse(missing)
        slotless = miner_settings(root)
        del slotless["queue"]["publish_slot"]
        with self.assertRaisesRegex(mc.ConfigError, "slot for every stage"):
            mc.parse(slotless)
        slotless["queue"] = {"scheduler": "none"}
        self.assertEqual(mc.parse(slotless).slots, {})

    def test_plan_takes_counts_and_slots_from_the_config(self):
        config = mc.parse(miner_settings(Path("/data/miner")))
        self.assertEqual(config.max_fetch_failures, 5)
        self.assertEqual(config.crop_workers, 1)
        self.assertEqual(mc.parse(miner_settings(Path("/data/miner"), limits__max_fetch_failures=3))
                         .max_fetch_failures, 3)
        self.assertEqual(mc.parse(miner_settings(Path("/data/miner"), workers__crop_workers=2))
                         .crop_workers, 2)
        with self.assertRaisesRegex(mc.ConfigError, "workers.crop_workers"):
            mc.parse(miner_settings(Path("/data/miner"), workers__crop_workers=5))
        lines = miner.plan(config, Path("c.toml"), Path("s.jsonl"), staged=True)
        self.assertEqual(len(lines), 4)
        self.assertIn("--slot yt-fetch", lines[0])
        self.assertIn("miner.py segment", lines[2])
        self.assertIn("--shard 1/2", lines[2])
        self.assertIn(str(Path("s.jsonl").resolve()), lines[0])
        combined = miner.plan(config, Path("c.toml"), Path("s.jsonl"), staged=False)
        self.assertEqual(len(combined), 1)
        self.assertIn("--slot yt-fetch", combined[0])
        bare = mc.parse(miner_settings(Path("/data/miner"), queue__scheduler="none"))
        self.assertTrue(miner.plan(bare, Path("c.toml"), Path("s.jsonl"), False)[0].startswith("uv run"))

    def test_an_unmounted_volume_pauses_before_creating_anything(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = mc.parse(miner_settings(Path(tmp), device__require_mounts=[str(Path(tmp, "no"))]))
            with self.assertRaisesRegex(miner.Pause, "not mounted"):
                miner.prepare(config)
            self.assertFalse(config.pool_root.exists())


class MinerStages(unittest.TestCase):
    """Local fixture video through the real probe and crop; only the face model is faked."""

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp()).resolve()
        self.addCleanup(shutil.rmtree, self.folder)
        encode(self.folder / "silent.mp4", [drawn_face(0, 6) for _ in range(100)], 25)
        self.source = self.folder / "full.mp4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(self.folder / "silent.mp4"),
                        "-f", "lavfi", "-i", "sine=duration=4", "-c:v", "copy", "-shortest",
                        str(self.source)], check=True)
        face = np.array([[100.0, 100.0], [150.0, 100.0], [125.0, 160.0]])
        self.landmarks = lambda rgb: face
        self.register = self.folder / "register.md"
        self.register.write_text(REGISTER, encoding="utf-8")
        self.row = {"video_id": "vid", "speaker_id": "spk", "license": "CC",
                    "provenance_id": "Fixture", "video_path": "full.mp4"}
        self.sources = self.folder / "sources.jsonl"
        cv.atomic_jsonl(self.sources, [self.row, {**self.row, "video_id": ".."},
                                       {**self.row, "video_id": "no", "provenance_id": "Maybe"}])

    def config(self, name: str):
        config = mc.parse(miner_settings(self.folder / name))
        miner.prepare(config)
        return config

    def test_staged_run_and_ssl_pool_write_the_same_rows(self):
        expected, _ = sp_.mine_video(self.row, self.source, self.folder / "old", self.landmarks)
        staged, whole = self.config("staged"), self.config("whole")
        everything = (0, 1)
        with unittest.mock.patch.dict(os.environ):
            miner.acquire_stage(staged, self.sources, self.register, everything)
            items = [p.name for p in (staged.work_root / "staged").iterdir()]
            self.assertEqual(items, ["vid"])
            miner.consume(staged, "publish", self.register, everything, self.landmarks)
            self.assertEqual(sp_.jsonl(staged.pool_root / sp_.MANIFEST), [])  # not probed yet
            miner.consume(staged, "segment", self.register, everything, self.landmarks)
            miner.consume(staged, "publish", self.register, everything, self.landmarks)
            miner.run(whole, self.sources, self.register, everything, self.landmarks)
        for config in (staged, whole):
            self.assertEqual(sp_.jsonl(config.pool_root / sp_.MANIFEST), expected)
            report, = sp_.jsonl(config.pool_root / sp_.REPORT)
            self.assertEqual(report["status"], "done")
            crop = config.pool_root / expected[0]["video_path"]
            self.assertTrue(cv.preferred_audio_path(crop).is_file())
            self.assertEqual(list(config.work_root.glob("*/vid")), [])
            self.assertEqual(miner.pending(self.sources, self.register, config, everything), [])
        self.assertTrue(self.source.is_file())  # a local source is never deleted
        # A publish repeated after the video was recorded must not count it twice.
        item = staged.work_root / "staged" / "vid"
        item.mkdir()
        miner.write_json(item / "row.json", {**self.row, "source": str(self.source)})
        miner.write_json(item / "spans.json", {"spans": [[0, 3.5]]})
        miner.publish(item, staged, self.register, self.landmarks)
        self.assertEqual(len(sp_.jsonl(staged.pool_root / sp_.REPORT)), 1)
        self.assertFalse(item.exists())

    def test_publish_passes_the_configured_crop_executor_through(self):
        config = self.config("wired")
        item = config.work_root / "staged" / "vid"
        item.mkdir(parents=True)
        miner.write_json(item / "row.json", {**self.row, "source": str(self.source)})
        miner.write_json(item / "spans.json", {"spans": [[0, 3.5]]})
        executor = object()
        seen = []
        def fake_mine(*args, **kwargs):
            seen.append(kwargs.get("executor"))
            return [], {"video_id": "vid", "status": "done"}
        with unittest.mock.patch.object(miner.sp, "mine_video", fake_mine):
            miner.publish(item, config, self.register, self.landmarks, executor=executor)
        self.assertEqual(seen, [executor])
        self.assertFalse(item.exists())

    def test_downloads_stay_in_the_work_item_and_failures_pause(self):
        config = self.config("fetch")
        remote = {k: v for k, v in self.row.items() if k != "video_path"}
        cv.atomic_jsonl(self.sources, [{**remote, "video_id": f"v{i}"} for i in range(6)])
        where = []
        with unittest.mock.patch.object(sp_, "download_result",
                                        lambda video, work: sp_.FetchResult(where.append(work), "transient", "x")), \
                unittest.mock.patch.object(miner.time, "sleep"):
            with self.assertRaisesRegex(miner.Pause, "5 downloads failed"):
                miner.acquire_stage(config, self.sources, self.register, (0, 1))
        self.assertEqual(where[0], config.work_root / "staged" / "v0")
        self.assertEqual([r["status"] for r in sp_.jsonl(config.pool_root / sp_.REPORT)],
                         ["failed"] * 5)
        self.assertEqual(list((config.work_root / "staged").iterdir()), [])

    def test_a_full_backlog_stops_acquire(self):
        config = self.config("full")
        cv.atomic_jsonl(self.sources, [{**self.row, "video_id": f"v{i}"} for i in range(3)])
        with self.assertRaisesRegex(miner.Pause, "backlog"):
            miner.acquire_stage(config, self.sources, self.register, (0, 1))
        self.assertEqual(len(list((config.work_root / "staged").glob("*/row.json"))), 2)


class ConsolidateLink(unittest.TestCase):
    def test_replace_link_copies_across_volumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp, "src"), Path(tmp, "tree", "dst")
            src.write_text("new", encoding="utf-8")
            dst.parent.mkdir()
            dst.write_text("old", encoding="utf-8")
            exdev = OSError(errno.EXDEV, "Cross-device link")
            with unittest.mock.patch.object(consolidate.os, "link", side_effect=exdev):
                consolidate.replace_link(src, dst)
            self.assertEqual(dst.read_text(encoding="utf-8"), "new")
            self.assertEqual([p.name for p in dst.parent.iterdir()], ["dst"])


class DatasetManifest(unittest.TestCase):
    REGISTER = """## Corpora
| Dataset | Status |
|---|---|
| Fixture | **accepted** |
| Toy | accepted (bootstrap only) |
| Lab | research-only |
| Maybe | candidate |
| YouTube-Commons | accepted |
"""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)
        self.root = self.tmp / "data"
        self.root.mkdir()
        self.register = self.tmp / "register.md"
        self.register.write_text(self.REGISTER)
        self.rows: list[dict] = []

    def add(self, clip_id: str, source: str = "Fixture", frames: int = 3, **extra) -> dict:
        name = cv.dataset_name(source)
        relative = f"{name}/{name}_video/{clip_id}.mp4"
        crop = self.root / "out" / relative
        if extra.pop("real", False):
            cv.write_video(crop, self.pixels(clip_id, frames))
        else:
            crop.parent.mkdir(parents=True, exist_ok=True)
            crop.write_bytes(clip_id.encode())
        row = {"clip_id": clip_id, "crop_path": relative, "text": f"WORDS {clip_id}", "language": "en",
               "speaker_id": clip_id, "license": "CC BY 4.0", "provenance_id": source,
               "frames": frames, **extra}
        self.rows.append(row)
        (self.root / "out/manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in self.rows))
        return row

    @staticmethod
    def pixels(clip_id: str, frames: int) -> np.ndarray:
        seed = sum(clip_id.encode())
        return np.random.default_rng(seed).integers(0, 256, (frames, 96, 96), dtype=np.uint8)

    def suite(self, **data) -> Path:
        source = json.loads((cv.REPO / "eval/suites/shipping-permissive-v1.json").read_text())
        source.pop("data", None)
        if data:
            source["data"] = data
        path = self.tmp / "suites/suite.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(source))
        return path

    def build(self) -> dict:
        return dm.build(self.root, self.register)

    def test_only_accepted_rows_get_in(self):
        self.add("good")
        self.add("toy", "Toy")
        self.add("lab", "Lab")
        self.add("maybe", "Maybe")
        self.add("unknown", "Nowhere")
        self.add("nc", license="CC BY-NC 4.0")
        self.add("gone")
        (self.root / "out/fixture/fixture_video/gone.mp4").unlink()
        (self.root / "out/fixture/fixture_video/stray.mp4").write_bytes(b"stray")
        dataset = self.build()
        self.assertEqual([c["id"] for c in dataset["clips"]], ["fixture/good", "toy/toy"])
        self.assertEqual({e["clip_id"] for e in dataset["excluded"]},
                         {"lab", "maybe", "unknown", "nc", "gone", "stray"})
        self.assertEqual(dataset["totals"]["frames"], 6)
        self.assertEqual(sorted(dataset["sources"]), ["Fixture", "Toy"])

    def test_paths_cannot_leave_the_data_root(self):
        (self.tmp / "outside.mp4").write_bytes(b"x")
        self.add("escape")["crop_path"] = "../../outside.mp4"
        (self.root / "out/manifest.jsonl").write_text(json.dumps(self.rows[0]) + "\n")
        self.assertEqual(self.build()["clips"], [])

    def test_splits_are_stable_and_never_leak(self):
        for i in range(300):
            self.add(f"c{i}", speaker_id=f"s{i // 3}", video_id=f"v{i // 2}")
        first = self.build()
        self.assertEqual(first, self.build())
        splits = {c["id"]: c["split"] for c in first["clips"]}
        self.assertEqual(set(splits.values()), {"train", "val", "test"})
        for key in ("speaker_id", "video_id"):
            seen: dict[str, str] = {}
            for c in first["clips"]:
                self.assertEqual(seen.setdefault(c[key], c["split"]), c["split"], key)
        for i in range(300, 400):
            self.add(f"c{i}", speaker_id=f"s{i // 3}", video_id=f"v{i // 2}")
        later = {c["id"]: c["split"] for c in self.build()["clips"]}
        for clip_id, split in splits.items():
            if split == "test":
                self.assertEqual(later[clip_id], "test")

    def test_no_data_gives_a_suite_the_harness_refuses(self):
        path = self.suite()
        data = dm.write_suite(self.build(), self.root, path)
        self.assertEqual((data["status"], data["clips"]), ("insufficient-data", []))
        sys.path.insert(0, str(cv.REPO / "eval"))
        from comilla_eval.runner import BackendError, find_clips
        from comilla_eval.suites import load_manifest

        with self.assertRaisesRegex(BackendError, "clips directory not found"):
            find_clips(load_manifest(path).clips_dir)

    def test_suite_fills_from_the_held_out_split_and_empties_again(self):
        speakers = [s for s in (f"s{i}" for i in range(200)) if self.is_test("Fixture", s)][:2]
        self.add("a", real=True, speaker_id=speakers[0])
        self.add("b", real=True, speaker_id=speakers[1])
        path = self.suite(min_clips=2, min_speakers=2)
        data = dm.write_suite(self.build(), self.root, path)
        self.assertEqual(data["status"], "ready")
        self.assertEqual(data["clips"], ["fixture--a", "fixture--b"])
        clips = path.parent / "../datasets/shipping-permissive-v1/clips"
        stored = np.stack([frame[..., 0] for _, frame in cv.frames(self.root / "out/fixture/fixture_video/a.mp4")])
        centre = stored[:, 4:92, 4:92]
        self.assertEqual((clips / "fixture--a.gray").read_bytes(), centre.tobytes())

        self.rows.pop()
        (self.root / "out/manifest.jsonl").write_text(json.dumps(self.rows[0]) + "\n")
        data = dm.write_suite(self.build(), self.root, path)
        self.assertEqual(data["status"], "insufficient-data")
        self.assertFalse(clips.exists())

    def test_the_gate_holds_back_toy_and_recognised_references(self):
        def clip(**changes):
            return {"split": "test", "language": "en", "source": "YouTube-Commons",
                    "caption_kind": "subs", "provenance_row": {"status": "accepted"}, **changes}

        self.assertIsNone(dm.held_back(clip(), "en"))
        for changes in ({"split": "train"}, {"language": "es"}, {"caption_kind": "auto"},
                        {"caption_kind": None},
                        {"provenance_row": {"status": "accepted (bootstrap only)"}}):
            self.assertIsNotNone(dm.held_back(clip(**changes), "en"), changes)

    def test_hand_made_clips_are_not_deleted(self):
        path = self.suite()
        clips = path.parent / "../datasets/shipping-permissive-v1/clips"
        clips.mkdir(parents=True)
        (clips / "mine.gray").write_bytes(b"x")
        with self.assertRaises(SystemExit):
            dm.write_suite(self.build(), self.root, path)
        self.assertTrue((clips / "mine.gray").exists())

    @staticmethod
    def is_test(source: str, speaker: str) -> bool:
        clips = [{"source": source, "speaker_id": speaker, "video_id": None}]
        dm.assign_splits(clips)
        return clips[0]["split"] == "test"


class HistoryExport(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.folder)

    def test_history_export(self):
        entry = {"id": "A", "language": "en", "final_text": "hello word", "corrections": [],
                 "model_version": "en-default@test", "latency_ms": 250, "ts": "2026-12-22T12:00:00Z"}
        history = self.folder / "history.jsonl"
        history.write_text("\n".join([
            json.dumps(entry),
            json.dumps({**entry, "corrections": [{"from": "word", "to": "world"}]}),
            json.dumps({**entry, "id": "B", "final_text": "goodbye", "corrections": []}),
            '{"id": "cut',
        ]))
        out = self.folder / "bundle"
        self.assertEqual(export_history.main(["--history", str(history), "--out", str(out),
                                              "--speaker-id", "s1"]), 0)
        manifest = json.loads((out / "manifest.json").read_text())
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(set(manifest), {
            "schema_version", "exported_at", "counts", "date_range", "consent", "provenance", "crops"})
        self.assertEqual(manifest["counts"], {"entries": 2, "corrected": 1, "no_crops": 2, "with_crops": 0})
        self.assertEqual(manifest["provenance"]["checkpoint_label"], "research-only")
        self.assertFalse(manifest["provenance"]["trainable"])
        self.assertEqual(manifest["crops"]["status"], "no_crops")
        self.assertEqual(manifest["crops"]["labels_rows"], 0)
        self.assertTrue(manifest["consent"]["local_only"])
        self.assertFalse(manifest["consent"]["video_capture"])
        a, b = map(json.loads, (out / "entries.jsonl").read_text().splitlines())
        self.assertEqual(set(a), {
            "id", "ts", "language", "original", "corrected", "latency_ms", "duration_ms",
            "model_id", "crop_status", "label_source", "transcript", "video_path",
            "speaker_id", "split", "license", "provenance_id", "missing_fields"})
        self.assertEqual((a["original"], a["corrected"], a["label_source"]),
                         ("hello word", "hello world", "user_corrected"))
        self.assertEqual(b["label_source"], "model_output")
        self.assertIsNone(a["video_path"])
        self.assertIsNone(a["duration_ms"])
        self.assertEqual(a["crop_status"], "no_crops")
        self.assertEqual(a["speaker_id"], "s1")
        self.assertEqual((out / "labels/train.csv").read_text(), "")
        for name in ("manifest.json", "entries.jsonl", "labels/train.csv"):
            self.assertEqual((out / name).stat().st_mode & 0o777, 0o600)
        self.assertEqual(export_history.main(["--history", str(history), "--out", str(out)]), 1)


class TrimOverhangTest(unittest.TestCase):
    """Rolling-caption clips fetched before the window fix carry the next line's
    speech at the tail and possibly the previous line's at the head."""

    def event(self, start, end, text):
        return {"tStartMs": round(start * 1000), "dDurationMs": round((end - start) * 1000),
                "segs": [{"utf8": text}]}

    def cues(self, previous=True):
        # Clamped ends: the middle cue ends at 18.0 (next start), the last at 25.0.
        events = [self.event(10.0, 16.5, "one two"), self.event(14.0, 21.0, "three four"),
                  self.event(18.0, 25.0, "five six")]
        if previous:
            events.insert(0, self.event(5.0, 9.9, "zero"))
        return yf._end_at_next_start(sorted(yf.parse_json3(json.dumps({"events": events})),
                                           key=lambda c: c.start))

    def row(self, **overrides):
        row = {"clip_id": "c1", "video_id": "vid1", "transcript": "one two three four",
               "section": [9.7, 21.3], "frames": 290}
        row.update(overrides)
        return row

    def test_plan_trims_tail_and_head(self):
        cues = {"vid1": self.cues()}
        plan = to.plan_trim(self.row(), cues, 290)
        # New window ends at the next line's start + 0.05 = 18.05, starts at the
        # previous cue's clamped end 9.9 instead of the padded 9.7.
        self.assertEqual(plan["status"], "trimmed")
        self.assertEqual((plan["new_start"], plan["new_end"]), (9.9, 18.05))
        self.assertEqual((plan["drop_head_frames"], plan["keep_end_frame"]), (5, 209))
        self.assertEqual(plan["frames_after"], 204)

    def test_plan_unchanged_when_window_is_already_right(self):
        # No previous cue: the 0.3 s lead pad is all silence, so [9.7, 18.05]
        # is already the corrected window.
        cues = {"vid1": self.cues(previous=False)}
        row = self.row(section=[9.7, 18.05], frames=209)
        self.assertEqual(to.plan_trim(row, cues, 209)["status"], "unchanged")
        # With a previous line whose tail runs to 9.9, the same section still
        # loses its head pad.
        plan = to.plan_trim(row, {"vid1": self.cues()}, 209)
        self.assertEqual(plan["status"], "trimmed")
        self.assertEqual(plan["frames_after"], 204)

    def test_plan_accepts_a_window_from_the_fixed_fetcher(self):
        # Starts at the previous line's end, not one lead pad before the first cue.
        row = self.row(section=[9.9, 18.05], frames=204)
        self.assertEqual(to.plan_trim(row, {"vid1": self.cues()}, 204)["status"], "unchanged")

    def test_plan_skips_unverifiable_clips(self):
        cues = {"vid1": self.cues()}
        self.assertEqual(to.plan_trim(self.row(video_id="other"), cues, 290)["status"],
                         "no_captions")
        self.assertEqual(to.plan_trim(self.row(transcript="no such words"), cues, 290)["status"],
                         "unmatched")
        # Only 200 frames for an 11.6 s section: frame 0 is not the section start.
        self.assertEqual(to.plan_trim(self.row(frames=200), cues, 200)["status"],
                         "offset_unknown")
        # A trim that would leave under 5 s is refused: "one two" ends at 14.05,
        # so the corrected clip is about 4.2 s.
        short = self.row(transcript="one two", section=[9.7, 16.8], frames=178)
        self.assertEqual(to.plan_trim(short, cues, 178)["status"], "too_short")
        self.assertEqual(to.plan_trim(self.row(), cues, None)["status"], "no_frames")

    def test_load_cues_reads_caption_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "captions").mkdir()
            events = {"events": [self.event(1.0, 3.0, "hello world")]}
            (work / "captions" / "vid1.en.json3").write_text(json.dumps(events))
            (work / "captions" / "vid2.en.vtt").write_text(
                "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nhi there\n")
            cues = to.load_cues(to.caption_dirs([work]), {"vid1", "vid2"})
            self.assertEqual(cues["vid1"][0].text, "hello world")
            self.assertEqual(cues["vid2"][0].text, "hi there")
            self.assertEqual(to.load_cues([work], {"vid9"}), {})

    def test_trim_video_drops_head_and_tail_frames(self):
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            self.skipTest("ffmpeg/ffprobe not on PATH")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.mp4"
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y",
                            "-f", "lavfi", "-i", "testsrc2=size=96x96:rate=25:duration=4",
                            "-pix_fmt", "gray", "-c:v", "libx264", "-qp", "0", str(src)],
                           check=True)
            dst = Path(tmp) / "out.mp4"
            to.trim_video(src, dst, 10, 60)
            self.assertEqual(to.count_frames(dst), 50)
            self.assertIsNone(to.count_frames(Path(tmp) / "missing.mp4"))

    def test_trim_audio_follows_the_video_cut(self):
        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg not on PATH")
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "c.mp4"
            to.trim_audio(video, 10, 50)  # no wav: a no-op
            wav = video.with_suffix(".wav")
            with wave.open(str(wav), "wb") as out:
                out.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                out.writeframes(b"\0\0" * 6400 + b"\1\0" * 57600)  # 4 s, marker at 0.4 s
            to.trim_audio(video, 10, 50)
            with wave.open(str(wav), "rb") as cut:
                self.assertEqual(cut.getnframes(), 32000)
                self.assertEqual(cut.readframes(1), b"\1\0")

    def test_update_labels_rewrites_only_trimmed_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            labels = Path(tmp)
            csv_path = labels / "train.csv"
            csv_path.write_text(
                "youtube-commons,youtube-commons_video_seg16s/a-1.mp4,360,1 2 3\n"
                "youtube-commons,youtube-commons_video_seg16s/b-2.mp4,200,4 5\n")
            written = to.update_labels(labels, {"a-1": 204})
            self.assertEqual(written, [str(csv_path)])
            self.assertEqual(csv_path.read_text().splitlines()[0].split(",")[2], "204")
            self.assertEqual(csv_path.read_text().splitlines()[1].split(",")[2], "200")

    def test_batch_dry_run_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            batch = Path(tmp)
            (batch / "crop.mp4").write_text("x")
            row = {**self.row(), "crop_path": "crop.mp4", "transcript": "one two three four"}
            (batch / "manifest.jsonl").write_text(json.dumps(row) + "\n")
            cues = {"vid1": self.cues()}
            result = to.run_batch(batch, cues, True, batch / "report.jsonl")
            self.assertEqual(result["counts"], {"trimmed": 1})
            self.assertFalse((batch / "report.jsonl").exists())
            self.assertEqual(json.loads((batch / "manifest.jsonl").read_text())["frames"], 290)


class KaggleExportTest(unittest.TestCase):
    def test_export_links_same_stem_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            batch = root / "batch"
            dataset = "youtube-commons"
            video_dir = batch / dataset / f"{dataset}_video"
            text_dir = batch / dataset / f"{dataset}_text"
            video_dir.mkdir(parents=True)
            text_dir.mkdir(parents=True)
            rows = []
            for clip_id, has_audio in (("clip-a", True), ("clip-b", False)):
                (video_dir / f"{clip_id}.mp4").write_bytes(b"mp4")
                if has_audio:
                    (video_dir / f"{clip_id}.flac").write_bytes(b"flac")
                (text_dir / f"{clip_id}.txt").write_text("HELLO WORLD\n")
                rows.append({"clip_id": clip_id,
                             "crop_path": f"{dataset}/{dataset}_video/{clip_id}.mp4",
                             "frames": 100, "provenance_id": "YouTube-Commons"})
            (batch / "manifest.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows))
            splits = root / "splits.json"
            splits.write_text(json.dumps({"clips": [
                {"id": f"{dataset}/{clip_id}", "split": "train"}
                for clip_id in ("clip-a", "clip-b")]}))
            export = root / "export"
            rc = ke.main(["--batch", str(batch), "--splits", str(splits),
                          "--export-dir", str(export), "--spm-dir", str(root / "spm")])
            self.assertEqual(rc, 0)
            self.assertTrue((export / dataset / f"{dataset}_video" / "clip-a.flac").is_file())
            self.assertFalse((export / dataset / f"{dataset}_video" / "clip-b.flac").exists())


class RefetchAudioTest(unittest.TestCase):
    def test_download_window_plain_section(self):
        row = {"section": [10.5, 24.0], "frames": 300}
        self.assertEqual(ra.download_window(row), (10.5, 24.0, 0.0))

    def test_download_window_rebuilds_the_pre_trim_section(self):
        row = {"section": [10.8, 23.5],
               "trim": {"head_s": 0.3, "tail_s": 0.5, "frames_before": 320},
               "frames": 280}
        self.assertEqual(ra.download_window(row), (10.5, 24.0, 0.3))

    def test_download_window_ignores_a_status_only_trim(self):
        row = {"section": [10.5, 24.0], "trim": {"status": "offset_unknown"}}
        self.assertEqual(ra.download_window(row), (10.5, 24.0, 0.0))


class AsrValidateTest(unittest.TestCase):
    def check(self, caption, heard):
        scores = av.score(caption, heard)
        return scores, av.verdict(caption, scores, pass_at=0.15, reject_at=0.40)

    def test_style_differences_are_not_errors(self):
        scores, result = self.check("Um, chapter 48: it's 5% more", "chapter forty-eight it’s five percent more.")
        self.assertEqual(scores["mismatch"], 0)
        self.assertEqual(result, ("pass", []))

    def test_words_outside_the_caption_span_are_a_boundary_flag(self):
        scores, result = self.check("we change this country together",
                                    "so then we change this country together and that is")
        self.assertEqual((scores["lead_extra"], scores["trail_extra"]), (2, 3))
        self.assertEqual(scores["core_mismatch"], 0)
        self.assertEqual(result, ("flag", ["boundary"]))

    def test_a_misheard_last_word_does_not_hide_the_overrun(self):
        scores, _ = self.check("the exclusive nature of yahweh",
                               "the exclusive nature of yahuwah there is no other")
        self.assertEqual((scores["trail_extra"], scores["core_mismatch"]), (4, 0.2))

    def test_wrong_text_and_silence_are_rejected(self):
        self.assertEqual(self.check("the quick brown fox jumps", "please subscribe to my channel")[1],
                         ("reject", ["text_mismatch"]))
        self.assertEqual(self.check("[Music] hello there", "")[1], ("reject", ["no_speech"]))

    def test_annotations_are_ignored_in_scoring_but_flagged(self):
        scores, result = self.check(">> [Applause] thank you all very much", "Thank you all very much.")
        self.assertEqual(scores["mismatch"], 0)
        self.assertEqual(result, ("flag", ["annotation_in_caption"]))


class PeerTubeFetchTest(unittest.TestCase):
    def video(self, **kw):
        base = {"uuid": "abc-123-def", "name": "Interview with a researcher",
                "description": "a long talk about our new results",
                "duration": 1800, "licence": {"id": 1, "label": "Attribution"},
                "category": {"id": 27, "label": "Education"},
                "language": {"id": "en"},
                "channel": {"name": "lab", "displayName": "The Lab",
                            "host": "tube.example.org"}}
        base.update(kw)
        return base

    def test_license_whitelist(self):
        for good in ("Attribution", "CC0", "Public domain",
                     "Free of known copyright restrictions",
                     "CC BY 4.0", "CC BY 3.0", "CC0 1.0"):
            self.assertIsNotNone(pf.license_ok(good), good)
        for bad in ("Attribution - Share Alike", "Attribution - Non Commercial",
                    "Attribution - Non Commercial - Share Alike",
                    "Attribution - No Derivatives", "CC BY-SA 4.0",
                    "CC BY-NC 4.0", "CC BY-NC-SA 4.0", "CC BY-ND 4.0",
                    "All Rights Reserved", "Unknown", "", None):
            self.assertIsNone(pf.license_ok(bad), bad)

    def test_score_prefers_talks_over_games(self):
        talk = pf.score_video(self.video())
        game = pf.score_video(self.video(
            name="Minecraft let\'s play ep 42", category={"id": 7, "label": "Gaming"}))
        self.assertIsNotNone(talk)
        self.assertIsNotNone(game)
        self.assertGreater(talk[0], game[0])
        self.assertIn("category:+education", talk[1])

    def test_hard_visual_negative_gates(self):
        self.assertIsNone(pf.score_video(self.video(name="Screencast: excel tutorial")))

    def test_pick_file_prefers_small_lowres_with_av(self):
        files = [
            {"fileUrl": "https://m/x-1080.mp4", "hasAudio": True, "hasVideo": True,
             "size": 900_000_000, "resolution": {"height": 1080}},
            {"fileUrl": "https://m/x-360.mp4", "hasAudio": True, "hasVideo": True,
             "size": 200_000_000, "resolution": {"height": 360}},
            {"fileUrl": "https://m/x-audio.mp3", "hasAudio": True, "hasVideo": False,
             "size": 10, "resolution": {"height": 0}},
        ]
        self.assertEqual(pf.pick_file(files, 480)["fileUrl"], "https://m/x-360.mp4")
        self.assertIsNone(pf.pick_file([files[2]], 480))
        self.assertIsNone(pf.pick_file([], 480))

    def test_detail_files_includes_fragmented_hls_mp4s(self):
        detail = {"files": [], "streamingPlaylists": [{"files": [
            {"fileUrl": "https://m/x-720-fragmented.mp4", "hasAudio": True,
             "hasVideo": True, "size": 500_000_000, "resolution": {"id": 720}},
            {"fileUrl": "https://m/x-360-fragmented.mp4", "hasAudio": True,
             "hasVideo": True, "size": 120_000_000, "resolution": {"id": 360}},
        ]}]}
        files = pf.detail_files(detail)
        self.assertEqual(len(files), 2)
        self.assertEqual(pf.pick_file(files, 480)["fileUrl"],
                         "https://m/x-360-fragmented.mp4")


class PeerTubeWave(unittest.TestCase):
    """Offline planner: fixture API payloads, disjoint shards, no harvest."""

    UUID_A = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    UUID_B = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
    UUID_C = "cccccccc-cccc-cccc-cccc-cccccccccccc"

    def api_video(self, uuid: str, instance: str = "https://tube.example.org", **kw) -> dict:
        base = {"uuid": uuid, "name": "Interview with a researcher",
                "description": "a long talk about our new results",
                "duration": 1800, "licence": {"id": 1, "label": "Attribution"},
                "category": {"id": 27, "label": "Education"},
                "language": {"id": "en"},
                "url": f"{instance}/videos/watch/{uuid}",
                "instance": instance,
                "channel": {"name": "lab", "displayName": "The Lab",
                            "host": "tube.example.org"}}
        base.update(kw)
        return base

    def test_scan_rejects_sharealike_and_non_english(self):
        good = pw.scan_row(self.api_video(self.UUID_A))
        self.assertIsNotNone(good)
        self.assertEqual(good["license"], "CC BY (PeerTube 'Attribution')")
        self.assertEqual(good["provenance_id"], "PeerTube")
        sa = self.api_video(self.UUID_B, licence={"id": 2, "label": "Attribution - Share Alike"})
        self.assertIsNone(pw.scan_row(sa))
        fr = self.api_video(self.UUID_C, language={"id": "fr"})
        self.assertIsNone(pw.scan_row(fr))
        dry = {"key": f"https://tube.example.org|{self.UUID_A}",
               "licence": "CC BY-NC 4.0", "license_ok": False, "language": "en",
               "duration_s": 600}
        self.assertIsNone(pw.scan_row(dry))

    def test_fragmented_hls_download_metadata(self):
        detail = self.api_video(self.UUID_A, files=[], streamingPlaylists=[{
            "files": [
                {"fileUrl": "https://m/x-720-fragmented.mp4", "fileDownloadUrl": "https://m/dl-720",
                 "hasAudio": True, "hasVideo": True, "size": 500_000_000,
                 "resolution": {"id": 720, "label": "720p"}},
                {"fileUrl": "https://m/x-360-fragmented.mp4", "fileDownloadUrl": "https://m/dl-360",
                 "hasAudio": True, "hasVideo": True, "size": 120_000_000,
                 "resolution": {"id": 360, "label": "360p"}},
            ]}])
        meta = pw.download_meta(detail)
        self.assertEqual(meta["download_kind"], "fragmented-hls")
        self.assertEqual(meta["file_url"], "https://m/x-360-fragmented.mp4")
        row = pw.scan_row(detail)
        self.assertEqual(row["download_kind"], "fragmented-hls")
        self.assertEqual(row["file_url"], "https://m/x-360-fragmented.mp4")

    def test_federation_dedupes_uuid_across_instances(self):
        a = self.api_video(self.UUID_A, "https://framatube.org")
        mirror = self.api_video(self.UUID_A, "https://peertube.opencloud.lu")
        other = self.api_video(self.UUID_B, "https://peertube.opencloud.lu")
        kept = pw.dedupe_scans([a, mirror, other])
        self.assertEqual([r["video_id"] for r in kept], [self.UUID_A, self.UUID_B])
        self.assertEqual(kept[0]["instance"], "https://framatube.org")

    def test_shards_are_disjoint_and_skip_used(self):
        scans = pw.dedupe_scans([
            self.api_video(self.UUID_A),
            self.api_video(self.UUID_B),
            self.api_video(self.UUID_C),
        ])
        shards = pw.plan(scans, {self.UUID_B}, 2, 10)
        flat = [r["video_id"] for shard in shards for r in shard]
        self.assertEqual(sorted(flat), [self.UUID_A, self.UUID_C])
        self.assertEqual(len(flat), len(set(flat)))
        for row in shards[0] + shards[1]:
            self.assertEqual(row["provenance_id"], "PeerTube")
            self.assertEqual(row["license"], "CC BY (PeerTube 'Attribution')")
            self.assertNotIn("video_path", row)

    def test_plan_and_emit_and_sources_glue(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scans = root / "scans.jsonl"
            scans.write_text("".join(json.dumps(self.api_video(u)) + "\n"
                                     for u in (self.UUID_A, self.UUID_B, self.UUID_C)))
            out = root / "wave-1"
            (root / "pool").mkdir()
            args = argparse.Namespace(scans=scans, out_dir=out, seats=2, per_seat=2,
                                      lang="en", min_score=0.0, pool=root / "pool",
                                      work_root=root / "nowork")
            self.assertEqual(pw.cmd_plan(args), 0)
            seat0 = [json.loads(l) for l in (out / "sources-seat0.jsonl").read_text().splitlines() if l]
            seat1 = [json.loads(l) for l in (out / "sources-seat1.jsonl").read_text().splitlines() if l]
            self.assertTrue(seat0 and seat1)
            self.assertFalse({r["video_id"] for r in seat0} & {r["video_id"] for r in seat1})
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = pw.cmd_emit(argparse.Namespace(
                    out_dir=out, pool=root / "pool", lang="en",
                    max_minutes=720.0, max_runtime=14400))
            self.assertEqual(code, 0)
            text = buf.getvalue()
            self.assertIn("coordinate enqueue --lane batch", text)
            self.assertIn("peertube_fetch.py", text)
            self.assertIn("--only", text)
            self.assertIn("ssl_pool.py mine", text)
            self.assertNotIn("--slot yt-fetch", text)
            self.assertNotIn("youtube.com", text)
            self.assertIn("candidate", text)
            self.assertEqual(pw.cmd_plan(args), 75)
            manifest = root / "manifest.jsonl"
            manifest.write_text(json.dumps({
                "video_path": f"videos/{self.UUID_A}.mp4",
                "speaker_id": "The-Lab-tube.example.org",
                "license": "CC BY (PeerTube 'Attribution')",
                "provenance_id": "PeerTube",
                "video_id": self.UUID_A,
                "instance": "https://tube.example.org",
                "language": "en",
                "duration_s": 1800,
            }) + "\n")
            mine = root / "mine.jsonl"
            self.assertEqual(pw.cmd_sources(argparse.Namespace(manifest=manifest, out=mine)), 0)
            mined = [json.loads(mine.read_text())]
            self.assertEqual(mined[0]["video_path"], f"videos/{self.UUID_A}.mp4")
            self.assertEqual(mined[0]["provenance_id"], "PeerTube")
            self.assertEqual(sp_.usable(mined[0], {"PeerTube": "candidate"}),
                             "provenance is not accepted")
            self.assertIsNone(sp_.usable(mined[0], {"PeerTube": "accepted"}))


class PseudoLabelTest(unittest.TestCase):
    def test_segment_cues_reads_transcribe_cli_shape(self):
        cues = pl.segment_cues([
            {"t0_ms": 1500, "t1_ms": 4200, "text": "hello there"},
            {"t0_ms": 5000, "t1_ms": 9000, "text": "general kenobi"},
            {"t0_ms": "bad", "t1_ms": 1, "text": "ignored"},
            "not-a-dict",
        ])
        self.assertEqual([(c.start, c.end, c.text) for c in cues],
                         [(1.5, 4.2, "hello there"), (5.0, 9.0, "general kenobi")])

    def test_csv_quote(self):
        self.assertEqual(pl.csv_quote("plain text"), "plain text")
        self.assertEqual(pl.csv_quote('say "hi", ok'), '"say ""hi"", ok"')


class JsonlLineSeparatorTests(unittest.TestCase):
    """corpus_shard writes U+2028 and friends unescaped, so readers must split on newline only."""

    def test_readers_keep_rows_whose_text_holds_unicode_line_separators(self):
        row = {"video_id": "abc", "clip_id": "c", "status": "done", "verdict": "pass",
               "license": "Creative Commons Attribution license (reuse allowed)",
               "transcription_language": "es", "original_language": "es",
               "title": "a\u2028b\u2029c\x85d", "text": "hola " * 80, "word_count": 80}
        with tempfile.TemporaryDirectory() as tmp:
            rows, scored = Path(tmp, "rows.jsonl"), Path(tmp, "scored.jsonl")
            rows.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
            self.assertEqual(cf.main([str(rows), str(scored), "--lang", "es"]), 0)
            for path in (rows, scored):
                self.assertEqual([r["video_id"] for r in bw.jsonl(path)], ["abc"])
                self.assertEqual(yf.load_candidates(path, None)[0]["title"], row["title"])
                self.assertEqual(yf.load_report_statuses(path), {"abc": "done"})


class HarvestDurability(unittest.TestCase):
    """Concurrency, resume, and budget contracts for sharded harvest."""

    def test_clip_shard_covers_every_worker_and_is_stable(self):
        count = 4
        hits = {cv.clip_shard(f"clip-{i}", count) for i in range(400)}
        self.assertEqual(hits, set(range(count)))
        for i in range(50):
            self.assertEqual(cv.clip_shard(f"clip-{i}", count), cv.clip_shard(f"clip-{i}", count))

    def test_video_timestamps_are_strictly_increasing(self):
        previous = -1
        series = []
        for frame_s in (0.0, 0.0, 0.04, 0.04, 1.0, 0.5):
            previous = cv.video_timestamp_ms(previous, frame_s)
            series.append(previous)
        self.assertEqual(series, [0, 1, 40, 41, 1000, 1001])
        self.assertEqual(len(series), len(set(series)))

    def test_append_jsonl_keeps_every_concurrent_row(self):
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)
        path = folder / "manifest.jsonl"
        workers, per_worker = 8, 40

        def write(worker: int) -> None:
            for i in range(per_worker):
                cv.append_jsonl(path, {"worker": worker, "i": i})

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(write, range(workers)))
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(rows), workers * per_worker)
        self.assertEqual(len({(r["worker"], r["i"]) for r in rows}), workers * per_worker)

    def test_resume_keeps_the_first_row_that_still_has_a_crop(self):
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)
        crop = folder / "fixture/fixture_video/good.mp4"
        crop.parent.mkdir(parents=True)
        crop.write_bytes(b"crop")
        first = {"provenance_id": "Fixture", "clip_id": "good", "crop_path": "fixture/fixture_video/good.mp4",
                 "frames": 10}
        second = {**first, "frames": 99}
        ghost = {"provenance_id": "Fixture", "clip_id": "gone",
                 "crop_path": "fixture/fixture_video/gone.mp4", "frames": 1}
        (folder / "manifest.jsonl").write_text(
            json.dumps(first) + "\n" + json.dumps(second) + "\n" + json.dumps(ghost) + "\n")
        done, seen = cv.resume_records(folder)
        self.assertEqual([r["frames"] for r in done], [10])
        self.assertEqual(seen[("fixture", "good")]["frames"], 10)
        self.assertNotIn(("fixture", "gone"), seen)

    def test_record_is_safe_for_concurrent_miners(self):
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)

        def write(video: str) -> None:
            sp_.record(folder, [{"video_id": video, "n": 1}], {"video_id": video, "status": "done"})

        ids = [f"v{i}" for i in range(24)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(write, ids))
        rows = list(sp_.jsonl(folder / sp_.MANIFEST))
        reports = list(sp_.jsonl(folder / sp_.REPORT))
        self.assertEqual(sorted(r["video_id"] for r in rows), sorted(ids))
        self.assertEqual(sorted(r["video_id"] for r in reports), sorted(ids))

    def test_mine_budget_zero_is_unlimited(self):
        self.assertFalse(sp_.mine_budget_hit(0, 0, 0.0, 0.0, now=10_000.0))
        self.assertTrue(sp_.mine_budget_hit(10, 10, 0.0, 0.0, now=0.0))
        self.assertTrue(sp_.mine_budget_hit(0, 0, 0.0, 1.0, now=61.0))
        self.assertFalse(sp_.mine_budget_hit(9, 10, 0.0, 1.0, now=30.0))

    def test_candidate_limit_zero_takes_every_unused_row(self):
        row = {"license": "Creative Commons Attribution",
               "transcription_language": "en", "original_language": "en"}
        rows = [{**row, "video_id": f"id{i}", "channel_id": "ch"} for i in range(12)]
        out = sp_.new_sources(rows, {"id0"}, 0)
        self.assertEqual([r["video_id"] for r in out], [f"id{i}" for i in range(1, 12)])

    def test_watch_urls_use_only_youtube(self):
        self.assertEqual(yf.watch_urls("abc123"), ["https://www.youtube.com/watch?v=abc123"])

    def test_video_info_youtube_uses_the_sanctioned_watch_url(self):
        tried = []

        def fake_info(url, path):
            tried.append(url)
            return {"id": "abc123", "duration": 12}

        with tempfile.TemporaryDirectory() as tmp:
            with unittest.mock.patch.object(yf, "video_info", side_effect=fake_info):
                info, url = yf.video_info_youtube("abc123", Path(tmp) / "info.json")
        self.assertEqual(info["duration"], 12)
        self.assertEqual(url, "https://www.youtube.com/watch?v=abc123")
        self.assertEqual(tried, [url])

    def test_hours_count_unique_clip_ids(self):
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)
        path = folder / "manifest.jsonl"
        rows = [
            {"clip_id": "a", "frames": 25, "speaker_id": "s3"},
            {"clip_id": "a", "frames": 25, "speaker_id": "s3"},
            {"clip_id": "b", "frames": 50, "speaker_id": "s5"},
        ]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        hours, clips, speakers = hours_en.crop_batch_hours(path)
        self.assertEqual((clips, speakers), (2, {"s3", "s5"}))
        self.assertAlmostEqual(hours, 75 / 25 / 3600)

    def test_overlap_seconds_counts_shared_spans_once(self):
        ssl = [(0.0, 10.0), (20.0, 30.0)]
        labeled = [(5.0, 25.0)]
        self.assertAlmostEqual(hours_en.overlap_seconds(ssl, labeled), 10.0)
        self.assertAlmostEqual(hours_en.overlap_seconds(ssl, []), 0.0)
        self.assertAlmostEqual(hours_en.overlap_seconds([], labeled), 0.0)

    def test_merge_spans_unions_touching(self):
        self.assertEqual(hours_en.merge_spans([(0, 5), (5, 9), (20, 22)]), [[0, 9], [20, 22]])

    def test_merge_drop_ledger_dedupes_and_appends(self):
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)
        root = folder / "datasets"
        wave = folder / "tmp" / "vsr-en-ssl-wX" / "downloads"
        wave.mkdir(parents=True)
        (wave / "skipped.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in [
                {"video_id": "v1", "reason": "no_face_segments", "status": "done"},
                {"video_id": "v2", "reason": "rejected_segments", "status": "done"},
                {"video_id": "v2", "reason": "rejected_segments", "status": "done"},
            ]))
        root.mkdir()
        added = hours_en.merge_drop_ledger(root, folder / "tmp")
        self.assertEqual(added, 2)
        added_again = hours_en.merge_drop_ledger(root, folder / "tmp")
        self.assertEqual(added_again, 0)
        rows = [json.loads(line) for line in (root / "english-drop-ledger.jsonl").read_text().splitlines()]
        self.assertEqual({r["video_id"] for r in rows}, {"v1", "v2"})
        self.assertTrue(all(r["source_wave"] == "vsr-en-ssl-wX" for r in rows))

    def test_grid_hold_outs_are_not_training(self):
        self.assertFalse(set(ig.training_speakers()) & ig.HOLD_OUT)
        self.assertNotIn("s21", ig.training_speakers())
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)
        align = folder / "bbaf2n.align"
        align.write_text("0 100 sil\n100 200 bin\n200 300 sp\n300 400 blue\n400 500 sil\n")
        self.assertEqual(ig.transcript(align), "bin blue")

    def test_pool_label_list_lists_only_complete_clips(self):
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)
        pool = folder / "pool"
        (pool / "youtube-commons" / "youtube-commons_ssl_video").mkdir(parents=True)
        good = pool / "youtube-commons" / "youtube-commons_ssl_video" / "a-ssl0001.mp4"
        good.write_bytes(b"crop")
        good.with_suffix(".flac").write_bytes(b"audio")
        # A clip whose audio never landed must not be listed: the loader would
        # fail on a missing file.
        (pool / "youtube-commons" / "youtube-commons_ssl_video" / "a-ssl0002.mp4").write_bytes(b"crop")
        (pool / "pool_manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [
            {"clip_id": "a-ssl0001", "video_path": "youtube-commons/youtube-commons_ssl_video/a-ssl0001.mp4",
             "frames": 394},
            {"clip_id": "a-ssl0002", "video_path": "youtube-commons/youtube-commons_ssl_video/a-ssl0002.mp4",
             "frames": 100},
        ]))
        out = folder / "ssl_train.csv"
        code = pool_labels.main([str(pool), str(out)])
        self.assertEqual(code, 0)
        self.assertEqual(out.read_text().splitlines(),
                         ["youtube-commons,youtube-commons_ssl_video/a-ssl0001.mp4,394,"])

    def test_corpus_caption_sidecar_and_attach(self):
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)
        pool = folder / "pool"
        (pool / "youtube-commons" / "youtube-commons_ssl_video").mkdir(parents=True)
        crop = pool / "youtube-commons" / "youtube-commons_ssl_video" / "v1-ssl0001.mp4"
        crop.write_bytes(b"crop")
        crop.with_suffix(".flac").write_bytes(b"audio")
        (pool / "pool_manifest.jsonl").write_text(json.dumps({
            "clip_id": "v1-ssl0001", "video_id": "v1",
            "video_path": "youtube-commons/youtube-commons_ssl_video/v1-ssl0001.mp4",
            "frames": 394}) + "\n")
        corpus = folder / "corpus"
        corpus.mkdir()
        (corpus / "ranked-a.jsonl").write_text(json.dumps({
            "video_id": "v1", "text": "HELLO THERE", "word_count": 2,
            "transcription_language": "en", "channel_id": "UC1",
            "license": "Creative Commons Attribution license (reuse allowed)"}) + "\n")
        code = ssl_captions.main(["corpus", "--pool", str(pool), "--corpus-dir", str(corpus),
                                   "--corpus-glob", "ranked-*.jsonl"])
        self.assertEqual(code, 0)
        sidecar = [json.loads(line) for line in
                   (pool / "captions-by-video.jsonl").read_text().splitlines()]
        self.assertEqual(len(sidecar), 1)
        self.assertEqual(sidecar[0]["caption_kind"], "corpus-transcript")
        self.assertEqual(sidecar[0]["caption_chars"], len("HELLO THERE"))
        self.assertEqual(sidecar[0]["caption_sha256"],
                         hashlib.sha256(b"HELLO THERE").hexdigest())
        code = ssl_captions.main(["attach", "--pool", str(pool)])
        self.assertEqual(code, 0)
        row = json.loads((pool / "pool_manifest.jsonl").read_text().splitlines()[0])
        self.assertEqual(row["caption_kind"], "corpus-transcript")
        self.assertEqual(row["caption_sha256"], sidecar[0]["caption_sha256"])

    def test_pool_jsonl_skips_a_half_written_last_line(self):
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)
        path = folder / "rows.jsonl"
        path.write_text(json.dumps({"a": 1}) + "\n" + '{"b": 2')
        self.assertEqual([r for r in hours_en.jsonl(path)], [{"a": 1}])


class WaveReportTest(unittest.TestCase):
    """The per wave quality report the English hours plan asks for."""

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder)
        self.wave = self.folder / "vsr-en-ssl-w8"
        (self.wave / "downloads-seat0").mkdir(parents=True)
        self.pool = self.folder / "pool"
        self.pool.mkdir()

    def write(self, path: Path, rows: list[dict]) -> None:
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def test_counts_stages_and_reasons(self):
        self.write(self.wave / "sources-seat0.jsonl",
                   [{"video_id": "v1"}, {"video_id": "v2"}])
        self.write(self.wave / "sources-seat1.jsonl", [{"video_id": "v3"}])
        (self.wave / "downloads-seat0" / "v1.mp4").write_bytes(b"x")
        self.write(self.wave / "downloads-seat0" / "skipped.jsonl",
                   [{"video_id": "v2", "status": "done", "reason": "no_face_segments",
                     "rejected": {}, "segments": 0},
                    {"video_id": "v3", "status": "done", "reason": "rejected_segments",
                     "rejected": {"face lost": 2}, "segments": 5}])
        self.write(self.pool / "pool_manifest.jsonl",
                   [{"clip_id": "v1-a", "video_id": "v1", "frames": 100, "caption_kind": "auto"},
                    {"clip_id": "v1-b", "video_id": "v1", "frames": 50},
                    {"clip_id": "other", "video_id": "zz", "frames": 999}])

        owner, seats = wr.wave_sources(self.wave)
        self.assertEqual(sorted(seats), ["seat0", "seat1"])
        self.assertEqual(len(owner), 3)
        stages = wr.stage_counts(self.wave, self.pool, owner)
        self.assertEqual(stages["queued_videos"], 3)
        self.assertEqual(stages["media_on_disk"], 1)
        self.assertEqual(stages["pooled_videos"], 1)
        self.assertEqual(stages["pooled_clips"], 2)
        self.assertEqual(stages["pooled_hours"], round(150 / 25 / 3600, 4))
        self.assertEqual(stages["captioned_clips"], 1)
        drops, _ = wr.drop_counts(self.wave)
        self.assertEqual(drops["dropped_rows"], 2)
        self.assertEqual(drops["by_reason"]["no_face_segments"], 1)
        self.assertEqual(drops["rejected_segments"]["face lost"], 2)

    def test_writes_the_report_next_to_the_wave(self):
        self.write(self.wave / "sources-seat0.jsonl", [{"video_id": "v1"}])
        out = self.wave / "quality-report.json"
        self.assertFalse(out.exists())
        argv = sys.argv
        sys.argv = ["wave_report.py", "--wave", str(self.wave), "--pool", str(self.pool)]
        try:
            self.assertEqual(wr.main(), 0)
        finally:
            sys.argv = argv
        report = json.loads(out.read_text())
        self.assertEqual(report["wave"], "vsr-en-ssl-w8")
        self.assertEqual(report["stages"]["queued_videos"], 1)
        self.assertIn("as_of", report)

    def test_empty_wave_is_still_a_report(self):
        owner, _ = wr.wave_sources(self.wave)
        stages = wr.stage_counts(self.wave, self.pool, owner)
        self.assertEqual(stages["queued_videos"], 0)
        self.assertEqual(stages["pooled_hours"], 0.0)


if __name__ == "__main__":
    unittest.main()
