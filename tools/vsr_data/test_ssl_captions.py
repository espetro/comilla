"""uv run --with numpy python -m unittest tools/vsr_data/test_ssl_captions.py"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ssl_captions as sc  # noqa: E402


def track(auto: bool) -> str:
    segs = [{"utf8": "one"}, {"utf8": " two", "tOffsetMs": 1000}] if auto else [{"utf8": "one two"}]
    return json.dumps({"events": [{"tStartMs": 1000, "dDurationMs": 2000, "segs": segs}]})


class SlicingTest(unittest.TestCase):
    def test_joins_words_split_across_segments(self):
        segs = [{"utf8": "TH"}, {"utf8": "E ", "tOffsetMs": 100}, {"utf8": "BO", "tOffsetMs": 200},
                {"utf8": "Y", "tOffsetMs": 300}]
        words = sc.parse_words(json.dumps({"events": [{"tStartMs": 1000, "segs": segs}]}))[1]
        self.assertEqual([(w[0], w[2]) for w in words], [(1.0, "THE"), (1.2, "BOY")])

    def test_edge_words_may_float_but_wrong_audio_fails(self):
        words = [(0.5 * i, None, f"w{i}") for i in range(20)]
        clip = {"clip_id": "a", "video_id": "v", "section": [2.0, 6.0]}
        inner = " ".join(f"w{i}" for i in range(5, 12))
        self.assertTrue(sc.Judge({"v": words}, {"a": inner}).score(clip, sc.DEFAULT_PARAMS)[1])
        other = " ".join(f"x{i}" for i in range(8))
        self.assertFalse(sc.Judge({"v": words}, {"a": other}).score(clip, sc.DEFAULT_PARAMS)[1])

    def test_kinds_and_word_times(self):
        self.assertEqual(sc.parse_words(track(True))[0], "auto")
        kind, words = sc.parse_words(track(False))
        self.assertEqual((kind, [w[2] for w in words]), ("subs", ["one", "two"]))
        self.assertAlmostEqual(words[-1][1], 3.0)

    def test_slice_keeps_words_by_midpoint(self):
        words = sc.parse_words(track(True))[1]
        self.assertEqual(sc.slice_words(words, [0, 1.6], sc.DEFAULT_PARAMS), "one")
        self.assertEqual(sc.slice_words(words, [1.6, 4], sc.DEFAULT_PARAMS), "two")
        self.assertEqual(sc.slice_words(words, [0, 1.6], {**sc.DEFAULT_PARAMS, "offset_s": 1.0}), "")


def synthetic(shift_s: float):
    """Videos whose captions are stamped shift_s late relative to what is heard."""
    rng = np.random.default_rng(0)
    tracks, heard, clips = {}, {}, []
    for v in range(40):
        vid = f"video{v}"
        words = [(i * 0.5, None, f"w{v}x{i}x{rng.integers(1e9)}") for i in range(200)]
        tracks[vid] = [(s + shift_s, e, w) for s, e, w in words]
        for c in range(6):
            start = 3.0 + c * 7
            clip = {"clip_id": f"{vid}-{c}", "video_id": vid, "section": [start, start + 3]}
            heard[clip["clip_id"]] = " ".join(w for s, _, w in words if start <= s + 0.25 < start + 3)
            clips.append(clip)
    return tracks, heard, clips


class TuningTest(unittest.TestCase):
    def test_promotes_a_fix_for_late_captions(self):
        tracks, heard, clips = synthetic(1.0)  # past what EDGE_S absorbs
        judge = sc.Judge(tracks, heard)
        params, report = sc.tune(judge, clips, dict(sc.DEFAULT_PARAMS), lambda *a, **k: None)
        self.assertTrue(report["promoted"])
        self.assertGreater(report["candidate"]["pass_rate"], report["incumbent"]["pass_rate"] + 0.3)

    def test_keeps_good_params(self):
        tracks, heard, clips = synthetic(0.0)
        params, report = sc.tune(sc.Judge(tracks, heard), clips, dict(sc.DEFAULT_PARAMS),
                                 lambda *a, **k: None)
        self.assertFalse(report["promoted"])
        self.assertEqual(params, sc.DEFAULT_PARAMS)


class SpeakerTest(unittest.TestCase):
    def items(self, coupled: bool):
        rng = np.random.default_rng(1)
        out = []
        for i in range(90):
            sound = np.convolve(rng.random(250), np.ones(5) / 5, mode="same").astype(np.float32)
            mouth = sound + 0.1 * rng.random(250) if coupled else rng.random(250)
            out.append((f"g{i}", {"motion": mouth, "dark": mouth}, sound))
        return out

    def test_gates_only_when_it_separates(self):
        self.assertTrue(sc.calibrate_sync(self.items(True))["usable"])
        self.assertFalse(sc.calibrate_sync(self.items(False))["usable"])


if __name__ == "__main__":
    unittest.main()
