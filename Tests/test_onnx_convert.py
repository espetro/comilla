"""The ONNX converter reads a Lightning training checkpoint.

``ops/onnx/convert.py`` turns a checkpoint into ``model.pth``, the file the
exporter loads. Two sources feed it: the published SafeTensors file, and a
checkpoint from a training run in ``ops/vsr_train`` (comilla-vsr repo).

The training checkpoint nests the weights one level deeper, under ``model.*``,
and carries its own vocabulary size: a probe trains on a small token table, so
the network it was trained for is not the shipping one. These tests pin the
mapping and the refusal to guess.

Skips when torch is absent: the test must not require a heavyweight
dependency to run the rest of the suite.
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ONNX_DIR = ROOT / "ops" / "onnx"
if str(ONNX_DIR) not in sys.path:
    sys.path.insert(0, str(ONNX_DIR))

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # pragma: no cover - optional dependency
    HAVE_TORCH = False

_spec = importlib.util.spec_from_file_location("comilla_onnx_convert", ONNX_DIR / "convert.py")
convert = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = convert
_spec.loader.exec_module(convert)


@unittest.skipUnless(HAVE_TORCH, "torch is not installed")
class TestLightningCheckpoint(unittest.TestCase):
    def _checkpoint(self, path: Path, vocab: int = 244, hidden: int = 8):
        torch.save(
            {
                "state_dict": {
                    "model.ctc.ctc_lo.weight": torch.zeros(vocab, hidden),
                    "model.ctc.ctc_lo.bias": torch.zeros(vocab),
                    "model.proj_encoder.weight": torch.zeros(hidden, hidden),
                    "model.encoder.encoders.0.self_attn.linear_q.weight": torch.zeros(hidden, hidden),
                    "model.decoder.output_layer.weight": torch.zeros(vocab, hidden),
                    # Anything outside the model namespace is not ours to export.
                    "optimizer_state_thing": torch.zeros(3),
                },
                "hyper_parameters": {"qat_schedule": "final-fraction", "qat_bits": 8},
                "epoch": 1,
            },
            path,
        )
        return path

    def test_model_prefix_is_stripped(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = self._checkpoint(Path(tmp) / "last.ckpt")
            state = convert.from_lightning(ckpt)
            self.assertIn("ctc.ctc_lo.weight", state)
            self.assertIn("proj_encoder.weight", state)
            self.assertIn("decoder.output_layer.weight", state)
            # Keys outside the model namespace are not exported.
            self.assertNotIn("optimizer_state_thing", state)
            for key in state:
                self.assertFalse(key.startswith("model."))

    def test_the_vocabulary_comes_from_the_checkpoint(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = self._checkpoint(Path(tmp) / "last.ckpt", vocab=244)
            state = convert.from_lightning(ckpt)
            self.assertEqual(int(state["ctc.ctc_lo.weight"].shape[0]), 244)

    def test_a_checkpoint_without_model_entries_is_refused(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "last.ckpt"
            torch.save({"state_dict": {"loss": torch.zeros(1)}}, ckpt)
            with self.assertRaises(SystemExit):
                convert.from_lightning(ckpt)

    def test_a_plain_state_dict_is_accepted(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "last.ckpt"
            torch.save({"model.ctc.ctc_lo.weight": torch.zeros(244, 8)}, ckpt)
            state = convert.from_lightning(ckpt)
            self.assertIn("ctc.ctc_lo.weight", state)


@unittest.skipUnless(HAVE_TORCH, "torch is not installed")
class TestVocabulary(unittest.TestCase):
    def test_vocab_size_comes_from_the_ctc_head(self):
        state = {"ctc.ctc_lo.weight": torch.zeros(244, 768)}
        self.assertEqual(convert.vocab_size(state), 244)

    def test_vocab_size_refuses_a_checkpoint_without_a_ctc_head(self):
        with self.assertRaises(SystemExit):
            convert.vocab_size({"encoder.weight": torch.zeros(1)})

    def test_token_table_matches_the_checkpoint_vocabulary(self):
        units = "\n".join(f"piece{i} {i + 2}" for i in range(242)) + "\n"
        tokens = convert.token_table(units, 244)
        self.assertEqual(len(tokens), 244)
        self.assertEqual(tokens[0], "<blank>")
        self.assertEqual(tokens[-1], "<eos>")
        self.assertEqual(tokens[1], "piece0")

    def test_token_table_refuses_a_mismatched_units_file(self):
        units = "\n".join(f"piece{i} {i + 2}" for i in range(500)) + "\n"
        with self.assertRaises(SystemExit):
            convert.token_table(units, 244)


if __name__ == "__main__":
    unittest.main()
