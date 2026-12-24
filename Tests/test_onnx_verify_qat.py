"""The QAT checkpoint verifier's quantization checks.

``ops/onnx/verify_qat.py`` reads a checkpoint from a QAT run and asks whether
the shipping path still holds. The helpers it leans on are what this pins:

  - the codes the fake quantizer produces are the codes ORT stores, on real
    weight shapes rather than a synthetic matrix;
  - the per-channel scale is recoverable, and an all-zero row is not a
    failure.

Skips when torch or onnxruntime is absent: the suite must run without the
heavyweight dependencies.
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
    import numpy as np
    import onnx
    import onnxruntime.quantization
    import torch

    HAVE_DEPS = True
except ImportError:  # pragma: no cover - optional dependency
    HAVE_DEPS = False

_spec = importlib.util.spec_from_file_location("comilla_onnx_verify_qat", ONNX_DIR / "verify_qat.py")
verify_qat = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = verify_qat
_spec.loader.exec_module(verify_qat)


@unittest.skipUnless(HAVE_DEPS, "torch/onnx/onnxruntime are not installed")
class TestShippingEquivalence(unittest.TestCase):
    def test_codes_match_ort_on_a_realistic_linear_shape(self):
        import tempfile

        rng = np.random.default_rng(7)
        weight = torch.from_numpy((rng.standard_normal((768, 768)) * 0.02).astype(np.float32))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(verify_qat.codes_match_ort(weight, Path(tmp), "linear"))

    def test_an_all_zero_row_does_not_break_the_scale(self):
        import tempfile

        weight = torch.randn(8, 16)
        weight[0] = 0.0
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(verify_qat.codes_match_ort(weight, Path(tmp), "zero-row"))

    def test_a_per_channel_scale_is_required(self):
        import tempfile

        weight = torch.randn(8, 16) * 0.1
        # One output channel much larger than the rest: a per-tensor scale
        # would put every other row on a single code.
        weight[3] *= 100
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(verify_qat.codes_match_ort(weight, Path(tmp), "skewed"))

    def test_fake_quant_codes_are_integers_inside_the_int8_range(self):
        weight = torch.randn(16, 32)
        codes, scale = verify_qat.fake_quant_codes(weight)
        self.assertTrue(torch.equal(codes, torch.round(codes)))
        self.assertLessEqual(float(codes.abs().max()), verify_qat.INT8_MAX)
        self.assertEqual(tuple(scale.shape[:1]), (16,))


if __name__ == "__main__":
    unittest.main()
