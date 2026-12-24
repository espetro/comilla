"""QAT fake-quant vs the weights ORT actually stores.

The whole value of quantization-aware training rests on one claim: the
fake-quantized weight is the value the deployed runtime uses. This test
exports a MatMul with a constant fp32 weight, quantizes it with
``onnxruntime.quantization.quantize_dynamic(per_channel=True, QInt8)`` — the
exact call ``ops/onnx/quantize.py`` makes — and compares the stored int8
codes and scales with our fake quantizer's output.

Layout matters. ONNX stores the MatMul weight transposed (``[in, out]``), and
ORT computes one scale per axis 1 of that stored tensor, i.e. one per output
channel of the logical weight. Our fake quantizer works on the logical
``nn.Linear.weight`` (``[out, in]``) and scales per output channel (axis 0),
so ORT's stored tensor is transposed back before comparing.

Skips when onnxruntime is absent: the test must not require a heavyweight
dependency to run the rest of the suite.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ops.vsr_train import qat

try:
    import numpy as np
    import onnx
    import onnxruntime.quantization as oq
    from onnx import TensorProto, helper, numpy_helper
    import torch

    HAVE_DEPS = True
except ImportError:  # pragma: no cover - optional dependency
    HAVE_DEPS = False


@unittest.skipUnless(HAVE_DEPS, "onnxruntime/onnx/torch are not installed")
class TestORTParity(unittest.TestCase):
    def _export_and_quantize(self, tmp: Path, weight: np.ndarray):
        rows, cols = weight.shape
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [4, cols])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [4, rows])
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["x", "w"], ["y"], name="matmul")],
            "matmul_graph",
            [x],
            [y],
            initializer=[numpy_helper.from_array(weight.T.copy(), name="w")],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 10
        src = tmp / "matmul.onnx"
        dst = tmp / "matmul.int8.onnx"
        onnx.save(model, str(src))
        oq.quantize_dynamic(
            str(src),
            str(dst),
            per_channel=True,
            weight_type=oq.QuantType.QInt8,
            extra_options={"MatMulConstBOnly": True},
        )
        quantized = onnx.load(str(dst))
        inits = {t.name: numpy_helper.to_array(t) for t in quantized.graph.initializer}
        return inits["w_quantized"], inits["w_scale"].reshape(-1)

    def test_codes_and_scales_match_ort_exactly(self):
        rng = np.random.default_rng(42)
        rows, cols = 16, 32
        weight = (rng.standard_normal((rows, cols)) * 0.35).astype(np.float32)
        # A tiny and a huge output channel: a per-tensor scale would fail.
        weight[0] *= 0.01
        weight[1] *= 5.0

        with tempfile.TemporaryDirectory() as tmp:
            stored, scales = self._export_and_quantize(Path(tmp), weight)

        ort_codes = stored.T.astype(np.int32)  # [out, in]
        our_scale = np.abs(weight).max(axis=1, keepdims=True) / 127.0
        our_codes = np.clip(np.round(weight / our_scale), -127, 127)

        self.assertTrue(
            np.array_equal(our_codes, ort_codes),
            f"max code diff {np.abs(our_codes - ort_codes).max()}",
        )
        self.assertTrue(
            np.allclose(scales, np.abs(weight).max(axis=1) / 127.0, rtol=1e-6),
        )

    def test_dequantized_values_match_ort_exactly(self):
        rng = np.random.default_rng(7)
        weight = (rng.standard_normal((12, 24)) * 0.5).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            stored, scales = self._export_and_quantize(Path(tmp), weight)

        ort_dequant = stored.T.astype(np.float32) * scales.reshape(-1, 1)
        ours = qat.fake_quantize_per_channel_symmetric(
            torch.from_numpy(weight.copy()), bits=8
        ).detach().numpy()
        self.assertTrue(np.allclose(ours, ort_dequant, atol=1e-6))

    def test_an_all_zero_output_channel_dequantizes_the_same(self):
        # ORT stores a scale of 1.0 for an all-zero channel; the fake quantizer
        # clamps to 1e-12 so the division stays finite. The codes are zero in
        # both, so the dequantized row is zero either way. What matters is the
        # value, not the scale on a row that carries no information.
        rng = np.random.default_rng(11)
        weight = (rng.standard_normal((8, 16)) * 0.3).astype(np.float32)
        weight[0] = 0.0
        with tempfile.TemporaryDirectory() as tmp:
            stored, scales = self._export_and_quantize(Path(tmp), weight)

        self.assertTrue(np.array_equal(stored.T[0], np.zeros(16, dtype=np.int8)))
        ours = qat.fake_quantize_per_channel_symmetric(
            torch.from_numpy(weight.copy()), bits=8
        ).detach().numpy()
        ort_dequant = stored.T.astype(np.float32) * scales.reshape(-1, 1)
        self.assertTrue(np.allclose(ours, ort_dequant, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
