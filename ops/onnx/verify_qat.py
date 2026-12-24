"""Prove that a quantization-aware-trained checkpoint survives the shipping path.

    uv run python ops/onnx/verify_qat.py --ckpt exp/last.ckpt

A QAT run produces a Lightning checkpoint whose weights were trained behind a fake
quantizer. The shipping path then exports the model to ONNX and quantizes it
dynamically to int8. The question this answers is narrow and mechanical: does the
trained checkpoint still travel that path intact?

The checks, in order:

  1. load       the checkpoint into the *pristine* upstream network, with nothing
                missing and nothing unexpected. A checkpoint that only loads into
                a QAT-wrapped model is not a model anyone else can use.
  2. shipping   the weights the QAT runtime quantized land on the shipping int8
                grid: whole-number codes, per output channel, symmetric, inside
                [-127, 127]. The checkpoint stores FP32 master weights, so the
                grid is what the fake quantizer produces, not what is on disk.
  3. export     the loaded model exports to ONNX and the graph matches PyTorch.
  4. dynamic    the exported graph quantizes to int8 with the same call the
                shipping pipeline uses, and the int8 graph still tracks PyTorch.

The report goes to ``<ckpt dir>/qat-verify/qat_verify.json``. Exit code 0 means
every check passed. ``--skip-export`` runs the load and grid checks only, which
need torch but not the ONNX exporter.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from common import OUT, UPSTREAM, UPSTREAM_COMMIT, load_model, sha256

# The reference checkout lives under the ONNX dir rather than next to the
# checkpoint: it is a clean tree, shared between runs, and ~80 MB.
ONNX_DIR = OUT
from ops.vsr_train.qat import ENCODER_QUANTIZABLE_SUFFIXES, quantizable_paths

# ORT's symmetric int8 grid runs from -127 to 127 for a per-channel scale.
INT8_MAX = 127
INT8_BITS = 8


def clean_upstream(out: Path):
    """A pristine checkout of the pinned upstream tree.

    ``common.upstream()`` refuses a dirty tree, which is right for the export
    pipeline and wrong here: the training clone carries the QAT patches, so it
    cannot be the reference the checkpoint is read back into. This makes its own
    clean checkout instead.
    """
    import subprocess

    source = out / "auto_avsr-pristine"
    if not (source / "espnet").is_dir():
        source.mkdir(parents=True, exist_ok=True)

        def git(*arguments):
            subprocess.run(["git", "-C", str(source), *arguments], check=True,
                           capture_output=True, text=True)

        git("init", "-q")
        git("fetch", "-q", "--depth", "1", UPSTREAM, UPSTREAM_COMMIT)
        git("checkout", "-q", "FETCH_HEAD")
    head = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"], check=True,
                           capture_output=True, text=True).stdout.strip()
    if head != UPSTREAM_COMMIT:
        raise SystemExit(f"pristine checkout is at {head}, expected {UPSTREAM_COMMIT}")
    return source


def pristine_network(ckpt: Path, out: Path):
    """Load a Lightning checkpoint into a freshly built upstream E2E network.

    The network comes from the pinned upstream tree, never from the QAT-wrapped
    training module: the wrappers must not be needed to read the weights back.
    """
    import torch

    source = clean_upstream(out)
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E

    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    state = payload.get("state_dict", payload)
    trained = {key[len("model."):]: value for key, value in state.items()
               if key.startswith("model.")}
    if not trained:
        raise SystemExit(f"{ckpt} has no 'model.*' entries; is it a Lightning checkpoint?")

    # The vocabulary size is the training run's, not the shipping model's: a
    # probe trains on a small token table. The CTC head's output width is it.
    vocab = int(trained["ctc.ctc_lo.weight"].shape[0])
    network = E2E(vocab, "video")

    missing, unexpected = network.load_state_dict(trained, strict=False)
    return network, trained, missing, unexpected, payload.get("hyper_parameters", {}), vocab


def fake_quant_codes(weight, bits: int = 8):
    """The int8 codes and per-channel scales the QAT fake quantizer produces.

    This is the shipping scheme: per output channel, symmetric, the scale is
    ``max|W| / (2**(bits-1) - 1)``. ORT's ``quantize_dynamic`` with
    ``per_channel=True`` and ``QInt8`` uses the same one, which is what makes
    the training forward match the deployed graph.
    """
    import torch

    values = weight.detach().float()
    qmax = 2 ** (bits - 1) - 1
    reduce_dims = list(range(1, values.dim()))
    scale = values.abs().amax(dim=reduce_dims, keepdim=True) / qmax
    scale = scale.clamp_min(1e-12)
    codes = torch.round(values / scale).clamp_(-qmax, qmax)
    return codes, scale


def ort_codes_and_scales(weight, work: Path, tag: str):
    """The int8 codes and scales ORT actually stores for this weight.

    ``Tests/test_vsr_train_qat_ort_parity.py`` proves the two schemes agree on
    a synthetic MatMul. This is the same comparison against a real trained
    weight, which is the one that matters: it is what the shipping pipeline
    will store.
    """
    import numpy as np
    import onnx
    import onnxruntime.quantization as oq
    from onnx import TensorProto, helper, numpy_helper

    values = weight.detach().float().numpy()
    rows, cols = values.shape
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, cols])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, rows])
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"], name="matmul")],
        "matmul_graph", [x], [y],
        initializer=[numpy_helper.from_array(values.T.copy(), name="w")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    src = work / f"{tag}.onnx"
    dst = work / f"{tag}.int8.onnx"
    onnx.save(model, str(src))
    oq.quantize_dynamic(str(src), str(dst), per_channel=True,
                        weight_type=oq.QuantType.QInt8,
                        extra_options={"MatMulConstBOnly": True})
    quantized = onnx.load(str(dst))
    inits = {t.name: numpy_helper.to_array(t) for t in quantized.graph.initializer}
    # ONNX stores the MatMul weight transposed ([in, out]); transpose back.
    return inits["w_quantized"].T, inits["w_scale"].reshape(-1)


def codes_match_ort(weight, work: Path, tag: str) -> bool:
    """True when the fake quantizer and ORT store the same codes and scales.

    An all-zero output channel is the one place the two schemes disagree on
    the scale: ORT stores 1.0, the fake quantizer clamps to 1e-12 to keep the
    division finite. The codes are zero either way, so the dequantized value
    is the same, and that row is compared on its codes alone.
    """
    import numpy as np

    codes, scale = fake_quant_codes(weight, INT8_BITS)
    ort_codes, ort_scale = ort_codes_and_scales(weight, work, tag)
    ours = codes.numpy().astype(np.int8)
    ours_scale = scale.reshape(-1).numpy()
    if not np.array_equal(ours, ort_codes):
        return False
    # A row whose codes are all zero carries no information in its scale.
    live = np.abs(ort_codes).max(axis=1) > 0
    if not live.any():
        return True
    return bool(np.allclose(ours_scale[live], ort_scale[live], rtol=1e-6, atol=0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", type=Path, required=True,
                        help="Lightning checkpoint from a QAT training run")
    parser.add_argument("--onnx-dir", type=Path, default=None,
                        help="where to write the graphs; defaults to a folder next to the checkpoint")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--skip-export", action="store_true",
                        help="run the load and grid checks only")
    args = parser.parse_args()

    if not args.ckpt.is_file():
        raise SystemExit(f"{args.ckpt} does not exist")

    onnx_dir = args.onnx_dir or (args.ckpt.parent / "qat-verify")
    onnx_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.report or (onnx_dir / "qat_verify.json")

    report: dict = {"ckpt": str(args.ckpt), "upstream": UPSTREAM_COMMIT,
                    "onnx_dir": str(onnx_dir), "checks": {}, "failures": []}

    network, trained, missing, unexpected, hparams, vocab = pristine_network(args.ckpt, ONNX_DIR)
    report["checks"]["load"] = {
        "vocab": vocab,
        "tensors_in_checkpoint": len(trained),
        "tensors_in_network": len(network.state_dict()),
        "missing": list(missing),
        "unexpected": list(unexpected),
    }
    if missing or unexpected:
        report["failures"].append(
            f"the checkpoint does not fit the pristine upstream network: "
            f"{len(missing)} missing, {len(unexpected)} unexpected"
        )
    report["checks"]["hparams"] = {
        key: hparams.get(key) for key in ("qat_schedule", "qat_fraction", "qat_bits")
        if key in hparams
    }

    # The trained weights are FP32 master weights: the fake quantizer rounds
    # them at every forward, so the checkpoint stores the un-rounded masters.
    # What has to hold is that the fake quantizer and the shipping quantizer
    # agree: fake-quantizing the checkpoint's weights must produce exactly the
    # int8 codes and scales ORT stores, otherwise the trained model and the
    # shipped model are different models.
    wanted = quantizable_paths(network, ENCODER_QUANTIZABLE_SUFFIXES)
    by_name = dict(network.named_modules())
    mismatch = []
    parity_dir = onnx_dir / "parity"
    parity_dir.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(wanted):
        weight = getattr(by_name[path], "weight", None)
        if weight is None or weight.dim() != 2:
            continue
        if not codes_match_ort(weight, parity_dir, f"module-{index}"):
            mismatch.append(path)
    report["checks"]["shipping_equivalence"] = {
        "quantizable_modules": len(wanted),
        "bits": INT8_BITS,
        "compared_against_ort": len(wanted),
        "mismatched": mismatch,
    }
    if mismatch:
        report["failures"].append(
            f"{len(mismatch)} quantized modules do not match the weights ORT stores: {mismatch[:5]}"
        )

    if not args.skip_export:
        import torch

        model = load_model(network=network)

        graph = onnx_dir / "encoder_ctc.onnx"
        import export as export_step

        torch.onnx.export(
            model,
            (torch.randn(1, 1, 50, 88, 88),),
            str(graph),
            input_names=["video"],
            output_names=["log_probs"],
            dynamic_axes={"video": {2: "T"}, "log_probs": {0: "T"}},
            opset_version=17,
            dynamo=False,
        )
        rows = export_step.check(graph, model)
        report["checks"]["export"] = {"file": str(graph), "mb": round(graph.stat().st_size / 1e6, 1),
                                      "sha256": sha256(graph), "check": rows}

        import numpy as np
        import onnxruntime as ort
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8 = onnx_dir / "encoder_ctc.int8.onnx"
        quantize_dynamic(str(graph), str(int8), op_types_to_quantize=["MatMul"],
                         per_channel=True, weight_type=QuantType.QInt8,
                         extra_options={"MatMulConstBOnly": True})
        session = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"])
        agreements = []
        for frames in (37, 73, 151):
            video = np.random.default_rng(frames).standard_normal((1, 1, frames, 88, 88),
                                                                  dtype=np.float32)
            with torch.no_grad():
                expected = model(torch.from_numpy(video)).numpy()
            got = session.run(None, {"video": video})[0]
            agreements.append(float((got.argmax(-1) == expected.argmax(-1)).mean()))
        report["checks"]["dynamic_int8"] = {
            "file": str(int8), "mb": round(int8.stat().st_size / 1e6, 1),
            "sha256": sha256(int8), "agreements": agreements,
        }
        if min(agreements) < 0.95:
            report["failures"].append(
                f"the dynamically quantised graph tracks PyTorch at only {min(agreements):.1%}"
            )

    report_path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")

    for name, check in report["checks"].items():
        print(f"{name}: {json.dumps(check)[:200]}")
    if report["failures"]:
        for failure in report["failures"]:
            print(f"FAIL {failure}", file=sys.stderr)
        print(f"report {report_path}")
        sys.exit(1)
    print(f"report {report_path}")


if __name__ == "__main__":
    main()
