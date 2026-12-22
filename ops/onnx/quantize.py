"""Shrink the exported graph for shipping.

    uv run python ops/onnx/quantize.py

Writes COMILLA_ONNX_DIR/encoder_ctc.int8.onnx next to the FP32 graph it was built from. The FP32
graph is never modified.

Three passes, in this order:

  pointwise   The conformer block has two 1x1 convolutions per layer (24 in total). A 1x1
              convolution is a matrix multiplication, so it is rewritten as
              Transpose -> MatMul -> (+bias) -> Transpose. That lets it ride the same int8 path as
              every other linear layer instead of staying FP32.

  int8        The matrix multiplications with a constant weight (every linear layer and the
              rewritten pointwise convolutions) become dynamic int8: int8 weights per channel,
              activations quantised at run time. The attention's QK and AV products have no
              constant weight and stay FP32.

  fp16        The dense convolutions of the visual front-end (the 3D stem and the ResNet trunk)
              are stored as FP16 with a Cast back to FP32. The runtime folds the Cast when it
              loads the graph, so the arithmetic stays FP32 and only the file gets smaller. The
              depthwise convolutions of the conformer block are tiny and stay FP32.

Everything here uses standard ONNX operators: no contrib op, so the graph loads in onnxruntime,
onnxruntime-web and any other runtime that speaks opset 17.

The relative-position table was already trimmed before the export (see common.load_model), so this
step does not touch the graph's shape.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from common import OUT, sha256

# Which convolutions belong to which part of the network, by the name the exporter gives them.
CONV_GROUPS = {
    "pointwise": r"/conv_module/pointwise_cov",
    "depthwise": r"/conv_module/depthwise_conv",
    "stem": r"/frontend/frontend3D/",
    "trunk": r"/frontend/trunk/",
}
# The dense convolutions of the front-end: stored as FP16.
FP16_GROUPS = ("stem", "trunk")


def conv_group(name: str) -> str:
    for group, pattern in CONV_GROUPS.items():
        if re.search(pattern, name):
            return group
    return "other"


def constant_of(node) -> np.ndarray | None:
    if node.op_type != "Constant":
        return None
    for attribute in node.attribute:
        if attribute.name == "value":
            return numpy_helper.to_array(attribute.t)
    return None


def rewrite_pointwise_as_matmul(model) -> int:
    """Conv1d(k=1) is a matrix multiplication. Write it as one.

    The convolution reads [batch, channel, time] and produces [batch, out, time]; the matrix
    product reads [batch, time, channel] and produces [batch, time, out]. Two transposes around
    the product turn one into the other, and the weight is transposed to match.
    """
    graph = model.graph
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    targets = {node.name for node in graph.node
               if node.op_type == "Conv" and conv_group(node.name) == "pointwise"}
    kept, dropped, rewritten = [], set(), 0
    for node in graph.node:
        if node.name not in targets:
            kept.append(node)
            continue
        attributes = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        weight = initializers[node.input[1]]
        if (list(weight.dims)[2:] != [1]
                or attributes.get("group", 1) != 1
                or list(attributes.get("strides", [1])) != [1]
                or list(attributes.get("pads", [0, 0])) != [0, 0]
                or list(attributes.get("dilations", [1])) != [1]):
            kept.append(node)
            continue
        # [out, in, 1] -> [in, out]
        values = np.ascontiguousarray(numpy_helper.to_array(weight)[:, :, 0].T)
        name = f"{weight.name}_matmul"
        graph.initializer.append(numpy_helper.from_array(values, name))
        dropped.add(weight.name)
        transposed, product = f"{node.name}_in", f"{node.name}_mm"
        kept.append(helper.make_node("Transpose", [node.input[0]], [transposed],
                                     name=f"{node.name}_t_in", perm=[0, 2, 1]))
        kept.append(helper.make_node("MatMul", [transposed, name], [product], name=f"{node.name}_mm"))
        if len(node.input) > 2 and node.input[2]:
            biased = f"{node.name}_add"
            kept.append(helper.make_node("Add", [product, node.input[2]], [biased],
                                         name=f"{node.name}_bias"))
            kept.append(helper.make_node("Transpose", [biased], [node.output[0]],
                                         name=f"{node.name}_t_out", perm=[0, 2, 1]))
        else:
            kept.append(helper.make_node("Transpose", [product], [node.output[0]],
                                         name=f"{node.name}_t_out", perm=[0, 2, 1]))
        rewritten += 1
    used = {input for node in kept for input in node.input}
    for tensor in [t for t in graph.initializer if t.name in dropped and t.name not in used]:
        graph.initializer.remove(tensor)
    del graph.node[:]
    graph.node.extend(kept)
    return rewritten


def store_weights_as_fp16(model, names: set[str]) -> int:
    """Store the given weights as FP16 and cast them back where they are read.

    The runtime folds the Cast while it loads the graph, so this only changes the file.
    """
    graph = model.graph
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    casts, done = [], {}
    for node in graph.node:
        if node.name not in names:
            continue
        weight = initializers[node.input[1]]
        if weight.name not in done:
            values = numpy_helper.to_array(weight).astype(np.float16)
            graph.initializer.append(numpy_helper.from_array(values, f"{weight.name}_fp16"))
            casts.append(helper.make_node("Cast", [f"{weight.name}_fp16"], [f"{weight.name}_fp32"],
                                          name=f"{weight.name}_cast", to=TensorProto.FLOAT))
            done[weight.name] = f"{weight.name}_fp32"
        node.input[1] = done[weight.name]
    used = {input for node in list(graph.node) + casts for input in node.input}
    for tensor in [t for t in graph.initializer if t.name in done and t.name not in used]:
        graph.initializer.remove(tensor)
    nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(casts + nodes)
    return len(done)


def describe(path: Path) -> dict:
    model = onnx.load(str(path))
    ops = Counter(node.op_type for node in model.graph.node)
    return {
        "mb": round(path.stat().st_size / 1e6, 1),
        "sha256": sha256(path),
        "ops": {op: count for op, count in ops.most_common() if op in {
            "MatMul", "MatMulInteger", "Conv", "Cast", "DynamicQuantizeLinear",
            "DequantizeLinear", "ConvInteger", "Gemm"}},
        "contrib_ops": sorted({node.op_type for node in model.graph.node
                                if node.domain == "com.microsoft"}),
        "opsets": {opset.domain or "ai.onnx": opset.version for opset in model.opset_import},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=OUT / "encoder_ctc.onnx")
    parser.add_argument("--out", type=Path, default=OUT / "encoder_ctc.int8.onnx")
    parser.add_argument("--work", type=Path, default=OUT / "quantize-work")
    args = parser.parse_args()

    if not args.source.is_file():
        raise SystemExit(f"{args.source} is missing; run export.py first")
    args.work.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    # 1. the 1x1 convolutions become matrix multiplications
    model = onnx.load(str(args.source))
    rewritten = rewrite_pointwise_as_matmul(model)
    surgery = args.work / "pointwise.onnx"
    onnx.save(model, str(surgery))
    del model
    print(f"rewrote {rewritten} pointwise convolutions as MatMul")

    # 2. shape inference, without the runtime's graph optimisation: the optimisation would fold
    #    MatMul+Add into Gemm, and the dynamic quantiser only looks at MatMul.
    prepared = args.work / "prepared.onnx"
    from onnxruntime.quantization.shape_inference import quant_pre_process

    try:
        quant_pre_process(str(surgery), str(prepared), skip_optimization=True, auto_merge=True)
        print("shape inference: symbolic")
    except Exception as error:  # noqa: BLE001 - the plain inference is enough as a fallback
        print(f"shape inference: symbolic failed ({error!r:.60}), using plain inference")
        quant_pre_process(str(surgery), str(prepared), skip_optimization=True,
                          skip_symbolic_shape=True)

    # 3. the matrix multiplications with a constant weight become dynamic int8
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantised = args.work / "int8.onnx"
    quantize_dynamic(str(prepared), str(quantised), op_types_to_quantize=["MatMul"],
                     per_channel=True, weight_type=QuantType.QInt8,
                     extra_options={"MatMulConstBOnly": True})

    # 4. the dense front-end convolutions are stored as FP16
    model = onnx.load(str(quantised))
    fp16_names = {node.name for node in model.graph.node
                  if node.op_type == "Conv" and conv_group(node.name) in FP16_GROUPS}
    stored = store_weights_as_fp16(model, fp16_names)
    del model.graph.value_info[:]
    onnx.save(model, str(args.out))
    print(f"stored {stored} front-end convolution weights as fp16")

    report = {"source": str(args.source), "out": str(args.out), "pointwise_as_matmul": rewritten,
              "fp16_weights": stored, "seconds": round(time.perf_counter() - start, 1),
              **describe(args.out)}
    (OUT / "quantize.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report["ops"], indent=1))
    print(f"{args.out} {report['mb']} MB in {report['seconds']} s")


if __name__ == "__main__":
    main()
