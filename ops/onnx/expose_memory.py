"""Add a `memory` output to an encoder+CTC graph without changing the weights.

    uv run python ops/onnx/expose_memory.py --in encoder_ctc.int8.onnx --out encoder_ctc.int8.with_memory.onnx

The published encoder graph only emits CTC `log_probs`. The attention decoder
step (`decoder_step.onnx`) needs the encoder hidden state `[1, T, 768]`, which
is already computed as `encoder.after_norm` and then consumed by the CTC head.
This script exposes that tensor as a second graph output named `memory`. The
arithmetic of `log_probs` is unchanged; only an Identity node is added.

Idempotent: a graph that already has a `memory` output is copied as-is.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from common import OUT


AFTER_NORM = "/encoder/after_norm/LayerNormalization_output_0"


def find_after_norm(graph) -> str:
    for node in graph.node:
        if node.op_type == "LayerNormalization" and "after_norm" in (node.name or ""):
            return node.output[0]
        if AFTER_NORM in node.output:
            return AFTER_NORM
    for node in graph.node:
        if node.output and node.output[0] == AFTER_NORM:
            return AFTER_NORM
    raise SystemExit("no encoder.after_norm tensor in this graph; cannot expose memory")


def already_has_memory(graph) -> bool:
    return any(o.name == "memory" for o in graph.output)


def expose(model):
    import onnx
    from onnx import TensorProto, helper

    graph = model.graph
    if already_has_memory(graph):
        return model, False
    src = find_after_norm(graph)
    graph.node.append(
        helper.make_node("Identity", inputs=[src], outputs=["memory"], name="expose_memory")
    )
    graph.output.append(
        helper.make_tensor_value_info("memory", TensorProto.FLOAT, [1, "T", 768])
    )
    onnx.checker.check_model(model, full_check=False)
    return model, True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in", dest="src", type=Path,
                        default=OUT / "encoder_ctc.int8.onnx")
    parser.add_argument("--out", dest="dst", type=Path,
                        default=OUT / "encoder_ctc.int8.with_memory.onnx")
    args = parser.parse_args()
    if not args.src.is_file():
        raise SystemExit(f"missing {args.src}; run ops/onnx/quantize.py first")

    import onnx

    model = onnx.load(str(args.src), load_external_data=False)
    model, changed = expose(model)
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    if not changed and args.src.resolve() != args.dst.resolve():
        shutil.copy2(args.src, args.dst)
        print(f"{args.src} already exposes memory; copied to {args.dst}")
        return
    if not changed:
        print(f"{args.src} already exposes memory")
        return
    onnx.save(model, str(args.dst))
    print(f"wrote {args.dst} ({args.dst.stat().st_size / 1e6:.1f} MB) with outputs "
          f"{[o.name for o in model.graph.output]}")


if __name__ == "__main__":
    main()
