"""Export the encoder and the CTC head to ONNX and check it against PyTorch.

    uv run python ops/onnx/export.py

Writes COMILLA_ONNX_DIR/encoder_ctc.onnx: the video front-end, the conformer encoder and the CTC
head, as one graph.

    input   video      float32  [1, 1, T, 88, 88]  normalised mouth crops
    output  log_probs  float32  [T, 5049]          log-probabilities, one row per frame

T is dynamic. The longest window the graph accepts is 500 frames (20 s at 25 fps); the app caps
utterances at 400 frames.

The check runs the same weights through PyTorch and through the exported graph and compares them.
Without it the export is just a file: the numbers are what say whether the graph is the model.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from common import OUT, load_model, sha256

# Frames the check runs at: a short utterance, a medium one and a long one.
LENGTHS = (37, 73, 151)
# How far the graph may drift from PyTorch. The drift is float noise that grows with T; what
# decoding sees is the argmax, so both are gated.
MAX_DRIFT = 5e-3
MIN_AGREEMENT = 0.99


def check(path: Path, model, lengths=LENGTHS) -> list[dict]:
    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rows = []
    for frames in lengths:
        video = np.random.default_rng(frames).standard_normal((1, 1, frames, 88, 88), dtype=np.float32)
        import torch

        with torch.no_grad():
            expected = model(torch.from_numpy(video)).numpy()
        start = time.perf_counter()
        got = session.run(None, {"video": video})[0]
        elapsed = time.perf_counter() - start
        drift = float(np.abs(got - expected).max())
        agreement = float((got.argmax(-1) == expected.argmax(-1)).mean())
        rows.append({"frames": frames, "max_drift": drift, "agreement": agreement,
                     "ort_ms": round(elapsed * 1000, 1)})
        print(f"T={frames:4d}: max|Δ|={drift:.2e} argmax agreement={agreement:.2%} "
              f"ort={elapsed * 1000:.0f} ms")
        if drift > MAX_DRIFT or agreement < MIN_AGREEMENT:
            raise SystemExit(f"the exported graph does not match PyTorch at T={frames}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT / "encoder_ctc.onnx")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--max-frames", type=int, default=500)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    import torch

    model = load_model(max_frames=args.max_frames)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    if not args.check_only:
        start = time.perf_counter()
        torch.onnx.export(
            model,
            (torch.randn(1, 1, 50, 88, 88),),
            str(args.out),
            input_names=["video"],
            output_names=["log_probs"],
            dynamic_axes={"video": {2: "T"}, "log_probs": {0: "T"}},
            opset_version=args.opset,
            dynamo=False,
        )
        print(f"exported {args.out} ({args.out.stat().st_size / 1e6:.0f} MB) "
              f"in {time.perf_counter() - start:.0f} s")

    rows = check(args.out, model)
    report = {
        "file": str(args.out),
        "mb": round(args.out.stat().st_size / 1e6, 1),
        "sha256": sha256(args.out),
        "opset": args.opset,
        "max_frames": args.max_frames,
        "check": rows,
    }
    (OUT / "export.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
