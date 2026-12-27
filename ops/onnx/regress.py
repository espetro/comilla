"""Compare PyTorch, the FP32 graph and the INT8 graph on the same inputs.

    uv run python ops/onnx/regress.py

Every input is run through all three and compared. The report goes to
COMILLA_ONNX_DIR/regression.json and to the terminal as a table.

Exit code 0: every gate passed. 1: a gate failed. 2: an input or a model was missing.

The gates:

  fp32 against PyTorch    the graph must compute the same model. Any log-probability may move by
                          at most 5e-3 (float noise that grows with the length of the utterance)
                          and the per-frame argmax must agree on at least 99% of the frames.
  int8 against PyTorch    the quantised graph may drift further, but the per-frame argmax must
                          still agree on at least 95% of the frames on the speech clips.
  size                    the quantised graph must stay under 220 MB.

Seeded noise is an exactness check and says nothing about speech. The speech clips are the ones
fixtures.sh makes; they are what the agreement gates are about.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from common import OUT, load_model, sha256

MAX_DRIFT = 5e-3
MIN_AGREEMENT_FP32 = 0.99
MIN_AGREEMENT_INT8 = 0.95
MAX_MB = 220.0
# The longest utterance the app accepts and the longest the graph accepts.
LONGEST = 400
MAX_FRAMES = 500


def decode(ids, tokens) -> str:
    """Greedy CTC: the best token per frame, repeats collapsed, blanks dropped."""
    pieces, previous = [], 0
    for token in ids:
        if token != previous and 0 < token < len(tokens) - 1:
            pieces.append(tokens[token])
        previous = token
    return "".join(pieces).replace("▁", " ").strip()


def load_clips(folder: Path) -> dict[str, "numpy.ndarray"]:
    import numpy as np

    clips = {}
    for path in sorted(folder.glob("*.gray")):
        pixels = np.fromfile(path, dtype=np.uint8)
        if pixels.size % (88 * 88):
            raise SystemExit(f"{path} is not a whole number of 88x88 frames")
        frames = pixels.reshape(-1, 88, 88).astype(np.float32)
        # The normalisation the app uses: /255, then (x - 0.421) / 0.165.
        clips[path.stem] = ((frames / 255.0 - 0.421) / 0.165)[None, None]
    return clips


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clips", type=Path, default=OUT / "fixtures", help="folder of *.gray clips")
    parser.add_argument("--fp32", type=Path, default=OUT / "encoder_ctc.onnx")
    parser.add_argument("--int8", type=Path, default=OUT / "encoder_ctc.int8.onnx")
    parser.add_argument("--report", type=Path, default=OUT / "regression.json")
    args = parser.parse_args()

    import numpy as np
    import onnxruntime as ort
    import torch

    missing = [str(path) for path in (args.fp32, args.int8) if not path.is_file()]
    if missing:
        print(f"missing: {', '.join(missing)}; run export.py and quantize.py first", file=sys.stderr)
        sys.exit(2)

    clips = load_clips(args.clips)
    inputs = dict(clips)
    random = np.random.default_rng(0)
    for frames in (37, 73, 151):
        inputs[f"noise-{frames}"] = random.standard_normal((1, 1, frames, 88, 88), dtype=np.float32)
    if not clips:
        print(f"warning: no clips in {args.clips}; the speech gates have nothing to work on",
              file=sys.stderr)

    tokens = json.loads((OUT / "tokens.json").read_text(encoding="utf-8"))
    model = load_model()
    sessions = {"fp32": ort.InferenceSession(str(args.fp32), providers=["CPUExecutionProvider"]),
                "int8": ort.InferenceSession(str(args.int8), providers=["CPUExecutionProvider"])}

    rows, failures = [], []
    for name, video in inputs.items():
        with torch.no_grad():
            expected = model(torch.from_numpy(video)).numpy()
        row = {"input": name, "frames": int(video.shape[2]),
               "input_sha256": hashlib.sha256(video.tobytes()).hexdigest(),
               "torch_text": decode(expected.argmax(-1).tolist(), tokens)}
        for kind, session in sessions.items():
            start = time.perf_counter()
            got = session.run(None, {"video": video})[0]
            row[f"{kind}_ms"] = round((time.perf_counter() - start) * 1000, 1)
            row[f"{kind}_agreement"] = float((got.argmax(-1) == expected.argmax(-1)).mean())
            row[f"{kind}_drift"] = float(np.abs(got - expected).max())
            row[f"{kind}_text"] = decode(got.argmax(-1).tolist(), tokens)
        if row["fp32_agreement"] < MIN_AGREEMENT_FP32 or row["fp32_drift"] > MAX_DRIFT:
            failures.append(f"{name}: the FP32 graph differs from PyTorch "
                            f"(agreement {row['fp32_agreement']:.1%}, drift {row['fp32_drift']:.2e})")
        if row["int8_agreement"] < MIN_AGREEMENT_INT8:
            failures.append(f"{name}: the INT8 graph differs from PyTorch "
                            f"(agreement {row['int8_agreement']:.1%})")
        rows.append(row)

    speech = [row["int8_agreement"] for row in rows if not row["input"].startswith("noise-")]
    mean_speech = sum(speech) / len(speech) if speech else 0.0
    if speech and mean_speech < MIN_AGREEMENT_INT8:
        failures.append(f"mean INT8 agreement on the speech clips is {mean_speech:.1%}")

    size = args.int8.stat().st_size / 1e6
    if size > MAX_MB:
        failures.append(f"the INT8 graph is {size:.1f} MB, over the {MAX_MB:.0f} MB limit")

    for frames in (LONGEST, MAX_FRAMES):
        shape = sessions["int8"].run(None, {"video": np.zeros((1, 1, frames, 88, 88), np.float32)})[0].shape
        if shape != (frames, len(tokens)):
            failures.append(f"the INT8 graph returns {shape} for {frames} frames")

    print("| input | T | fp32 agreement / drift | int8 agreement / drift | same text |")
    print("|---|---|---|---|---|")
    for row in rows:
        print(f"| {row['input']} | {row['frames']} | "
              f"{row['fp32_agreement']:.2%} / {row['fp32_drift']:.1e} | "
              f"{row['int8_agreement']:.2%} / {row['int8_drift']:.2f} | "
              f"{'yes' if row['int8_text'] == row['torch_text'] else 'no'} |")
    for kind, path in (("fp32", args.fp32), ("int8", args.int8)):
        print(f"{kind}: {path.stat().st_size / 1e6:.1f} MB sha256 {sha256(path)}")
    if speech:
        print(f"mean INT8 agreement on the speech clips: {mean_speech:.2%}")
    print("\n".join(f"FAIL {failure}" for failure in failures) or "PASS")

    args.report.write_text(json.dumps({
        "onnxruntime": ort.__version__,
        "torch": torch.__version__,
        "files": {kind: {"mb": round(path.stat().st_size / 1e6, 1), "sha256": sha256(path)}
                  for kind, path in (("fp32", args.fp32), ("int8", args.int8))},
        "inputs": rows,
        "mean_int8_agreement_speech": mean_speech,
        "failures": failures,
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
