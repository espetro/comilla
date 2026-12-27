"""Export the attention decoder's beam-search step to ONNX and check it against PyTorch.

    uv run python ops/onnx/export_decoder.py

Writes COMILLA_ONNX_DIR/decoder_step.onnx: the upstream TransformerDecoder as a single
autoregressive step, caches in and out.

    input   tokens       int64    [B, U]         prefix token ids, last row is the new token
    input   memory       float32  [B, T, 768]    encoder output, passed once per utterance
    input   cache_0..5   float32  [B, U - 1, 768] per-layer decoder state, empty on the first step
    output  logp         float32  [B, vocab]    log-probabilities of the next token
    output  new_cache_0..5  float32  [B, U, 768] per-layer decoder state to feed the next step

B, U and T are dynamic. cache_i must always carry exactly one frame fewer than tokens: the
graph is traced without the upstream shape assertion, so a mismatched pair decodes silently
wrong. The caller keeps the caches per hypothesis; that is the same contract the upstream
beam search has (espnet.nets.pytorch_backend.decoder.TransformerDecoder.batch_score).

There is no mask input: a one-step query attends to its whole prefix, so every mask the
upstream code can build for this call is all-true, and the encoder memory arrives unpadded.

The check runs the same weights through PyTorch and through the exported graph and compares
them. Without it the export is just a file: the numbers are what say whether the graph is the
model.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from common import OUT, load_decoder, load_model, sha256

LAYERS = 6
DIM = 768


def vocab_size() -> int:
    """The token count of the converted model; a trained checkpoint is not 5049."""
    return len(json.loads((OUT / "tokens.json").read_text(encoding="utf-8")))
# (batch, prefix length, memory frames) triples the check runs at: the first decode step,
# a mid-utterance step and a long one.
SHAPES = ((1, 1, 73), (4, 17, 73), (40, 50, 151))
# How far the graph may drift from PyTorch. The decoder feeds a beam search whose next token
# is an argmax, so the log-probabilities are gated like the encoder export. The per-layer
# caches are intermediate activations one or two orders of magnitude larger; measured drift
# on realistic inputs is under 5e-4 (export_decoder.json in COMILLA_ONNX_DIR), so 5e-2 only
# catches real breakage such as a dropped layer. What protects decoding is the logp gate:
# a bad cache shows up at the next step's logp.
MAX_DRIFT = 5e-3
CACHE_MAX_DRIFT = 5e-2
MIN_AGREEMENT = 0.99


class DecoderStep:
    """Wraps the upstream decoder so the cache list becomes explicit graph in/outputs."""

    def __init__(self, decoder):
        import torch

        class Step(torch.nn.Module):
            def __init__(self, decoder):
                super().__init__()
                self.decoder = decoder

            def forward(self, tokens, memory, *caches):
                logp, new_cache = self.decoder.forward_one_step(
                    tokens, None, memory, None, cache=list(caches)
                )
                return (logp, *new_cache)

        self.module = Step(decoder).eval()
        self.torch = torch

    def reference(self, tokens, memory, caches):
        """What the upstream module itself produces for the same step."""
        with self.torch.no_grad():
            return self.module.decoder.forward_one_step(
                tokens, None, memory, None, cache=list(caches)
            )

    def realistic(self, model, batch, prefix, frames, seed):
        """Inputs a real beam search would see: encoder memory from noise video, and caches
        rolled forward step by step, not random numbers at random scales."""
        import numpy as np
        import torch

        video = torch.from_numpy(
            np.random.default_rng(seed).standard_normal((1, 1, frames, 88, 88),
                                                        dtype=np.float32)
        )
        with torch.no_grad():
            memory = model.encode(video).repeat(batch, 1, 1)
        tokens = torch.from_numpy(
            np.random.default_rng(seed + 1).integers(1, vocab_size() - 1, (batch, prefix))
        ).to(torch.int64)
        caches = [torch.zeros(batch, 0, DIM) for _ in range(LAYERS)]
        with torch.no_grad():
            # Roll the caches forward to the state *before* the last token: the step under
            # test consumes tokens[:, -1] and must return length-prefix caches.
            for t in range(prefix - 1):
                _, caches = self.module.decoder.forward_one_step(
                    tokens[:, : t + 1], None, memory, None, cache=caches
                )
        return tokens, memory, caches

    def feeds(self, batch, prefix, frames, seed):
        import numpy as np
        import torch

        memory = torch.from_numpy(
            np.random.default_rng(seed).standard_normal((batch, frames, DIM), dtype=np.float32)
        )
        tokens = torch.from_numpy(
            np.random.default_rng(seed + 1).integers(1, vocab_size() - 1, (batch, prefix))
        ).to(torch.int64)
        caches = [
            torch.from_numpy(
                np.random.default_rng(seed + 2 + i)
                .standard_normal((batch, prefix - 1, DIM), dtype=np.float32)
            )
            for i in range(LAYERS)
        ]
        return tokens, memory, caches


def check(path: Path, step: DecoderStep, shapes=SHAPES) -> list[dict]:
    import numpy as np
    import onnxruntime as ort

    model = load_model()
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rows = []
    for batch, prefix, frames in shapes:
        tokens, memory, caches = step.realistic(model, batch, prefix, frames,
                                               seed=prefix * 1000 + frames)
        expected_logp, expected_cache = step.reference(tokens, memory, caches)
        feeds = {
            "tokens": tokens.numpy(),
            "memory": memory.numpy(),
            **{f"cache_{i}": caches[i].numpy() for i in range(LAYERS)},
        }
        start = time.perf_counter()
        outputs = session.run(None, feeds)
        elapsed = time.perf_counter() - start
        logp = outputs[0]
        drift = float(np.abs(logp - expected_logp.numpy()).max())
        agreement = float((logp.argmax(-1) == expected_logp.numpy().argmax(-1)).mean())
        cache_drift = max(
            float(np.abs(outputs[1 + i] - expected_cache[i].numpy()).max())
            for i in range(LAYERS)
        )
        rows.append({
            "batch": batch, "prefix": prefix, "frames": frames,
            "max_drift": drift, "cache_drift": cache_drift,
            "agreement": agreement, "ort_ms": round(elapsed * 1000, 2),
        })
        print(f"B={batch:3d} U={prefix:3d} T={frames:3d}: max|Δlogp|={drift:.2e} "
              f"max|Δcache|={cache_drift:.2e} argmax agreement={agreement:.2%} "
              f"ort={elapsed * 1000:.1f} ms")
        if drift > MAX_DRIFT or cache_drift > CACHE_MAX_DRIFT or agreement < MIN_AGREEMENT:
            raise SystemExit(f"the exported graph does not match PyTorch at B={batch} "
                             f"U={prefix} T={frames}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT / "decoder_step.onnx")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    step = DecoderStep(load_decoder())
    args.out.parent.mkdir(parents=True, exist_ok=True)

    if not args.check_only:
        tokens, memory, caches = step.feeds(2, 3, 5, seed=0)
        start = time.perf_counter()
        step.torch.onnx.export(
            step.module,
            (tokens, memory, *caches),
            str(args.out),
            input_names=["tokens", "memory", *[f"cache_{i}" for i in range(LAYERS)]],
            output_names=["logp", *[f"new_cache_{i}" for i in range(LAYERS)]],
            dynamic_axes={
                "tokens": {0: "B", 1: "U"},
                "memory": {0: "B", 1: "T"},
                **{f"cache_{i}": {0: "B", 1: "U-1"} for i in range(LAYERS)},
                "logp": {0: "B"},
                **{f"new_cache_{i}": {0: "B", 1: "U"} for i in range(LAYERS)},
            },
            opset_version=args.opset,
            dynamo=False,
        )
        print(f"exported {args.out} ({args.out.stat().st_size / 1e6:.0f} MB) "
              f"in {time.perf_counter() - start:.0f} s")

    rows = check(args.out, step)
    report = {
        "file": str(args.out),
        "mb": round(args.out.stat().st_size / 1e6, 1),
        "sha256": sha256(args.out),
        "opset": args.opset,
        "check": rows,
    }
    (OUT / "export_decoder.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
