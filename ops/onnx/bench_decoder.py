"""Benchmark decoder_step.onnx in onnxruntime and verify it composes with CTC beam scores.

    uv run python ops/onnx/bench_decoder.py

Part 1, latency: per-step latency of the exported decoder step on CPU across batch sizes
(1 = draft greedy, 40 = the upstream final-tier beam) and prefix lengths, one ORT session.

Part 2, memory: the graph's file size and the process RSS around holding the session.

Part 3, composition: runs the upstream espnet BeamSearch with the attention decoder backed by
the ONNX graph instead of PyTorch. The combined score is the upstream default,
score = 0.9 * decoder + 0.1 * ctc; the winner from the ONNX-backed search must be the same
hypothesis the all-PyTorch search picks, and its total score must equal the weighted sum of
its per-scorer scores. Inputs are noise: this verifies mechanics and measures latency, it
makes no recognition-quality claim (docs/eval-plan.md owns quality).
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from common import OUT, load_decoder, load_model, load_network
from export_decoder import DIM, LAYERS

# The converted model's token count; set from tokens.json in main (a trained
# checkpoint is not the published 5049).
VOCAB = 5049
# Latency grid: batch x prefix length, memory at the longest utterance the app accepts.
BATCHES = (1, 8, 40)
PREFIXES = (1, 10, 30, 60)
FRAMES = 151
REPEAT = 20
WARMUP = 3
# The upstream default recipe (lightning.py get_beam_search_decoder).
CTC_WEIGHT = 0.1
BEAM = 8


def onnx_scorer(session):
    """The upstream TransformerDecoder's ScorerInterface, backed by decoder_step.onnx.

    This is the shape a client-side beam loop would take: per-hypothesis caches in, one
    log-probability row out.
    """
    from espnet.nets.scorer_interface import ScorerInterface

    class OnnxDecoderScorer(ScorerInterface):
        def __init__(self, session):
            self.session = session
            self.calls = 0

        def init_state(self, x):
            return None

        def final_score(self, state):
            return 0.0

        def score(self, ys, state, x):
            import numpy as np
            import torch

            self.calls += 1
            tokens = ys.unsqueeze(0).numpy().astype(np.int64)
            memory = x.unsqueeze(0).numpy().astype(np.float32)
            if state is None:
                caches = [np.zeros((1, 0, DIM), np.float32)] * LAYERS
            else:
                caches = [c.numpy().astype(np.float32) for c in state]
            outputs = self.session.run(
                None,
                {"tokens": tokens, "memory": memory,
                 **{f"cache_{i}": caches[i] for i in range(LAYERS)}},
            )
            logp = torch.from_numpy(outputs[0][0])
            new_state = [torch.from_numpy(outputs[1 + i]) for i in range(LAYERS)]
            return logp, new_state

    return OnnxDecoderScorer(session)


def feeds(batch, prefix, frames):
    import numpy as np

    rng = np.random.default_rng(prefix * 1000 + batch)
    return {
        "tokens": rng.integers(1, VOCAB, (batch, prefix)).astype(np.int64),
        "memory": rng.standard_normal((batch, frames, DIM)).astype(np.float32),
        **{f"cache_{i}": np.zeros((batch, prefix - 1, DIM), np.float32)
           for i in range(LAYERS)},
    }


def bench_latency(session) -> list[dict]:
    rows = []
    for batch in BATCHES:
        for prefix in PREFIXES:
            args = feeds(batch, prefix, FRAMES)
            for _ in range(WARMUP):
                session.run(None, args)
            samples = []
            for _ in range(REPEAT):
                start = time.perf_counter()
                session.run(None, args)
                samples.append(time.perf_counter() - start)
            ms = statistics.median(samples) * 1000
            rows.append({"batch": batch, "prefix": prefix, "median_ms": round(ms, 2)})
            print(f"B={batch:3d} U={prefix:3d}: {ms:6.1f} ms/step (p90 "
                  f"{sorted(samples)[int(REPEAT * 0.9)] * 1000:6.1f})")
    return rows


def bench_memory(path: Path, session) -> dict:
    import resource

    # macOS reports ru_maxrss in bytes; Linux reports it in KiB.
    units = 1e6 if __import__("sys").platform == "darwin" else 1024 * 1024
    peak_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    args = feeds(40, 60, FRAMES)
    session.run(None, args)
    session.run(None, args)
    peak_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = {
        "file_mb": round(path.stat().st_size / 1e6, 1),
        "rss_delta_mb": round((peak_after - peak_before) / units, 1),
    }
    print(f"graph {report['file_mb']:.0f} MB on disk, session RSS delta "
          f"{report['rss_delta_mb']:.0f} MB")
    return report


def beam_search(decoder_scorer, ctc_scorer, memory, tokens, beam=BEAM):
    from espnet.nets.beam_search import BeamSearch

    sos = len(tokens) - 1
    search = BeamSearch(
        scorers={"decoder": decoder_scorer, "ctc": ctc_scorer},
        weights={"decoder": 1.0 - CTC_WEIGHT, "ctc": CTC_WEIGHT},
        beam_size=beam,
        vocab_size=len(tokens),
        sos=sos,
        eos=sos,
        token_list=tokens,
        pre_beam_score_key="decoder",
    )
    return search(memory)


def check_composition(session, tokens) -> dict:
    import numpy as np
    import torch

    # Importing espnet needs the upstream checkout on sys.path, which load_network sets up.
    network = load_network()
    from espnet.nets.scorers.ctc import CTCPrefixScorer

    model = load_model()
    video = torch.from_numpy(
        np.random.default_rng(7).standard_normal((1, 1, 73, 88, 88), dtype=np.float32)
    )
    with torch.no_grad():
        memory = model.encode(video)[0]  # (T, 768), what the app would pass from the encoder
    ctc = CTCPrefixScorer(network.ctc, eos=len(tokens) - 1)

    ort_scorer = onnx_scorer(session)
    start = time.perf_counter()
    nbest_ort = beam_search(ort_scorer, ctc, memory, tokens)
    ort_s = time.perf_counter() - start

    start = time.perf_counter()
    nbest_pt = beam_search(load_decoder(), ctc, memory, tokens)
    pt_s = time.perf_counter() - start

    best_ort, best_pt = nbest_ort[0], nbest_pt[0]
    same = best_ort.yseq.tolist() == best_pt.yseq.tolist()
    text = "".join(tokens[t] for t in best_ort.yseq[1:-1])
    combined = ((1.0 - CTC_WEIGHT) * float(best_ort.scores["decoder"])
                + CTC_WEIGHT * float(best_ort.scores["ctc"]))
    score_gap = abs(float(best_ort.score) - combined)
    print(f"beam={BEAM}: winner {'matches' if same else 'MISMATCHES'} PyTorch, "
          f"{len(best_ort.yseq)} tokens, score {float(best_ort.score):.2f} = "
          f"0.9*{float(best_ort.scores['decoder']):.2f} + 0.1*{float(best_ort.scores['ctc']):.2f} "
          f"(gap {score_gap:.2e})")
    print(f"search wall time: onnx {ort_s:.1f} s ({ort_scorer.calls} single-hyp steps, "
          f"{ort_s / max(ort_scorer.calls, 1) * 1000:.1f} ms/step) vs pytorch {pt_s:.1f} s")
    if not same:
        raise SystemExit("the ONNX-backed beam search diverges from PyTorch")
    if score_gap > 1e-2:
        raise SystemExit("the combined score is not the weighted sum of the scorer scores")
    return {
        "beam": BEAM,
        "tokens": len(best_ort.yseq),
        "hypothesis_matches_pytorch": same,
        "combined_score_gap": score_gap,
        "search_s": round(ort_s, 1),
        "onnx_steps": ort_scorer.calls,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=OUT / "decoder_step.onnx")
    parser.add_argument("--skip-latency", action="store_true")
    args = parser.parse_args()

    import onnxruntime as ort

    tokens = json.loads((OUT / "tokens.json").read_text(encoding="utf-8"))
    global VOCAB
    VOCAB = len(tokens)
    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])

    report = {"file": str(args.model), "memory": bench_memory(args.model, session)}
    if not args.skip_latency:
        report["latency"] = bench_latency(session)
    report["composition"] = check_composition(session, tokens)

    out = OUT / "bench_decoder.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
