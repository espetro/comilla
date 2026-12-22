# comilla-decode

CTC and hybrid decode for Comilla in Rust, over ONNX Runtime (`ort` crate).
Greedy draft reads, CTC-only beam, hybrid beam (`0.9 · decoder_step + 0.1 ·
CTC prefix`, the `Engine/main.cpp` loop) and phrase-constrained decode.

The scoring code is a line-for-line port of `Engine/Beam.h` — `logAdd`, the
blank/symbol path split, `finish`, `boost` and `match` — and the text rule is
the one in `Engine/main.cpp`. Parity against the C++ is checked by
`tests/parity.rs`, which compiles `tests/cpp/beamref.cpp` (a small CLI around
the real `Beam.h`) and compares greedy, CTC beam and hybrid (stub decoder)
outputs on synthetic CTC matrices.

## What is ported

- `ctc::greedy_ids` — argmax per frame, repeats collapsed, blank and end
  dropped. Same rule as `ops/onnx/regress.py`.
- `ctc::beam_decode` — CTC-only beam, paced by frames. Each frame every live
  hypothesis may emit blank (stay) or one of the frame's top `width + 2`
  candidate tokens; hypotheses are ranked by the CTC forward probability of
  their token sequence over the frames consumed so far
  (`paths[t + 1].total()`). Beam width uses the app's rule: 12 under 100
  tokens, else 6. Kept as `--mode beam`.
- `hybrid::beam_decode` — the `Engine/main.cpp` loop. Each decoder step scores
  the live batch through `decoder_step.onnx` (or a stub in tests), expansions
  use `Search::extend` / `Search::finish`, and the ranking score is
  `0.9 · decoder + 0.1 · CTC prefix`. Width, the `width + 2` candidate
  shortlist (ids 2..size-2), eos via `finish`, and dropping live beams that
  no longer beat the best finished score all match the C++. `--mode hybrid`.
- `Search::r#match` — phrase-constrained scoring, verbatim port including the
  length normalization and the `ln(vocab)`-scaled thresholds.

The encoder graph from `ops/onnx/export.py` emits CTC `log_probs` only.
Hybrid needs encoder memory `[1, T, 768]`; `ops/onnx/expose_memory.py` adds
that as a second output (`after_norm`) without changing the CTC numbers.
There is no RNN-LM (M1.1); Spanish-style LM fusion is not in this crate.

The personalization bonus (`Search::bonus`, permille per token) is supported
with `Beam.h` semantics. In CTC-only ranking it enters at a fixed 0.1 weight.
In hybrid mode it uses `extendPersonalized` / `boost` exactly as the C++ does.

## I/O contract

```
video   float32/uint8  [1, 1, T, 88, 88]  normalised mouth crops, T <= 500
tokens  JSON array     ["<blank>", ..., "<eos>"]   (ops/onnx tokens.json)
```

`Decoder::log_probs` returns the `[T, vocab]` log-probability matrix
row-major. Decode entry points:

- `greedy` / `greedy_text` — draft reads.
- `beam` / `beam_text(log_probs, frames, width)` — CTC-only; `width == 0`
  picks the app default.
- `hybrid` / `hybrid_text` — attention + CTC; needs `decoder_step.onnx` and
  encoder `memory`.
- `match_phrase(log_probs, frames, phrases)` — returns the winning phrase
  index or -1.

Text rendering follows `Engine/main.cpp`: `<space>` becomes a space, a
leading `▁` becomes a space plus the rest, the end token is skipped. Beam
output keeps token ids verbatim (no repeat collapsing — the C++ does not
collapse either; the beam's scoring already accounts for CTC collapse).

## CLI

`decode` is the subprocess shape the eval harness expects
(`docs/eval-plan.md`: the model runs as a backend):

```bash
cargo run --release --bin decode -- \
    --model encoder_ctc.int8.with_memory.onnx --tokens tokens.json \
    --decoder decoder_step.onnx --input crops.u8 --mode hybrid
```

`crops.u8` is the `MouthFrame.gray` stream written back to back (7744 bytes
per frame); the binary applies the `(x / 255 - 0.421) / 0.165` normalisation.
Modes: `greedy`, `beam` (CTC-only), `hybrid` (needs `--decoder` and a graph
that exposes `memory`), `phrase` (needs `--phrases file` with one token-id
sequence per line, prints the match index). `--ids` prints token ids instead
of text; `--width N` overrides the beam width. `--eval` keeps the transcript
on stdout and writes one `COMILLA_EVAL {…}` JSON line on stderr (per-frame
CTC argmax, greedy text, encode ms, T=37/73/151 window times, and
`decode_ms` in hybrid mode) for `eval/run.py`.

The session pins `AutoDevicePolicy::PreferCPU` plus the CPU execution
provider. ort 2.0's macOS default registers CoreML on Neural-Engine compute
units, which runs this graph as all-blank CTC (the M1.4 spike in
`docs/decisions.md` traced it to `MLComputeUnits=CPUOnly`/`CPUAndNeuralEngine`;
`CPUAndGPU` is correct but not faster). Intra-op threads stay at the ORT
default — pinning them to 1 cost ~2x encode latency for identical output.

## Latency notes

The encoder dominates greedy and CTC-only beam: ~115–430 ms per window on
CPU for the int8 graph (measured in `ops/onnx/README.md`). CTC-only beam is
O(T·width·(width+2)·T) because each `extend` rebuilds the child's forward
table; at T=400, width=6 that is roughly 10–50 ms in release.

Hybrid decode adds one `decoder_step` call per beam step (up to T+1 steps,
batch = live beam width). M1.1 measured ~21 ms/step at B=8 fp32; a 30-token
utterance at width 6 is a substantial decode-side cost on top of the encoder.
Encoder EP selection (CPU vs CoreML vs GPU) is a separate follow-up.

## Plugging into the app

`comilla-capture` produces `MouthFrame.gray` crops at 25 fps; normalize and
concatenate them into the `video` buffer, call `log_probs`, then decode with
`greedy` for draft reads and `beam`/`match_phrase` for finals and phrase
mode. The crate is standalone (`[workspace]` in its own Cargo.toml) until the
GPUI app crate exists; `app-rs` or the GPUI shell will depend on it by path.

The Mac app still talks to the MLX `lipread` binary over the v2 pipe
(`docs/protocol.md`). This crate is a file-in CLI for the eval harness today.
When it becomes a pipe helper it must speak that framing. Bundling the ORT
dylib into `Contents/Frameworks` is documented in `docs/ort-packaging.md`.

## Tests

```bash
forge test          # unit ports of BeamTests.cpp + C++ parity on synthetic matrices
forge test -- --ignored real_model   # needs COMILLA_DECODE_* env vars, see tests/parity.rs
```

`tests/parity.rs` compiles `tests/cpp/beamref.cpp` against `Engine/Beam.h`
with clang++ and asserts identical token ids for greedy, beam (several
widths) and phrase match on synthetic CTC matrices. The ignored
`real_model_smoke` test runs the real int8 artifact when
`COMILLA_DECODE_MODEL`, `COMILLA_DECODE_TOKENS` and `COMILLA_DECODE_INPUT`
point at it.
