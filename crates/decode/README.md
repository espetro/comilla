# comilla-decode

CTC decode for Comilla in Rust, over ONNX Runtime (`ort` crate). This is the
M1.2 decoder: greedy draft reads, beam final reads and phrase-constrained
decode, all as pure functions of the encoder's CTC log-probabilities.

The scoring code is a line-for-line port of `Engine/Beam.h` — `logAdd`, the
blank/symbol path split, `finish`, `boost` and `match` — and the text rule is
the one in `Engine/main.cpp`. Parity against the C++ is checked by
`tests/parity.rs`, which compiles `tests/cpp/beamref.cpp` (a small CLI around
the real `Beam.h`) and compares outputs on synthetic CTC matrices.

## What is and is not ported

The app's `Engine/main.cpp` decode is a hybrid: an autoregressive attention
decoder scores every beam expansion and the CTC matrix contributes a 0.1-weight
alignment term. The ONNX export from `ops/onnx/` carries the encoder and the
CTC head only — the attention decoder and the RNN-LM are not in the graph
(roadmap M1.1 keeps them server-side). So this crate decodes from CTC
log-probs alone:

- `ctc::greedy_ids` — argmax per frame, repeats collapsed, blank and end
  dropped. Same rule as `ops/onnx/regress.py`.
- `ctc::beam_decode` — beam search paced by frames instead of decoder steps.
  Each frame every live hypothesis may emit blank (stay) or one of the frame's
  top `width + 2` candidate tokens; hypotheses are ranked by the CTC forward
  probability of their token sequence over the frames consumed so far
  (`paths[t + 1].total()`), the same quantity `Beam.h` tracks. Beam width uses
  the app's rule: 12 under 100 tokens, else 6.
- `Search::r#match` — phrase-constrained scoring, verbatim port including the
  length normalization and the `ln(vocab)`-scaled thresholds.

The personalization bonus (`Search::bonus`, permille per token) is supported
with `Beam.h` semantics; in the beam ranking it enters at a fixed 0.1 weight
so a preference nudges but cannot outvote the acoustic evidence. The exact
fusion weight is a tuning decision deferred to the M4.3 integration.

## I/O contract

```
video   float32/uint8  [1, 1, T, 88, 88]  normalised mouth crops, T <= 500
tokens  JSON array     ["<blank>", ..., "<eos>"]   (ops/onnx tokens.json)
```

`Decoder::log_probs` returns the `[T, vocab]` log-probability matrix
row-major. Decode entry points:

- `greedy` / `greedy_text` — draft reads.
- `beam` / `beam_text(log_probs, frames, width)` — `width == 0` picks the
  app default.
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
    --model encoder_ctc.int8.onnx --tokens tokens.json \
    --input crops.u8 --mode beam
```

`crops.u8` is the `MouthFrame.gray` stream written back to back (7744 bytes
per frame); the binary applies the `(x / 255 - 0.421) / 0.165` normalisation.
Modes: `greedy` (default draft), `beam`, `phrase` (needs `--phrases file`
with one token-id sequence per line, prints the match index). `--ids` prints
token ids instead of text; `--width N` overrides the beam width. `--eval`
keeps the transcript on stdout and writes one `COMILLA_EVAL {…}` JSON line
on stderr (per-frame CTC argmax, greedy text, encode ms, T=37/73/151
window times) for `eval/run.py`.

The session pins `AutoDevicePolicy::PreferCPU`. ort 2.0's macOS default
registers CoreML, which runs this int8 graph as all-blank CTC.

## Latency notes

The encoder dominates: ~115–430 ms per window on CPU for the int8 graph
(measured in `ops/onnx/README.md`). Decode cost is small by comparison —
greedy is O(T·V), beam is O(T·width·(width+2)·T) path steps because each
`extend` rebuilds the child's forward table over all frames. At T=400,
width=6 that is roughly 10–50 ms in release; it grows quadratically in T, so
very long utterances may want the greedy draft first and beam only on the
final read, exactly the app's draft/final split.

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
