# QAT-aware design for the first real auto_avsr run (M3.6, 2026-12-23)

Research note, not implementation. Question: should the first scratch training
run (M3.6, Kaggle T4 venue per `ops/kaggle/vsr-train/`) be quantization-aware,
and if so where do fake-quantization (QDQ) wrappers go, how does it interact
with Lightning bf16-mixed autocast, what quality does it buy over
post-training quantization (PTQ), and what does it cost.

Prior art: tiny-tts actionable A1
(`~/Documents/prjcts/_own/tiny-tts/docs/research/2026-12-23-memory-sota-verified-actionables.md`),
"QAT into deployment precision": QDQ wrappers on Linear layers with a
straight-through estimator, a quantizer matching the deployment packing
exactly, brief fp32 warmup then QAT for the final fraction of training. Their
verdict: the payoff is quality (eliminating the PTQ round-trip loss), not
memory.

## Correction to the task premise

The shipping path does **not** quantize the decoder today. Per
`ops/onnx/README.md`, `quantize.py` shrinks `encoder_ctc.onnx` (the video
front-end stored FP16 with FP32 math, the 12-block Conformer encoder and the
CTC head) to dynamic int8: int8 weights per channel, activations quantized
per token at run time, measured 99.73% mean frame agreement vs PyTorch. The
attention decoder ships as `decoder_step.onnx` in **FP32**, and "a decoder
quantization pass" is explicitly listed under "What is not here". The app's
shipping decode is greedy CTC on the int8 encoder graph; the decoder exists
for the beam-search tier (81–139 ms/step at beam=40, FP32).

So the QAT question has two scopes:

1. **Encoder + CTC head**, already PTQ'd int8. This is the real shipping
   exposure today, and the scope where QAT has an immediate payoff.
2. **Decoder**, FP32 today and the obvious next int8 target if a tier needs
   the size or latency. QAT decisions for it can ride the same mechanism but
   should be validated when decoder quantization is actually scheduled.

## Where QDQ wrappers would go

The pinned model (`auto_avsr@182b628`, `espnet/nets/pytorch_backend/`)
exposes these weight-bearing modules. Wrapping is by module type: every
`nn.Linear` (and the 1x1 `Conv1d` pointwise layers that `quantize.py` already
rewrites to MatMul for int8) is a candidate; everything else (LayerNorm,
embeddings, depthwise convs, attention QK/AV products) stays out, matching the
ORT recipe which only quantizes constant-weight matmuls.

Encoder path (`e2e_asr_conformer.py` + `conformer_encoder.py`):

- `proj_encoder`: `Linear(512, 768)`, one layer feeding the whole encoder.
- Per Conformer block ×12 (`EncoderLayer`, macaron_style=True gives two FFNs
  per block):
  - `self_attn` = `RelPositionMultiHeadedAttention`: `linear_q`, `linear_k`,
    `linear_v`, `linear_out` (768→768 each), `linear_pos` (768→768, no bias).
  - `feed_forward` + `feed_forward_macaron`: `w_1` (768→3072), `w_2`
    (3072→768) each, 4 FFN matmuls per block.
  - `conv_module`: `pointwise_cov1`/`pointwise_cov2` are `Conv1d(k=1)`,
    matrix multiplies in disguise; `quantize.py` already rewrites them to
    Transpose→MatMul→bias→Transpose for int8. `depthwise_conv` stays FP32.
  - `concat_after=False`, so no `concat_linear` in this configuration.
- `ctc.ctc_lo`: `Linear(768, odim)`, the CTC head. Its logits feed greedy
  decode directly, so per-channel weight error shows up unfiltered.

Decoder path (`transformer_decoder.py`, 6 blocks, `concat_after=False`,
`input_layer="embed"`):

- `embed` is `Embedding + PositionalEncoding`, no Linear, nothing to wrap.
- Per `DecoderLayer`: `self_attn` and `src_attn` are plain
  `MultiHeadedAttention` → `linear_q/k/v/out` (768→768) each, 8 matmuls per
  block; `feed_forward` `w_1`/`w_2`.
- `output_layer`: `Linear(768, odim)`, the most quantization-sensitive layer
  in the model. Its logits are the beam-search scores, and `odim`≈5049 makes
  it the widest matrix. If the decoder is ever int8'd, this layer deserves
  the most careful treatment; per-channel symmetric is probably still fine,
  but it is where PTQ error would hurt first.

## Quantizer spec: match ORT dynamic int8, not generic int8

ORT's dynamic quantization uses **per-output-channel symmetric int8 weights**
(scale = max|W|/127 per row) and **dynamic per-token activation
quantization** (computed at run time, effectively higher precision than
static INT8). A QAT wrapper should therefore fake-quantize **weights only**,
per output channel, symmetric, with the scale computed from the fp32 master
weight. This is the tiny-tts A1 recipe adapted: quantize-dequantize in the
forward pass, straight-through estimator for gradients, matmul still running
in the training dtype (bf16 under autocast) so no quantized kernels are
needed.

Activation fake-quant is optional stage 2. ORT's dynamic activation quant is
per-row at inference, which training cannot reproduce exactly; a range-tracked
fake quant on activations approximates it but adds calibration state.
Weight-only QAT captures the dominant, static error source. Recommend
weight-only first, measure, extend only if the eval gap justifies it.

Implementation shape (when we get there): a `FakeQuantLinear` module
wrapping each `nn.Linear`, applied by walking `model.modules()` after
construction, an overlay near the training entry point in the same spirit as
the MPS_PATCHES/VENUE_PATCHES contract rather than a fork of upstream files.
Roughly 50–80 lines plus a per-module-type opt-in list. torchao's QAT
(`torchao.quantization.QATLinear`) is the off-the-shelf alternative; it
supports per-channel weight fake-quant with STE, but pinning its quantizer
semantics to ORT's exact scale formula needs a parity check against
`quantize.py` output either way.

## Lightning / autocast interaction

Training runs `precision="bf16-mixed"` on both MPS (proof) and T4 (venue).
Under autocast, `F.linear` casts inputs to bf16; the QDQ wrapper sits inside
the module forward, so the order is: fp32 master weight → fake-quantize →
dequantize → autocast casts activation/weight for the matmul. This composes
cleanly because fake-quantization is just rounding and rescaling in fp32, and
the STE gradient flows to the fp32 master weight unchanged. Two caveats:

- The scale must be recomputed (or EMA-updated) from the **master fp32
  weights**, not from the bf16 autocast copy, or quantization grids will lag
  the weights. Per-step recompute from `param.data` is cheap (one
  `abs().max(-1)` per Linear) and avoids stale-range bugs.
- `torch.compile`/CUDA graphs are not in play here; on MPS everything is
  eager anyway. No interaction with `gradient_clip_val=10.0` beyond the usual.

## Expected quality delta vs PTQ

Honest ranges, all unverified until measured on the eval harness:

- Encoder int8 PTQ already measures 99.73% mean frame agreement and is
  bit-identical to the reference int8 build. Weight-only per-channel int8 is
  a gentle quantizer; the residual PTQ loss is small. QAT should recover most
  of what remains, so expect the WER-level delta to be small but real,
  plausibly in the noise floor of our current eval sets. PTQ is already good;
  QAT's encoder payoff is insurance against the residual, not a repair.
- The decoder, if quantized later, is the bigger risk: `output_layer` feeds
  beam scores directly and attention logit errors compound across steps.
  int8 PTQ on decoder Linears is unmeasured; QAT-from-checkpoint (fine-tune
  with fake-quant) is the standard mitigation and cheap to try when the time
  comes.
- Cost of being wrong is asymmetric: PTQ-only failure shows up as a WER
  regression discovered at export/regression time (`ops/onnx/regress.py`
  gates frame agreement; WER comes from the harness). A QAT schedule that
  underperforms is visible in the same harness before shipping.

## Cost

- Implementation: ~2–4 days including a parity check that fake-quantized
  training forward matches the ORT int8 numerics within tolerance, and an
  eval-harness run of a QAT checkpoint vs a PTQ control. Same estimate class
  as tiny-tts A1.
- Training-time: negligible. QDQ is elementwise rounding on weights once per
  step (or per N steps if scales are cached), well under 1% of step time at
  this model size. No extra memory beyond fp32 master weights, which we
  already keep (bf16-mixed keeps fp32 params).
- Venue: pure PyTorch, runs identically on MPS and T4.

## Recommendation for M3.6

**Fine-tune-then-QAT, not QAT-from-step-0, and not PTQ-only by default.**
Concretely:

1. Train the scratch run normally (bf16-mixed, the proven recipe) through
   warmup and the bulk of the cosine schedule, and keep the final pre-QAT
   checkpoint as the PTQ control.
2. For the last ~20–30% of epochs (or a fixed short QAT fine-tune, e.g. 10–20%
   of total steps at reduced LR), enable weight-only fake-quant on the
   encoder-path Linears + `ctc_lo`, the modules that actually ship int8.
   This matches the A1 recipe (brief warmup, QAT for the final fraction) and
   avoids paying quantization noise while the representation is still
   forming.
3. Export both the control and the QAT checkpoint through the existing
   `ops/onnx` path (encoder int8; decoder FP32) and compare on the eval
   harness. Ship whichever wins; expect the difference to be small.
4. Defer decoder QAT until decoder int8 is actually scheduled. It is FP32 in
   the shipping path today, and `output_layer` deserves its own study when
   that changes.

PTQ-only remains an acceptable fallback: the measured 99.73% encoder frame
agreement says the current shipping graph is already close to the fp32 model,
so QAT is optimizing a small residual. The argument for doing it anyway is
that M3.6 is the one run where the weights are formed under the quantized
forward for free; retrofitting QAT onto a finished checkpoint later costs a
fine-tune cycle we would rather not spend.

## References

- `ops/onnx/README.md`: export/quantize/regress contract, measured int8
  agreement, decoder FP32 status.
- `ops/onnx/quantize.py`: the exact ORT dynamic-int8 recipe QAT must match
  (per-channel symmetric weights, pointwise-conv→MatMul rewrite).
- `docs/research/2026-12-23-mps-training-validation.md`: MPS training proof,
  patch contract, thermal envelope.
- tiny-tts `docs/research/2026-12-23-memory-sota-verified-actionables.md` A1:
  QAT-into-deployment-precision prior art and recipe.
- tiny-tts `docs/research/2026-12-23-mps-training-measurements.md`: ~15%
  step-time degradation over 12 sustained minutes on the fanless M4 Air;
  informs how long a QAT fine-tune can run locally before venue handoff.
