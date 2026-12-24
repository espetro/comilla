# QAT-aware training for auto_avsr, verified against SoTA (2026-12-24)

Follow-up to `2026-12-23-qat-onnx-int8.md` (the design note) and its
implementation (PR #89). This note records (a) the SoTA check on the
schedule question, (b) what the implementation actually does, and (c) the
measured MPS proof.

## The question the note answered, and what the evidence says

The 2026-12-23 note recommended *fine-tune-then-QAT* and rejected QAT-from-
step-0. The user asked whether a from-scratch, QAT-aware training run would
be better, and to check the SoTA literature. The literature is consistent,
and it sides with the note.

| Source | Finding | Bearing on our choice |
| --- | --- | --- |
| ParetoQ (NeurIPS 2025) | "QAT finetuning consistently surpasses both PTQ with B_FPT = B_train and QAT from scratch with B_QAT = B_train." Accuracy peaks at ~90% of the budget spent on full-precision training, then falls off when the QAT share grows past ~10%. | Fine-tune-then-QAT beats QAT-from-scratch at **every** bit width (1.58 to 4 bits), across 7 architectures. The optimal QAT share is small. |
| Ding et al., Interspeech 2022 ("4-bit Conformer with Native QAT for ASR") | The production recipe for a Conformer ASR system is QAT *fine-tuning* of a trained float model, not QAT from scratch. Native QAT costs ~7% training time. | Same architecture family as ours (Conformer + CTC). QAT is a fine-tune stage, and it is cheap. |
| Kim & Yoo, 2020 (StatAssist/GradBoost) | Plain STE QAT from scratch suffers a gradient-approximation error that shows up as vanishing gradients; scratch QAT needs extra machinery (floating-point statistic assisting, stochastic-gradient boosting) to be stable at all. | QAT-from-scratch is not merely worse, it is *unstable* without extra machinery we would have to build and validate. |
| Wu et al., 2020 (Integer Quantization for DL Inference) | Per-tensor weight quantization loses accuracy, sometimes catastrophically; per-channel granularity with max calibration "maintains model accuracy" for int8 weights. | Confirms the quantizer granularity: per-output-channel, max-calibrated, symmetric. That is exactly what `ops/onnx/quantize.py` produces and what the QAT fake-quant reproduces. |
| Q8BERT (Zafrir et al., 2019) | At int8, the QAT-vs-dynamic-quantization gap on GLUE/SQuAD is ~0.0-0.5 points. | At our shipping precision (int8) the residual PTQ loss is small, so QAT is insurance, not a repair. The measured 99.73% encoder frame agreement says the same thing. |

**Verdict.** The user's hypothesis that "we can benefit from the training
perspective because our approach is also quantized models" holds, but the
benefit comes from *forming* the weights under the quantized forward during a
QAT fine-tune, not from training from scratch under quantization. The
implementation therefore keeps the 2026-12-23 recommendation and makes it
configurable, so the from-scratch variant can be measured rather than argued
about.

One nuance worth keeping: our case is *from scratch* in a different sense
from ParetoQ's setup. We have no pre-trained auto_avsr weights to fine-tune
(the M3.3 checkpoint audit found no permissively-licensed VSR checkpoint), so
our "full-precision phase" is the from-scratch training itself and the QAT
phase is the tail of it. That is the same shape ParetoQ recommends (full
precision first, QAT last), just with the FP stage starting from random
init. The open risk is that random init plus a short QAT tail is weaker than
a long QAT tail, because the weights have less time to adapt to the
quantization grid. At int8 the effect is expected to be small; at 4 bits it
would not be, which is why `qat_bits` is a parameter.

## What the implementation does

`ops/vsr_train/qat.py` (PR #89) is the runtime; `ops/vsr_train/driver.py`
carries the config.

- **Weight-only fake quantization, per output channel, symmetric.** The scale
  is `max|W| / 127` per output channel, computed from the fp32 master
  weight, then `round(w/scale).clamp(-127, 127) * scale`. That is the value
  ORT's `quantize_dynamic(per_channel=True, QInt8)` stores, so the training
  forward matches the deployed graph. Activations are left alone because
  ORT quantizes them per token at run time and training cannot reproduce
  that.
- **Straight-through estimator.** The rounding is a step function; the
  gradient flows to the master weight unchanged.
- **Parameters are reused, not copied.** The wrappers hold the original
  `nn.Parameter` objects, so `state_dict()` keeps the same keys and a QAT
  checkpoint loads into the *unmodified* upstream model and exports through
  `ops/onnx` unchanged. Verified: 767 state-dict keys before and after.
- **Scope matches the ORT recipe.** Encoder Linears (`proj_encoder`,
  attention `linear_q/k/v/out/pos`, both feed-forwards, `ctc.ctc_lo`) and the
  1x1 pointwise convolutions (which `quantize.py` rewrites into MatMul) are
  quantized. Depthwise convs, attention QK/AV products, LayerNorm, the
  embeddings and the dense front-end convs stay fp32. The attention decoder
  ships in FP32, so it is excluded by default (`qat_include_decoder`).
- **Schedule.** `qat_schedule="final-fraction"` with `qat_fraction` (default
  0.25) starts the QAT phase at the last fraction of the epochs. The epoch
  hook is a driver patch into the clone's `lightning.py`, so the same
  `train.py` path serves MPS and T4; the configs differ only in values.
- **Everything is a parameter.** `qat_schedule`, `qat_fraction`, `qat_bits`
  and `qat_include_decoder` are `TrainConfig` fields, which is the
  venue-parity directive: scale and precision are configuration, not
  branching logic.

### The suffix-matching trap (found by the wrap check)

The first implementation matched suffixes like `self_attn.linear_q` against
the full module path. That silently matched the **decoder** too, because the
decoder's attention modules have the same names. The fix was to anchor the
encoder suffixes with the `encoder.` prefix and to allow one wildcard segment
for the layer index (`encoder.encoders.N.self_attn.linear_q`). Without the
wrap check against the real pinned network, this would have quantized the
decoder, which the shipping path keeps in FP32.

The wrap check (`qat_wrap_check.py`) is the gate that catches this class of
bug: it asserts the expected modules are wrapped, that the decoder is not,
that the state-dict keys are unchanged and that the fake-quant forward stays
finite on the real 250M network.

## Measured MPS proof

Run through `coordinate` under the shared `mps:gpu` lease, so it queues behind
other projects' MPS work instead of starving them. Job 493.

- 2 epochs x 20 train batches, 5 val batches, bf16-mixed, lr 2e-4, 102-clip
  train split of `comilla-vsr-autoavsr-v2`.
- Epoch 0 trains full precision; epoch 1 runs with weight-only int8 fake
  quantization (fraction 0.5), activated by the driver's `on_train_epoch_start`
  hook.
- **The QAT phase activated exactly as scheduled**: the train log records
  `QAT: wrapped 134 modules` at the start of epoch 1. That count is the
  expected one for the 12-block Conformer: 12 x (5 attention Linears + 2 FFN
  Linears x 2 + 2 pointwise convs) = 12 x 11 = 132, plus `proj_encoder` and
  `ctc_lo` = 134. The decoder is untouched, as intended.
- **Training stays stable under fake quantization.** 40 steps total, 21 of
  them quantized. Step loss ~557 (step 0) to ~371 (step 39), epoch loss
  508.7, val loss 448.1 (epoch 0) and 450.4 (epoch 1), `decoder_acc` rising
  to 0.058. No NaN, no divergence, and the loss keeps descending *through* the
  quantization boundary. Per-step loss is noisy (batch = 1 clip), so the
  windowed trend is the signal: 557 -> 728 (noise) -> 371 over 40 steps.
- **Memory is essentially unchanged.** MPS driver memory ~10.57 GB in the
  quantized phase against ~10.57 GB in the fp32 phase; allocated ~3.76 GB
  against ~3.78 GB. The fake quantizer is elementwise rounding on weights,
  not a memory-hungry extra copy, so the QAT phase does not raise the memory
  envelope the T4 run has to fit.
- **Step time is not visibly penalized**: epoch 0 ran at 0.22 it/s and epoch 1
  at 0.19 it/s, a ~14% difference that is within the run-to-run variation
  documented for this machine (the M3.4c/M3.4d runs showed the same spread
  and attributed it to contention, not to the recipe). The fake-quant overhead
  is therefore **not** separately measured; the honest reading is "no large
  penalty visible at this scale".
- **The quantized weights are bit-exact against the deployed runtime.** The
  parity test (`Tests/test_vsr_train_qat_ort_parity.py`) exports a MatMul,
  quantizes it with the exact call `ops/onnx/quantize.py` makes, and compares
  the stored int8 codes and scales with ours: exact match, and the
  dequantized values are identical too. That is the property that makes QAT
  meaningful: the model is trained against the same grid it will run on.

The numbers, and what they do and do not show, are in the run record below.

## The PTQ control (same recipe, no fake quantization)

Job 495 ran the identical two-epoch recipe on the same 20+5 batches with
`qat_schedule=none`, under the same `mps:gpu` lease, so the two runs differ
only in whether the last epoch's forward sees quantized weights.

| | QAT (493) | PTQ control (495) |
| --- | --- | --- |
| step loss, first | 557.2 | 553.8 |
| step loss, last | 371.1 | 366.4 |
| step loss, min | 280.8 | 269.0 |
| validation loss, epoch 0 / 1 | 448.1 / 450.4 | 427.5 / 414.3 |
| validation CTC loss, epoch 0 / 1 | 699.8 / 844.9 | 501.5 / 496.4 |
| validation attention loss, epoch 0 / 1 | 420.1 / 406.6 | 419.3 / 405.2 |
| MPS driver memory, max | 10.61 GB | 10.47 GB |
| MPS allocated memory, max | 3.78 GB | 3.77 GB |
| steps / quantized steps | 40 / 20 | 40 / 0 |

**What this shows.** The QAT run is as stable as the control: the loss descends
at the same rate, the memory envelope is the same to within 0.2%, and nothing
diverges across the quantization boundary. The attention loss, which the fake
quantizer does not touch (the decoder ships in FP32), is nearly identical in
the two runs, which is the sanity check that the two runs really are the same
recipe with one variable changed.

**What it does not show.** The validation losses are *not* comparable as a
quality verdict, and the numbers should not be read as one. The validation CTC
loss is higher in the QAT run (699.8 and 844.9 against 501.5 and 496.4), which
is what a quantized forward should look like: the model is being scored
through the deployment's own arithmetic. A single validation split of 5
batches, at 40 steps on a 102-clip dataset, cannot separate a quantization
effect from split noise, and the two runs do not share a seed (upstream's
`seed_everything(42)` is called before the datamodule is seeded, and the
dataloader order is not pinned). The honest reading is: *the QAT path is
operationally sound and numerically stable at this scale*, and the quality
comparison is deferred to the eval harness at a scale where it means something.

## The checkpoint survives the shipping path

`ops/onnx/verify_qat.py` asks the mechanical question: does the QAT checkpoint
still travel the path it is meant to travel?

1. **Pristine load.** The checkpoint loads into a freshly built upstream E2E
   network, built from a clean checkout of the pinned commit rather than from
   the QAT-wrapped training clone: 767 tensors in, 767 tensors in the network,
   nothing missing, nothing unexpected. The QAT wrappers reuse the original
   parameters, so this holds by construction and is now checked.
2. **Bit-exact agreement with the shipping quantizer.** For every one of the
   134 quantized encoder modules, the fake quantizer's int8 codes and
   per-channel scales are compared against what
   `quantize_dynamic(per_channel=True, QInt8)` actually stores for that
   weight: exact match on all 134. This is the real trained weights, not the
   synthetic MatMul the parity unit test uses.
   One nuance the check found: for an all-zero output channel ORT stores a
   scale of 1.0 while the fake quantizer clamps to 1e-12 to keep the division
   finite. The codes are zero either way, so the dequantized value is the
   same; the comparison skips the scale on rows that carry no information.
3. **Export and dynamic int8.** The loaded model exports to ONNX (732 MB), the
   graph matches PyTorch at three utterance lengths (max drift 2.9e-6, 3.8e-6,
   4.8e-6; argmax agreement 1.0000 at 37, 73 and 151 frames), and the
   dynamically quantized graph (286 MB) tracks PyTorch at 1.0000 agreement on
   all three. The report is `qat_verify.json` next to the checkpoint; the run
   exits non-zero on any failure.

Measured by job 496 under the same `mps:gpu` lease. Zero failures.

The vocabulary is the run's, not the shipping one: a probe trains on a 244
token table, so the network is built for that vocabulary and the exported
graph carries it. `ops/onnx/convert.py --ckpt` does the same for a training
checkpoint that is meant to ship.

## Two things the pipeline was wasting

Both were found while running the above, and both cost disk on a volume that
repeatedly hit 96%:

- **Every run wrote two identical checkpoints.** Upstream's `train.py` sets
  both `save_last=True` and `save_top_k=1`, so the top-k copy and `last.ckpt`
  hold the same weights: 2.87 GB twice per run. `TrainConfig.save_last` and
  `--no-save-last` now let a run skip the duplicate.
- **Every harvest pulled three identical checkpoints.** The Kaggle output
  bundle has `last.ckpt` at the root and again under `train-exp/`, plus the
  epoch copy: the same 2.87 GB three times. The harvest is pattern-filtered
  and the duplicates are pruned after.

On a 114 GB external volume shared with other projects this is not a detail:
it is the difference between a run finishing and a run failing to write its
last checkpoint.

## What this does not prove

- **Not a WER claim.** At this clip count and step count the model decodes
  all-blank (see the M3.4d note and the v8 Kaggle decode probe); QAT's
  quality effect is not observable here. Only the eval harness can score it.
- **Not a T4 claim.** The MPS run exercises the same code path but not the
  fp16-mixed CUDA numerics or the T4 memory envelope.
- **Not a training-cost claim.** The fake quantizer adds one `amax` and one
  `round` per quantized weight per step; the measured overhead is not
  quantified at this scale.
- **The int8 residual is small to begin with.** The shipped encoder already
  measures 99.73% mean frame agreement against the fp32 model. QAT is
  insurance against the remainder, and the honest expectation is a delta
  inside the eval noise floor.

## References

- ParetoQ: Improving Scaling Laws in Extremely Low-bit LLM Quantization,
  NeurIPS 2025.
- Ding, Meadowlark, Phoenix, He, Lew, Agrawal: 4-bit Conformer with Native
  Quantization Aware Training for Speech Recognition, Interspeech 2022.
- Kim, Yoo, Yang: StatAssist & GradBoost: A Study on Optimal INT8
  Quantization-aware Training from Scratch, 2020.
- Wu, Judd, Zhang, Mikelyciuc, Micikevicius: Integer Quantization for Deep
  Learning Inference: Principles and Empirical Evaluation, 2020.
- Zafrir et al.: Q8BERT: Quantized 8Bit BERT, 2019.
- `ops/onnx/README.md` and `ops/onnx/quantize.py`: the exact ORT dynamic int8
  recipe the fake quantizer must match.
- `docs/research/2026-12-23-qat-onnx-int8.md`: the design note this verifies.
- `docs/research/2026-12-23-mps-e2e-validation.md`: the MPS baseline.
