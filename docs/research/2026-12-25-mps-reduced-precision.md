# MPS reduced-precision training spike (comilla VSR)

Date: 2026-12-25. Branch `espetro/vsr-mpsprec`. Time box: 3 h. This is a measurement spike, not a rewrite. Worker report copy: `/tmp/vsr-mpsprecision-report.md`.

## Question

Can bf16, mixed precision (fp8 e4m3/e5m2, int8) or integer precision make local Apple MPS training cheaper or lower-memory than the current `bf16-mixed` autocast path, with comparable quality?

## Environment

- MacBook Air M4, 24 GB unified memory; torch reports `mps_mpp_available=true`.
- Torch 2.16.0, PyTorch Lightning 2.6.6, Python 3.13 venv at `/Volumes/Sandisk/agents/tmp/comilla-mps/.venv`.
- Model: pinned `mpc001/auto_avsr` Conformer, 736 M params total (379 M trainable), 12-block encoder/6-block decoder, d_model 768, 12 heads, ff 3072, plus SSL audio encoder + EMA teachers + predictors for the ssl-raven probes.
- All GPU work ran under `coordinate run --key mps:gpu`.

## What PyTorch-on-MPS actually supports (torch 2.16.0, verified on this machine)

Real today:

- bf16 and fp16 autocast both work for `F.linear`, `F.scaled_dot_product_attention`, `F.conv1d` on MPS. `torch.get_autocast_dtype("mps")` defaults to `float16`; `torch.set_autocast_dtype("mps", torch.bfloat16)` works, and Lightning `bf16-mixed` / `16-mixed` both run (logs confirm "Using bfloat16/fp16 Automatic Mixed Precision").
- fp8_e4m3fn tensors allocate and cast, but only through `F.scaled_mm` with `ScalingType.TensorWise`. Plain `mm`, `linear`, `sdpa` and `conv1d` all reject fp8 (`NotImplementedError`/`RuntimeError`). `float8_e5m2` fails even at allocation ("Undefined type Float8_e5m2").
- int8/uint8 allocate, cast and `matmul` works, but `linear` and `conv1d` reject non-float inputs ("MPS device does not support linear for non-float inputs", "Convolution is supported only for Floating types"). There is no native int8 GEMM-conv training path.
- Lightning `MixedPrecision` only accepts `"16-mixed"`/`"bf16-mixed"`; there is no fp8 or int8 mixed-precision plugin for MPS.

Wishful / not present: fp8 e4m3/e5m2 as a general training dtype, int8 QAT kernels on MPS, any sub-byte path. Helion fp8 support upstream is still todo. fp8 on MPS is a tensor-storage + `scaled_mm` feature, not an autocast dtype.

## Microbenchmarks (`ops/mps/dtype_bench.py`, JSON at `/tmp/vsr-mps-dtype-bench.json`)

Conformer-shaped ops, median of 10 timed iterations after warmup. TFLOPS = dense flops / median ms.

| Op shape | fp32 | bf16 | fp16 | fp8 scaled_mm | int8 fake-quant (bf16 autocast) |
|---|---:|---:|---:|---:|---:|
| linear 512 to 768 (proj) | 1.082 ms / 1.49 T | 1.142 ms / 1.41 T | 1.167 ms / 1.38 T | 1.322 ms / 1.22 T | 1.173 ms / 1.37 T |
| linear 768 to 768 (attn qkv/out) | 1.350 ms / 1.79 T | 1.090 ms / 2.22 T | 1.143 ms / 2.11 T | 1.114 ms / 2.17 T | 1.504 ms / 1.61 T |
| linear 768 to 3072 (ffn up) | 4.00 ms / 2.42 T | 3.58 ms / 2.70 T | 3.61 ms / 2.68 T | 3.70 ms / 2.61 T | 5.54 ms / 1.75 T |
| linear 3072 to 768 (ffn down) | 4.18 ms / 2.31 T | 4.45 ms / 2.17 T | 4.23 ms / 2.28 T | 4.24 ms / 2.28 T | 6.12 ms / 1.58 T |
| SDPA encoder b4 h12 s400 d64 | 1.63 ms / 1.21 T | 1.49 ms / 1.32 T | 1.15 ms / 1.70 T | n/a | n/a |
| SDPA cross b4 h12 q80 kv400 | 0.87 ms / 0.45 T | 0.78 ms / 0.50 T | 0.85 ms / 0.46 T | n/a | n/a |
| conv1d pointwise 768 b4 t400 | 1.28 ms / 1.47 T | 1.23 ms / 1.53 T | 1.04 ms / 1.82 T | n/a | n/a |

Reading:

- bf16/fp16 are modestly faster than fp32 on linears (~10-25%) and attention (~30-40% for encoder SDPA in fp16).
- fp8 `scaled_mm` is not faster than bf16 in any tested shape (within noise of fp16/bf16, sometimes slower, and it only covers a plain GEMM: no conv, no attention, no backward-path integration).
- int8 fake-quant (the `ops/vsr_train/qat.py` STE path) is 1.4-1.8x slower than bf16 because it adds per-channel amax/round/scale work per linear on top of an unchanged bf16 GEMM. It buys quantization-awareness, not speed.
- Activation memory halves under fp16/bf16 (e.g. 9.4 MB to 4.7 MB on the 768x768 linear), but at probe scale the driver-level footprint is dominated by weights/optimizer, not activations.

## Training probes (ssl-raven, matched settings)

Three runs on the same v4 SSL sample (`/Volumes/Sandisk/agents/tmp/ssl-v4-sample`, `ssl_train.csv`), identical seed/settings: `--objective ssl-raven --max-epochs 3 --warmup-epochs 1 --limit-train-batches 8 --max-frames 400 --train-num-buckets 8 --lr 0.0002 --save-top-k 0 --no-save-last`. That is 24 optimizer steps per run: a smoke check, not a convergence claim. Checkpoints were disabled (`save_top_k=0`) because each `.ckpt` is ~2.9 GB on the USB volume; the SSL encoder export still wrote `ssl_encoder.pth` per run.

| precision | wall_s | steps | loss epoch means (ep0/ep1/ep2) | final loss | it/s (last) | mps_driver_gb max |
|---|---:|---:|---|---:|---:|---:|
| bf16-mixed | 88.5 | 24 | -0.0043 / -0.0173 / -0.0305 | -0.0329 | 0.36 | 12.77 |
| 16-mixed (fp16+GradScaler) | 109.1 | 24 | -0.0028 / -0.0087 / -0.0234 | -0.0266 | 0.24 | 12.59 |
| fp32 | 120.9 | 24 | -0.0017 / -0.0142 / -0.0209 | -0.0193 | 0.23 | 13.26 |

Notes:

- All three runs completed with finite losses; `teacher_spread` stayed ~0.027-0.028 and `shuffle_gap` rose slowly, same shape as fp32. No divergence or scaler skips observed in 16-mixed.
- bf16-mixed was the fastest (~1.37x wall, ~1.5x per-step vs fp32) and reached the lowest loss at every epoch boundary in this probe. That is suggestive, not proof: 24 steps of a noisy SSL cosine loss at one seed cannot establish equal convergence.
- 16-mixed was slower than bf16 and no better on loss: on MPS the fp16 path does not beat bf16 end-to-end (GradScaler + cast overhead eats the microbenchmark gains), consistent with the bench table where fp16 ~ bf16.
- Memory at this scale is flat across precisions (12.6-13.3 GB driver); the 19.7 GB figure from the SSL calibration run comes from longer runs/EMA/optimizer state and was not reproduced here. bf16 does reduce activation bytes, which should help at longer `max_frames`/batch sizes, but the long-run footprint was not measured.
- Summaries: `/tmp/comilla-precision-work/{bf16-mixed,16-mixed,fp32}/mps_summary.json`; per-step metrics: `/tmp/comilla-precision-exp/ssl-prec-*/version_0/metrics.csv`.

## int8 / QAT viability

`ops/vsr_train/qat.py` already implements weight-only per-channel symmetric int8 fake-quant (STE) for `nn.Linear` and 1x1 `Conv1d`, encoder-only by default, matching the ORT dynamic-int8 export. The bench shows that path is slower on MPS, not faster, because MPS has no int8 linear/conv kernel to dispatch to; the fake-quant math runs in fp32/bf16 around an unchanged GEMM. Its value is quality parity with the shipped int8 graph, not training speed. fp8 has no training integration path at all on MPS today (no autocast dtype, no `linear`/`conv`/`sdpa` kernels, only tensor-wise `scaled_mm`).

## Owner guidance and the tiny-tts stack

The owner pointed at prior art on this machine: tiny-tts ran int4 QAT-from-scratch on MPS with a pure-PyTorch fake-quant (`~/Documents/prjcts/_own/tiny-tts/docs/research/2026-12-24-qat-from-scratch-spike-results.md`, `training/qat_spike.py`, `training/quant.py`, and the `qat-spike` skill). Its measured findings: no fp warmup phase is needed for int4 QAT-from-scratch; the keep-list is the load-bearing decision (input projection, output head and the modulation path stay in full precision, and quantizing the modulation path cost ~58% more held-out loss); and Muon beat AdamW under int4. The guidance routes, ranked for comilla:

- (b) PyTorch MPS fp16/bf16 plus gradient checkpointing/accumulation/optimizer tricks is the practical path, and it is what the probes above measured. This stays the recommendation.
- (d) A custom `autograd.Function`/straight-through-estimator fake-quant in pure Python is the cheap mechanics route (days, low complexity). Both `ops/vsr_train/qat.py` and tiny-tts already do exactly this; no new quantization kernel is needed for research.
- (a) MLX is a Metal-native framework worth considering for unified-memory inference fits, but adopting it for the pinned auto_avsr Lightning recipe is a training-loop rewrite, not a dtype fix.
- (c) Community MPS ports of bitsandbytes-like APIs are experimental and solve a problem comilla does not have: there is no int8 kernel on MPS to accelerate, which is what the capability probe showed.
- Custom Metal shader interop is weeks-to-months and Mojo/MAX is a clean route for a single kernel on CUDA and Metal, but neither replaces the training loop. Avoid both for this question.

The build-vs-port answer: comilla already has the deployment-matched fake-quant (`qat.py`, per-channel symmetric int8 STE matching ORT dynamic int8). tiny-tts contributes the methodology, not a missing primitive: a canonical quantizer shared by fake-quant and packer, keep-list scope sweeps, toggleable quantizers, and arm-parity assertions. If a lower-bit experiment is ever justified, port those pieces; do not write new quantization code or custom kernels. Note the deployment mismatch: tiny-tts targets packed int4 bytes, while comilla ships ORT dynamic int8, so int4 QAT would need a new export path that does not exist today.

## Recommendation

- Keep `bf16-mixed` as the default local MPS precision. It is the fastest of the three measured end-to-end, numerically stable on MPS (no GradScaler), and showed the best loss trajectory in the smoke probe.
- Use `fp32` only for debugging/numerical forensics, accepting ~1.4x wall cost.
- Do not switch local training to `16-mixed`: no speed benefit on M4 and it adds GradScaler complexity. Keep `16-mixed` semantics for the Kaggle T4 path where bf16 is unavailable; that is a venue constraint, not an MPS one.
- Do not pursue fp8/int8 for MPS training now. fp8 lacks the ops, int8 lacks the kernels, and the only int8 path (fake-quant STE) is slower. Revisit if upstream lands fp8 `linear`/`conv` or a real int8 GEMM-conv path; `scaled_mm` alone covers one op and showed no throughput win.
- Keep QAT (`qat.py`) for its actual purpose: making the trained weights robust to the int8 ORT export, evaluated through the eval harness, not as a speed lever. If a lower-bit QAT experiment is ever run, reuse tiny-tts's keep-list scope sweep and arm-parity checks (`qat-spike` skill) instead of inventing a new quantizer.

## Caveats

- 24 optimizer steps, one seed, one small SSL sample: this rules out regressions/divergence and ranks wall-clock, it does not prove equal convergence. A longer matched run (hundreds of steps) would be needed before changing pilot defaults.
- `save_top_k=0` was used to avoid ~2.9 GB checkpoints on the USB volume; `ssl_encoder.pth` (~730 MB/run) was still written. An earlier killed run left a partial `epoch=0.ckpt` under `/Volumes/Sandisk/agents/tmp/comilla-mps/exp-precision/`.
- fp8 e5m2 allocation failure and the "no fp8 autocast" claim come from the capability survey earlier in this spike plus torch 2.16 source/issue state; e4m3fn behavior is from `dtype_bench.py` on this machine.
- Microbenchmark shapes are representative but not exhaustive; real speedups depend on bucketed sequence lengths and the audio frontend.

## Non-blocking questions / defaults chosen

- ssl-raven (not supervised) was used for the quality probe because it is the active pilot objective and needs no transcripts; default if repeated: same.
- Checkpoints were disabled for speed; default if repeated: keep `--save-top-k 0` on USB volumes, or write exp-dir to internal disk for encoder exports.
- No QAT training probe was run; the microbenchmark already shows the STE path is slower, and QAT quality is an eval-harness question outside this spike.

## Artifacts

- `ops/mps/dtype_bench.py`: capability + microbenchmark probe.
- `ops/mps/train_local.py`, `ops/mps/probe.py`: `--precision {bf16-mixed,16-mixed,fp32}`, `--save-top-k 0` support.
- `ops/vsr_train/driver.py`: precision re-render without clone reset.
- Raw evidence (ephemeral): `/tmp/vsr-mps-dtype-bench.json`, `/tmp/comilla-precision-work/*/mps_summary.json`, `/tmp/comilla-precision-exp/*/metrics.csv`.
