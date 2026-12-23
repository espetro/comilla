# MPS training validation for auto_avsr (M3.4c, 2026-12-23)

Proof-scale check that the pinned auto_avsr recipe trains on this Mac's MPS
before/alongside the Kaggle T4 pilot. This is sanity validation, not a venue
prediction: there is no measured MPS→T4 comparison anywhere in the project, and
40 steps on 40 clips says nothing about convergence. Framing follows the
tiny-tts memory playbook (`~/Documents/prjcts/_own/tiny-tts/docs/research/`).

Hardware: MacBook Air, Apple M4, 24 GB unified memory, fanless.
Clone: `auto_avsr@182b62837773ab01052d4ac21ef1d2203ea7d267`.
Data: `/Volumes/Sandisk/agents/tmp/comilla-vsr-autoavsr` (46 YouTube-Commons
clips, 40 train / 1 val / 5 test, 333–367 frames each at 96×96 mouth crops).
Env: `uv venv` Python 3.13 on /Volumes/Sandisk, torch 2.16.0, torchvision
0.29.2, torchaudio 2.11.1, pytorch-lightning 2.6.6, torchcodec 1.0.0,
sentencepiece 0.2.3, av 19.1.0.

## Reproduce

```bash
uv venv /Volumes/Sandisk/agents/tmp/comilla-mps/.venv --python 3.13
uv pip install --python /Volumes/Sandisk/agents/tmp/comilla-mps/.venv/bin/python \
    torch torchvision torchaudio torchcodec pytorch-lightning sentencepiece av huggingface_hub
python ops/mps/train_local.py --dry-run
python ops/mps/train_local.py \
    --python /Volumes/Sandisk/agents/tmp/comilla-mps/.venv/bin/python \
    --max-epochs 1 --warmup-epochs 0 --max-frames 400 \
    --train-num-buckets 8 --lr 0.0002
```

`ops/mps/train_local.py` applies `MPS_PATCHES` to the clone (same exact-match
contract as `VENUE_PATCHES` in `ops/kaggle/vsr-train/kernel.py`), installs our
`unigram5000` SPM via the kernel's `install_shipped` path, builds the same
argv shape as `train_argv`, and runs `train.py` with
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` (required: the default allocator cap
misreads unified memory). Metrics land in a CSVLogger under
`exp/<exp-name>/version_*/metrics.csv`; a JSON summary with loss first/last,
peak MPS memory and s/step is written to `work/mps_summary.json`.

## Measured run (bf16-mixed, batch ≈ 1 clip of ~350 frames per step)

| metric | value |
| --- | --- |
| steps | 40 (one epoch, 40 train clips) |
| s/step | ~1.9 (0.53 it/s sustained; tqdm epoch 1:15) |
| wall time | 490 s including sanity val, val epoch, and ~11.5 GB of `.ckpt` writes to USB |
| peak `torch.mps.driver_allocated_memory` | 10.71 GB |
| `current_allocated_memory` at step end | 3.77 GB |
| loss_step | first-10 mean 494.4 → last-10 mean 407.1 (min 242, max 752; single-clip batches are noisy) |
| epoch aggregates | train loss_epoch 438.1, val loss 373.3–375.0, decoder_acc_val ~0.024–0.036 |
| checkpoint | `epoch=0.ckpt` + `last.ckpt` (+ `-v1` top-k copies, ~2.87 GB each), `torch.load` verified: epoch 0, global_step 40, 767 tensors |
| ensemble | skipped cleanly (`epoch=-9.ckpt` missing, expected under 10 epochs) |

bf16-mixed was accepted by Lightning on MPS ("Using bfloat16 Automatic Mixed
Precision") and trained without fp16. Per the playbook, bf16 on this chip buys
activation memory, not speed.

## Data-validity smoke (void-training guard)

- All 46 label rows resolve to existing mp4 + txt pairs; every SPM id is within
  the shipped vocab (242 units + blank/eos).
- Spot-decoded clips via torchcodec: 96×96×3, ~350 frames, pixel std 33–52,
  mean ~103–142 — real imagery, not black or static frames.
- Val loss (373) is in the same range as train epoch loss (438), not
  near-zero-trivial; decoder_acc_val ~2–3% is plausible for 40 steps from
  scratch. This proves the pipeline moves real gradients, not that the model
  learned anything.

## Patches needed beyond the Kaggle VENUE_PATCHES

1. `cosine.py`: `verbose=` kwarg removed in modern torch → `TypeError` at
   scheduler construction.
2. `av_dataset.load_video`: `torchvision.io.read_video` was removed in
   torchvision 0.29 → decode via `torchcodec.decoders.VideoDecoder(path)[:]`,
   which already returns T×C×H×W uint8.
3. `lightning.training_step`: `all_gather` returns a 0-dim tensor under the
   single-device strategy → guard `batch_sizes.dim() > 0`.
4. `num_workers=0`: macOS spawn cannot pickle the lambda transforms inside
   `AudioTransform`/`VideoTransform`; workers>0 dies in the dataloader.
   Decode is CPU-side and fast enough at this scale (~46 clips).
5. `torchaudio.load` now requires `torchcodec` even for the unused audio
   path (`AddNoise` loads `babble_noise.wav` unconditionally in the train
   transform).
6. `log_every_n_steps=1` + an `on_train_batch_end` hook logging
   `mps_allocated_gb`/`mps_driver_gb` — measurement only.

## Gotchas

- **`--warmup-epochs` must be < `--max-epochs`.** `WarmupCosineScheduler`
  divides by `total_steps - warmup_steps`; `--max-epochs 1 --warmup-epochs 1`
  (exactly what `kernel.py`'s `train_argv` emits for the Kaggle pilot:
  `PILOT_MAX_EPOCHS` for both) crashes with `ZeroDivisionError` on the first
  post-warmup step. The Kaggle kernel will hit this; fix is `--warmup-epochs 0`
  for a 1-epoch pilot or a scheduler guard. Not patched here — flagged for the
  venue path.
- Checkpoint writes dominate wall time on the USB volume: ~5.7–11.5 GB of
  `.ckpt` files (epoch + last + top-k `-v1` copies) took most of the 490 s.
  Expect the same on any external-disk exp-dir; point `--exp-dir` at fast
  storage for repeated runs.
- `save_top_k=10` with one epoch still writes `epoch=0-v1.ckpt` + `last.ckpt`
  on top of the epoch/last pair.
- Loss is noisy per step (batch ≈ 1 clip); judge descent on windowed means,
  not single steps. 40 steps is not a convergence signal.
- Thermal: the run is ~90 s of GPU work, far below the ~12 min throttle window
  measured in tiny-tts; no throttling observed or expected at this scale.

## Verdict

The pinned recipe trains end-to-end on MPS: forward, backward, AdamW step,
LR scheduler, val loop, checkpoint write/load. Local MPS is viable for
proof-scale iteration (hours-scale runs at this clip count are cheap); it is
not a substitute venue — throughput per step is unmeasured against T4 and the
data is 46 clips either way.
