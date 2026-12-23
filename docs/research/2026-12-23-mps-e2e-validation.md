# MPS E2E validation: 3-epoch run on the extended 117-clip tree (M3.4d, 2026-12-23)

Follow-up to `2026-12-23-mps-training-validation.md` (M3.4c). Longer bounded
run on MPS plus a checkpoint decode smoke, ahead of the M3.6 scratch-training
decision. Same hardware (MacBook Air M4, 24 GB, fanless), same clone pin
`auto_avsr@182b62837773ab01052d4ac21ef1d2203ea7d267`, same bf16-mixed recipe.

## Extended data tree

`bulk-s1` (coordinate job 474 output) landed 72 additional 96x96 mouth-crop
clips (~313–367 frames, 25 fps) at
`/Volumes/Sandisk/agents/tmp/comilla-yt-data/bulk-s1/`. One overlaps the
existing tree, so the pool is 46 + 71 = 117 clips. `bulk-s0` is the source of
the original 46 (45/46 id overlap) and was not re-added.

Built `/Volumes/Sandisk/agents/tmp/comilla-vsr-autoavsr-v2` (builder script
`/Volumes/Sandisk/agents/tmp/comilla-mps/work/build_v2.py`, scratch, not
committed): symlinks the v1 `youtube-commons/` tree, adds `bulk-s1/` via
symlink, and writes three label CSVs (`comilla_{train,val,test}_...`) that
`discover_label_files` picks up ahead of the v1 names. Splits: **102 train /
10 val / 5 test**: the 10-clip val is the original 1 val clip plus a
deterministic every-8th holdout of 9 bulk-s1 clips. Token ids were encoded
with the shipped unigram5000 SPM (`install_shipped` path, `rewritten_rows=0`).

## Run

```bash
python3 ops/mps/train_local.py \
    --data-root /Volumes/Sandisk/agents/tmp/comilla-vsr-autoavsr-v2 \
    --exp-name vsr-mps-e2e --work-dir /Volumes/Sandisk/agents/tmp/comilla-mps/work-e2e \
    --max-epochs 3 --warmup-epochs 1 --save-top-k 1 \
    --python /Volumes/Sandisk/agents/tmp/comilla-mps/.venv/bin/python
```

New flag `--save-top-k` (patch rewrites the hardcoded `save_top_k=10`): each
`.ckpt` is ~2.87 GB and the Sandisk volume had 14 GB free, so top-k was cut
to 1. The M3.4c pilot's `.ckpt` files were deleted beforehand to free ~11 GB
(their verification is already recorded in the M3.4c doc; metrics CSVs and
`work/mps_summary.json` were kept). Final artifacts: `epoch=2.ckpt` +
`last.ckpt`, `torch.load` verified epoch 2 / global_step 306.

## Measured results

306 steps (3 epochs × 102 clips, ~1 clip/step), bf16-mixed, lr 2e-4,
warmup 1 epoch, batch ≈ 1 clip of ~350 frames.

| metric | value |
| --- | --- |
| wall time | 2216 s (~37 min; inflated by ckpt IO + contention, see below) |
| GPU step rate | epoch 0: 0.53 it/s → epoch 1: 0.42 it/s → epoch 2: ~0.09–0.10 it/s average |
| peak `torch.mps.driver_allocated_memory` | 11.68 GB |
| train loss_epoch | 454.3 → 381.8 → 346.8 |
| val loss | 411.2 → 371.6 → 366.2 |
| decoder_acc_val | 0.075 → 0.135 → 0.138 |
| loss_ctc_val / loss_att_val (ep 2) | 493.7 / 352.0 |

Step-loss windowed means (51-step windows): 484.0 → 424.5 → 387.2 → 376.5 →
348.3 → 345.3. **Trajectory is still descending at step 306**: no plateau,
no overfit signature on 102 clips. Val loss tracks train loss with a stable
~20-point gap; decoder_acc_val more than doubled but remains low, as expected
this early.

## Thermal / contention read (honest)

The tiny-tts docs predict ~15% step-time degradation over ~12 sustained
minutes on this fanless Air. Observed degradation was far larger and **not
cleanly attributable to thermal alone**: a parallel tiny-tts MPS pilot
(`training.pilot --device mps`, batch 8, started 14:20) shared the GPU and
unified memory for the second half of the run. Epoch 0 ran clean at
0.53 it/s; epoch 1 averaged 0.42 it/s; epoch 2 collapsed to ~0.05–0.10 it/s
mid-epoch while system memory free fell to ~13% (pageouts 417k), then
recovered to ~0.09–0.10 it/s. Interpretation: thermal throttle is real but
bounded (~15%/12 min per tiny-tts measurements); the epoch-2 cliff was mostly
the concurrent job plus memory pressure, not a thermal wall. For M3.6 venue
planning: keep MPS runs exclusive (do not share the GPU with other pilots)
and expect roughly the tiny-tts envelope (~15% degradation over 12 min) when
running solo. Extrapolation beyond ~37 min wall remains unverified.

## Checkpoint decode smoke (void-training guard)

New `ops/mps/decode_smoke.py`: loads the `.ckpt` into the pinned
`ModelModule`, replays the val split through the real
`DataModule.val_dataloader` preprocessing, and greedily decodes via
frontend → proj_encoder → encoder → CTC head.

Results on `last.ckpt` (epoch 2, step 306), 5 val batches / 10 clips:

- Checkpoint loads with **0 missing keys**; manual forward reproduces the
  logged val loss (366.87 vs 366.17); the smoke path is the same math the
  trainer ran, so decode behavior reflects the model, not a plumbing bug.
- **Greedy CTC decode: all-blank.** Argmax is token 0 (`<blank>`) at 728/728
  frames across all clips → empty transcripts. This is genuine model state:
  the CTC head has collapsed to blank, the classic early-CTC failure mode,
  plausible at 306 steps with `ctc_weight=0.1` (CTC loss still ~494).
- **Beam search (beam=5, decoder+ctc scorers): degenerate repetition.** Best
  hyp is `IF YOU WORO` + `R`×~360, score −780, length = max. In-vocab,
  finite, non-empty, but garbage text, as expected from a 306-step scratch
  model.

Verdict: plumbing verified end-to-end (load → forward → decode → in-vocab
ids); output quality is nil, which is the honest expectation at proof scale
and says nothing about M3.6. Two watch-items for the real run: (1) whether
the CTC head escapes blank collapse early; if it persists past warmup,
`ctc_weight`/loss balance needs a look; (2) decode smoke should be re-run on
M3.6 checkpoints with the same script; PASS criteria there should be
qualitative (non-empty, non-repetitive, target overlap > 0), not the
proof-scale bar.

## What this does and does not prove

Proves: the recipe trains stably for hundreds of steps on MPS, loss keeps
descending, val tracks train, checkpoints round-trip and decode through both
the CTC and beam paths without NaN/OOV/shape errors. Does not prove: anything
about convergence, WER, or MPS→T4 equivalence: 306 steps on 102 clips is
still smoke scale. The Kaggle v4 pilot and M3.6 remain the real signals.
