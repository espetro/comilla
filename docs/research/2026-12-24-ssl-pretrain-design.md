# SSL pretraining for comilla VSR: architecture decision

Date: 2026-12-24. Follows sections 1b and 2a of `2026-12-24-vsr-scaling-plan.md`.

## Decision

Take option A: implement RAVEn-style masked prediction on the auto_avsr Conformer we already export. The spike for it is in `ops/vsr_train/ssl_raven.py`, behind `TrainConfig(objective="ssl-raven")`. Do not start the 50-100 h pilot yet. It does not fit the Kaggle quota at a useful epoch count, and the audio it needs was deleted from the harvest.

## Correction to the premise

The scaling plan says MIT-licensed pretraining code exists in `ahaliassos/raven` and `ahaliassos/usr2`. It does not. At `raven@9fd9a37` there is fine-tuning and test code only, and the README says pretraining code is "coming soon". `usr2@e9e9c94` only runs inference and evaluation. The first `ahaliassos/usr` repo (`6115c87`) does contain pretraining code, but it has no license file, so we cannot copy it. AV-HuBERT's code is under a Meta non-commercial license.

So both options mean writing the pretraining learner ourselves from the paper. `ssl_raven.py` was written that way. I read `usr`'s pretraining files while researching and copied nothing from them.

## The pretext task

From RAVEn (arXiv 2212.06246). BRAVEn (arXiv 2404.02098) keeps the same structure with different weights and a smaller video predictor.

Each modality has a student and a teacher with the same encoder. The teacher is an exponential moving average of the student (momentum ramps from 0.999 to 1) and sees unmasked input. The student sees input with spans of 3 frames zeroed, where each frame starts a span with probability 0.2 (audio is masked in matching units of 640 samples). Shallow Transformer predictors, with mask tokens added at their input, map student outputs to teacher outputs under a negative cosine loss:

| Prediction | Frames scored |
| --- | --- |
| video student to audio teacher | all |
| audio student to video teacher | all |
| audio student to audio teacher | masked only |

The targets are the teachers' outputs. There are no MFCC cluster labels and no clustering iterations; those belong to AV-HuBERT, which starts from k-means over MFCCs and re-clusters on model features in later iterations.

The task needs audio. In the RAVEn prediction ablation (Table 3, LRS3 low-resource, Base), within-modal prediction alone gives 92.7 VSR WER against 32.9 for the full scheme. A video-only pretrain is not worth running.

## Options

| | A: port the objective to auto_avsr | B: adopt the RAVEn/BRAVEn encoder |
| --- | --- | --- |
| Video encoder | 3D conv + ResNet-18, 12-block Conformer, 768-d (182M parameters) | same frontend, 12-block Transformer, 512-d (about 52M) |
| Forward cost per frame, video plus audio | 0.79 GMAC | 0.52 GMAC |
| Evidence that the objective works on this encoder | none published | RAVEn and BRAVEn results |
| Pretraining code | ours (done as a spike) | ours, same amount |
| Fine-tuning | existing driver, `--transfer-encoder` | new model, Lightning module and data config, or a second clone to patch |
| ONNX export | unchanged (`ops/onnx`) | new export and decoder step, new parity gate, shape constants change (768 to 512) |
| Published weights as init | none we may use | none we may use (research only) |

The GMAC figures are forward-pass counts from `torch`'s flop counter, not timings. The parameter count for B's encoder is the frontend plus a 512-d, 12-layer relative-position Transformer built from auto_avsr's own blocks, which approximates RAVEn Base.

The usual argument for B is that someone else has proven it. That is weaker than it looks here, because we cannot use their weights and they did not release the training code, so we would be reproducing the result either way. B's real advantage is compute, about 1.5x per frame. That is not enough to pay for a second export path and a second parity gate before we know pretraining helps at our data scale.

One risk is specific to A. RAVEn found that normalisation before the MLP matters: BatchNorm gives 32.9 VSR WER and LayerNorm 39.0 (Table 10b). The Conformer uses LayerNorm before its feed-forward layers, although its convolution module has BatchNorm. If A underperforms, test this first.

## What option A consists of

| Piece | Source |
| --- | --- |
| Frontends, Conformer, video and audio decode, bucketing, warmup-cosine schedule | auto_avsr at the pin, imported as is |
| Patching, argv, logger, precision, venue settings | `ops/vsr_train/driver.py`; the SSL runtime is copied into the clone like `qat_runtime.py` |
| Teachers, predictors, masking, cosine losses, EMA, unlabeled datamodule | `ops/vsr_train/ssl_raven.py` (new) |
| Video and audio pairs from harvested sections | `ops/vsr_train/ssl_prepare.py` (new) |

Pretraining writes `ssl_encoder.pth` with `frontend.`, `proj_encoder.` and `encoder.` keys. Supervised fine-tuning loads it with `--pretrained-model-path ssl_encoder.pth --transfer-encoder`, and export afterwards is the same as today. I loaded the spike's file into a fresh `E2E` model with those key rules and all keys matched. The driver passes those two flags when `pretrained_encoder_path` is set.

Choices in the spike that differ from the paper or that the paper leaves open:

| Setting | Spike | RAVEn |
| --- | --- | --- |
| Learning rate | 2e-4 (driver default) | 3e-3 |
| Gradient clip | 10 (upstream `train.py`) | 5 |
| Drop path | none | 0.05 |
| Batch | 1 clip, about 330 frames | up to 96 s of video per GPU |
| Teacher normalisation | dropout off, BatchNorm on batch statistics | not specified |

The batch size matters most. The method relies on normalisation layers to avoid collapse, and statistics from one clip are noisy. The runtime logs `teacher_spread`, the per-dimension standard deviation of normalised video targets; 0 means collapse and 0.036 is the value for evenly spread 768-d vectors.

## Spike result

M4, MPS, bf16, full 12-block encoders, 7 clips (2,295 frames), 4 epochs, 28 steps, under `mps:gpu`:

| Measure | Value |
| --- | --- |
| Total loss, first and last step | -0.01, -1.81 (minimum possible -3) |
| `teacher_spread` | 0.027 throughout |
| Step rate | 0.36 it/s, about 118 frames/s |
| Peak MPS driver memory | 15.6 GB |

This shows the mechanics work: the loss is finite, backward runs, the EMA updates and the export loads. It says nothing about representation quality. Over 28 steps the teacher barely moves from its random initialisation, so the falling loss mostly means the students are fitting a random network.

## Compute estimate

Frames at 25 fps: 50 h is 4.5M, 100 h is 9M.

| | MPS (M4) | Kaggle T4 |
| --- | --- | --- |
| Frames/s | 118 measured over 80 s of training | about 450, assumed |
| Steps per epoch, 50 h / 100 h, one clip per step | 13.5k / 27k | 13.5k / 27k |
| Hours per epoch, 50 h / 100 h | 11 / 21 | 2.8 / 5.6 |
| 30 epochs, 50 h / 100 h | 320 / 640 | 83 / 167 |
| 150 epochs (paper), 50 h / 100 h | 1,600 / 3,200 | 420 / 830 |

The T4 number is not measured for this task. Our supervised smoke runs logged about 2.4 it/s on a T4 against 0.53 it/s on the M4, and I applied that ratio of about 4.5 with a margin. The MPS number is optimistic: the earlier MPS end-to-end run fell from 0.53 to about 0.1 it/s once the fanless machine heated up, so sustained MPS time could be several times the table.

T4 memory is also untested. The MPS peak of 15.6 GB includes allocator cache, but a T4 has less than 16 GB, so `max_frames` may need to come down.

At 10 GPU hours a week, 30 epochs on 50 h is about 8 weeks. The scaling plan's 15-100 T4-hours for 30-50 epochs is too low for this encoder.

## Calibration run on dataset v4

Run on 2026-12-25 on the M4 (24 GB), under `mps:gpu`, with the spike's settings (bf16, 12 blocks, one clip per step, `max_frames` 400, lr 2e-4, one warmup epoch of a five epoch cosine schedule). The data was all 460 clips of dataset v4 (137,725 frames, 1.53 h). A 125 minute cap stopped it after 4 epochs and 8 steps, 1,844 steps in total. This is a mechanics and throughput run. It says nothing about recognition quality.

| Epoch | Frames/s | Clips/s | Seconds | Loss at end | `teacher_spread` at end |
| --- | --- | --- | --- | --- | --- |
| 0 | 85.5 | 0.286 | 1,606 | -2.59 | 0.018 |
| 1 | 75.2 | 0.251 | 1,827 | -2.84 | 0.013 |
| 2 | 74.6 | 0.249 | 1,843 | -2.90 | 0.013 |
| 3 | 73.1 | 0.244 | 1,879 | -2.92 | 0.013 |

Loss values are means over the last 20 steps of each epoch. Seconds are summed step times, so they include data loading but not the checkpoint write at the end of each epoch. No logged value was non-finite. Peak MPS driver memory was 19.2 GB and peak process footprint 19.7 GB, with 11 to 12 GB of swap in use on the machine. A Lightning checkpoint is 6.0 GB and `ssl_encoder.pth` is 728 MB.

The sustained rate is about 75 frames/s, not the 118 the spike measured over 80 s. At that rate one epoch takes about 17 h on 50 h of video and 33 h on 100 h. Keeping the table's assumed T4 to M4 ratio gives roughly 290 to 340 frames/s on a T4 instead of 450, so 30 epochs on 50 h is about 110 to 130 T4-hours instead of 83, and the 20 epoch pilot on 10 h is about 15 to 17. The T4 rate is still not measured.

`teacher_spread` fell from 0.027 to 0.013 in the first two epochs and then stayed there. It did not reach 0, but 0.013 is about a third of the value for evenly spread targets. As a rough bound, a predictor that always outputs the mean target would score about -2.8 at this spread, and the run reached -2.92. Most of the fall in the loss is therefore explained by the targets becoming alike, and the pilot should treat this as a partial collapse risk. The cause is worked out in the next section.

The handoff works with the trained file. `check_handoff.py` found all 604 encoder tensors present, equal after loading into the fine-tuning model, finite, and different from a fresh initialisation. A 36 step supervised run started from it with `train_local.py --pretrained-encoder` on the labeled v4 split, with finite losses. It was too short to show any trend.

## Collapse diagnosis

Run on 2026-12-25 against the RAVEn and BRAVEn papers and the AV-HuBERT paper (arXiv 2201.02184). One correction first: AV-HuBERT predicts discrete cluster assignments, so it has no EMA teacher and no target normalisation to copy.

Mismatches, ranked by how likely they were to cause the collapse:

| Rank | Setting | Ours before | Papers | Status |
| --- | --- | --- | --- | --- |
| 1 | Target normalisation | only the Conformer's final affine LayerNorm, applied per frame | BRAVEn instance-normalises targets to prevent collapse and says RAVEn's final LayerNorm plays a similar role; RAVEn also has BatchNorm before each encoder MLP | fixed, `ssl_target_norm` |
| 2 | Batch | 1 clip, about 300 frames | up to 96 s (RAVEn) or 2,400 frames (BRAVEn) per GPU, many GPUs | `ssl_accumulate` added, mechanics checked only |
| 3 | BatchNorm before encoder MLPs | LayerNorm | BatchNorm, 32.9 against 39.0 VSR WER with LayerNorm (RAVEn Table 10b) | not done: changes the encoder we fine-tune and export |
| 4 | Targets and predictors | last block, 2-block predictors, audio mask 0.2 | BRAVEn: mean of all blocks, 1-block video predictor, audio mask 0.4 | not done, aimed at quality |
| 5 | Learning rate and warmup | 2e-4, 1 epoch of 5 | 3e-3, 40 epochs of 150 | unchanged |
| 6 | Gradient clip, drop path | 10, none | 5, 0.05 | unchanged |

EMA schedule, video mask probability and span, and which frames each loss scores already match. RAVEn sums each loss over frames and we average it, which weights the masked-only audio term about twice as much, the weight BRAVEn chose.

Rank 1 is a problem because the loss is a cosine: a component shared by every frame's target can be predicted without looking at the input. The runtime now logs the exact size of that shortcut for each step (`constant_bound`, the best loss for one output per clip), `loss_minus_bound`, and `shuffle_gap`, how much better a prediction matches its own frame than a random frame of the same clip. Loss values are not comparable across target norms. `loss_minus_bound` is.

| Run | Steps | Loss | `constant_bound` | `loss_minus_bound` | `shuffle_gap` | `teacher_spread` |
| --- | --- | --- | --- | --- | --- | --- |
| old targets | 150-174 | -2.01 | -2.06 | +0.04 | 0.004 | 0.026 |
| instance norm | 100-200 | -0.07 | -0.08 | 0.00 | 0.07 | 0.028 |
| instance norm | 400-500 | -0.67 | -0.14 | -0.52 | 0.60 | 0.025 |
| instance norm | 800-900 | -1.46 | -0.45 | -1.01 | 1.22 | 0.023 |
| instance norm | 1,300-1,350 | -1.81 | -0.61 | -1.21 | 1.50 | 0.023 |

`teacher_spread` is measured on the raw teacher output, before target normalisation, so it compares with the calibration run, which was at 0.018 by step 460 and 0.013 from step 900. `constant_bound` grows during the run even with instance norm, so watch the margin and not the loss.

The old-target run died at step 175 with an MPS out-of-memory error. The runtime now empties the MPS cache after every step. The fixed run then completed 1,350 steps (405,000 frames, 65 minutes) with peak driver memory 14.1 GB, against 19.2 GB in the calibration run, at about 104 frames/s against 75. The machine's other load was not controlled, so do not read the speed difference as measured.

For a T4: accumulation adds no memory, while a true batch of more than one clip does not look feasible at 400 frames. T4 memory is still unmeasured. If it runs out, lower `max_frames` in both `ssl_prepare.py` and the training config. With accumulation the teacher also updates once per optimizer step, so a fixed EMA momentum of 0.999 makes it move more slowly per clip.

## Smallest pilot that gives a signal

1. Re-fetch about 10 h of YouTube-Commons sections with audio and run `ssl_prepare.py` over them.
2. Pretrain for 20 epochs. That is 18M frames: about 11 T4-hours, or 42 MPS hours at the optimistic rate. Use the settings and stop rule in the 2026-12-25 entry of `docs/decisions.md`.
3. Fine-tune twice on the same labeled split with the same seed and schedule, once from scratch and once from `ssl_encoder.pth`.
4. Compare validation loss and decoder accuracy on held-out speakers. Any recognition claim goes through `eval/run.py`.

Expect a small effect or none. AV-HuBERT at 30 h labeled goes from 84.1 to 77.8 WER with 100 h of unlabeled data (their Table 3), and this pilot is a tenth of that with less labeled data. A gap in the validation curves would justify scaling up. No gap at 10 h would not prove the method fails, so decide in advance whether a null result is worth about a week of quota.

Step 2 on a T4 is packaged in `ops/kaggle/vsr-ssl-pretrain/` (runbook in its README), with `save_last` on so sessions can resume.
