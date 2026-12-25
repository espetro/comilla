# vsr-ssl-pretrain kernel

Runs the `ssl-raven` pretraining pilot (`ops/vsr_train/ssl_raven.py`) on a Kaggle T4. Nothing here pushes a kernel or uploads data; every command in this runbook is yours to run. Background: `docs/research/2026-12-24-ssl-pretrain-design.md` and the 2026-12-25 entries in `docs/decisions.md`. Nothing from this run is a recognition claim.

## What one session does

It finds `labels/ssl_train.csv` under `/kaggle/input`, checks that every clip has its mp4 and a 16 kHz mono wav, installs deps and clones comilla (`develop`) and auto_avsr at the pin, runs a 4 batch smoke, then trains for `SESSION_MINUTES`. Checkpoints go to scratch (`/kaggle/temp`), and at the end these are moved to `/kaggle/working`: `ssl_encoder.pth` (about 730 MB), `last.ckpt` (about 6 GB), `metrics_version_*.csv`, `run_summary.json`. `train.log` and `train_smoke.log` are there too.

Settings are the pilot's: 20 epochs with 1 warmup epoch, one clip per step, `max_frames` 400, lr 2e-4, weight decay 0.04, mask 0.2 with 3 frame spans, EMA 0.999 to 1, instance-normalised targets. One deviation: the decision log says bf16, but the T4 is Turing, so this kernel uses fp16 with a GradScaler.

`ssl_encoder.pth` is written after every session, including a partial one. Only the one from a run that reached 20 epochs is the pilot result.

## Cost

Estimated from M4 throughput, not measured on a T4: 10 h of video for 20 epochs is 18M frames, about 15 to 17 T4-hours at 290 to 340 frames/s. The comilla cap is 10 GPU h/week, so plan on two quota weeks:

| Session | `SESSION_MINUTES` | Quota week |
| --- | --- | --- |
| 1, gate | 120 | 1 |
| 2 | 420 | 1 |
| 3 | 540 (or less, the run stops at 20 epochs) | 2 |

Bootstrap and the smoke count against quota too. After session 1, compare the frame rate in `train.log` with the estimate and resize the later sessions. A Kaggle GPU session ends at 12 h, so never set more than 540.

Dataset v4 alone (1.53 h) would cost about 2.5 T4-hours for 20 epochs. It checks the venue, it is not the pilot.

## Before the first push

1. This packaging must be merged to `develop`: the kernel clones `develop` on Kaggle.
1. Run the GPU probe. The repo has no record of it ever running, and T4 memory, speed and the current image are all unmeasured here.

```bash
kaggle kernels push -p ops/kaggle/gpu-probe
kaggle kernels status joqsocjoq/comilla-gpu-probe
kaggle kernels logs joqsocjoq/comilla-gpu-probe
```

1. Load Kaggle credentials from `.env` yourself. Do not paste keys into the shell.

## Data upload

The dataset is the output directory of `ssl_prepare.py`, unchanged:

```
labels/ssl_train.csv                                   youtube-commons,youtube-commons_video_seg16s/<clip>.mp4,<frames>,
youtube-commons/youtube-commons_video_seg16s/<clip>.mp4   96x96, 25 fps, gray mouth crop
youtube-commons/youtube-commons_video_seg16s/<clip>.wav   16 kHz mono, aligned to the first frame
```

The pilot wants about 10 h of sections fetched with audio. That much is not on disk yet (v4 has 1.53 h). Only `accepted` provenance rows may go in (`docs/provenance-register.md`). Pass every manifest, and pass `--limit`, which defaults to 6 clips:

```bash
uv run ops/vsr_train/ssl_prepare.py "$OUT" path/to/manifest.jsonl ... --limit 1000000
python ops/kaggle/vsr-ssl-pretrain/kernel.py --dry-run --data-root "$OUT"   # "data" must show clips and hours, no error
```

A manifest row needs `clip_id` and `video_path` (relative to the manifest, or absolute). For a tree that is already cropped, such as v4, write those rows from its label CSVs. Budget about 0.65 GB per hour of video.

Then add `$OUT/dataset-metadata.json`:

```json
{"title": "comilla-vsr-ssl", "id": "joqsocjoq/comilla-vsr-ssl", "licenses": [{"name": "CC-BY-4.0"}]}
```

and upload it (private is the default, do not pass `--public`):

```bash
kaggle datasets create -p "$OUT" --dir-mode zip
kaggle datasets status joqsocjoq/comilla-vsr-ssl
```

Kaggle unpacks the directory zips, so the tree appears as above under `/kaggle/input`. Later changes use `kaggle datasets version -p "$OUT" -m "..." --dir-mode zip`.

## Push, monitor, fetch

```bash
kaggle kernels push -p ops/kaggle/vsr-ssl-pretrain
kaggle kernels status joqsocjoq/comilla-vsr-ssl-pretrain
```

It is a batch run, so there is nothing to watch. When the status is `complete` or `error`:

```bash
kaggle kernels logs joqsocjoq/comilla-vsr-ssl-pretrain | grep VSR-KERNEL
kaggle kernels output joqsocjoq/comilla-vsr-ssl-pretrain -p "$RUN" \
  --file-pattern '(run_summary\.json|metrics_.*\.csv|train.*\.log|ssl_encoder\.pth|last\.ckpt)$'
```

Use a new `$RUN` directory per session, on a disk with at least 7 GB free. Fetch before pushing again, so each session's files are kept. Always pass `--file-pattern`; the full output includes both cloned source trees.

## The gate after session 1

Read `stop_rule.verdict` in `run_summary.json`:

- `continue`: at epoch 1 (the second epoch), `loss_minus_bound` is below -0.3 and `shuffle_gap` above 0.3, and `teacher_spread` never fell under 0.018.
- `stop`: do not spend more quota. Record the numbers in `docs/decisions.md`.
- `too_early`: the session did not reach epoch 1 (slower than estimated, or more data than 10 h). Resume with another short session.

The kernel only reports the verdict. It does not stop itself mid-session.

## Resume

1. Upload the fetched `last.ckpt` as a private dataset (`kaggle datasets create` the first time, `kaggle datasets version` after), with `"id": "joqsocjoq/comilla-vsr-ssl-ckpt"` in its `dataset-metadata.json`. The directory must hold one `last.ckpt`.
1. Add `"joqsocjoq/comilla-vsr-ssl-ckpt"` to `dataset_sources` in `kernel-metadata.json`.
1. In `kernel.py`, change the two defaults: `SSL_RESUME` to `"auto"` and `SSL_SESSION_MINUTES` to the next row of the table. A pushed kernel gets no env vars, so the file is what runs.
1. Push.

The kernel adds the minutes already in the checkpoint to the cap, so `SESSION_MINUTES` always means this session. Keep the same dataset and `MAX_EPOCHS` across sessions, or the schedule shifts. A session that hits its cap in the middle of an epoch may lose the part since the last epoch checkpoint.

## Out of memory

T4 memory is unmeasured and the margin may be small: the T4 has 16 GB, and on the M4 the MPS driver peaked at 14.1 GB with the cache emptied every step and 19.2 GB without. If the smoke or the run fails with CUDA OOM, lower the `SSL_MAX_FRAMES` default; longer clips are then left out, and the count is in the `data` marker. Accumulation (`SSL_ACCUMULATE`) neither saves nor costs memory and stays at 1. A smoke pass does not prove the longest clip fits.

## Using the encoder

See "Pretrained encoder" in `../vsr-train/README.md`.

## Local checks

```bash
python ops/kaggle/vsr-ssl-pretrain/kernel.py --dry-run       # also the default off Kaggle
python ops/kaggle/vsr-ssl-pretrain/kernel.py --local-smoke
```

`--local-smoke` writes synthetic pairs, checks them against the data contract and runs the CPU pilot. It needs no torch and does not run the SSL model.

## What only a real run can verify

- fp16 `ssl-raven` stays finite on a T4 and the longest clip fits in 16 GB
- the frame rate, and so the whole cost table
- torchcodec and torchaudio decode the pairs on the Kaggle image
- a capped run leaves `last.ckpt`, and resuming from it continues the schedule
- `/kaggle/temp` has room for two 6 GB checkpoints plus one being written
