# Training pilot module contract

2026-12-22. `training/pilot.py` is the measured VSR training pilot referenced by `ops/hf_jobs/submit.py` and the Kaggle kernels. It exists to measure the venue, not to train: steps/s, peak VRAM, crop throughput, checkpoint write time, and a kill-and-resume drill. Companion: `docs/autonomy-policy.md` (compute caps) and `docs/decisions.md`.

This is the venue-measurement step that must run before auto_avsr `train.py`. The Kaggle kernel (`ops/kaggle/vsr-train/`) now invokes `train.py` after this pilot, at 1 epoch / `max-frames` 400 / `lr=0.0002`, with our SentencePiece vocab over the hardcoded `unigram5000` filenames. The stub backend here is still a tiny stdlib stand-in so the local Apple Silicon smoke has no torch or CUDA torch install. Recipe: `ops/kaggle/vsr-train/README.md`.

## Running it

```bash
python -m training.pilot --dry-run
python -m training.pilot --allow-cpu --synthetic-data --steps 8 --kill-resume-drill
python -m training.pilot --steps 100 --kill-resume-drill
```

Exit codes: 0 completed (or `--dry-run`), 2 GPU assertion failed at step 0, 3 wall-clock budget exhausted (checkpoint written first), 1 any other failure.

`--dry-run` prints the resolved plan (command, kill step, dtype decision, artifact dir, GPU assertion verdict) and trains nothing. Use it to validate a venue before spending quota.

## What the pilot must measure

- steps/s (median seconds per optimizer step, from `train_log.jsonl`)
- peak VRAM (MB; 0 on the CPU smoke)
- crop throughput (crops/s and bytes/s walking the auto_avsr-format tree once before the step loop)
- checkpoint write time (seconds per atomic write)
- kill-and-resume drill (write, tear down, reload from disk, report continuity)

## Contract for notebook and job embedding

The same code runs in all three venues with zero interactive input:

- **Kaggle batch (reference):** the vsr-train kernel runs `python -m training.pilot --steps 100 --kill-resume-drill`. Artifacts land under `/kaggle/working`. Set the artifact dir with `PILOT_ARTIFACT_DIR` or `--artifact-dir`.
- **Colab (supervised second):** same argv in one cell. Copy the artifact directory off the ephemeral runtime disk before the last cell ends.
- **HF Jobs (paid overflow):** argv form; `ops/hf_jobs/submit.py` prints the full `hf jobs run` command including `PILOT_ARTIFACT_DIR=/run/artifacts/pilot` on volume `espetro/comilla-artifacts`. The script never submits.

Configuration is argv plus environment only. `PILOT_ARTIFACT_DIR` (or `--artifact-dir`) names the artifact directory. Everything the pilot writes lives under it: `train_log.jsonl` (one JSON record per step plus checkpoint, kill, resume and drill events), `pilot_report.json` (summary: environment, dtype decision, median s/step, peak VRAM, crop throughput, checkpoint write times, drill continuity), and `checkpoints/` (rolling, last 2).

## Hard guarantees

- **GPU assertion at step 0**: hard exit 2 unless CUDA is available and `nvidia-smi` is present. Silent CPU fallback is a documented failure mode; `--allow-cpu` exists only for the local Apple Silicon smoke and prints a loud warning. CPU smoke policy: tiny model, seconds.

- **dtype by compute capability, never `is_bf16_supported()`**: cc >= 8.0 is bf16 without a scaler; cc < 8.0 (T4 is 7.5) is fp16 with `GradScaler`. The capability tuple decides because bf16 *works* on T4 but is about 4x slower. The choice is asserted and logged at startup and stored in every checkpoint and the report.

- **Atomic full-state checkpoints** every `--ckpt-every` steps (default 25, plus the final step): weights, optimizer, scaler, RNG, step, sampler position, config hash, git revision. Writes go to a tmp file plus `os.replace` in the same directory; only the newest `--keep` (2) checkpoints survive. Resume is automatic from the newest complete checkpoint; stray tmp files are never loaded.

- **Kill-and-resume drill** (`--kill-resume-drill`): at `int(0.4 * steps)` the run writes a checkpoint, snapshots param/sampler hashes, tears down all state, rebuilds from disk alone, and verifies the reloaded checkpoint against the snapshot. Deviations are reported in `pilot_report.json` under `drill.continuity`, never hidden. Bitwise equality is expected on the stdlib CPU smoke.

- **Single GPU only, no DDP.** `CUDA_VISIBLE_DEVICES` is honored; more than one visible device is not an error but only device 0 is used.

## Data-dir contract

Expected Kaggle input: `/kaggle/input/comilla-vsr/`, auto_avsr preparation layout (Apache-2.0, `mpc001/auto_avsr` pin `182b62837773ab01052d4ac21ef1d2203ea7d267`):

```
/kaggle/input/comilla-vsr/
  labels/<dataset>_<split>_transcript_lengths_seg16s.csv
  <dataset>/<dataset>_video_seg16s/...   mouth-crop videos or .npy
  <dataset>/<dataset>_text_seg16s/...    transcript .txt
```

CSV row: `dataset,rel_path,input_length,token_id_str`, four comma-separated fields and nothing else, because upstream splits it into four names (`datamodule/av_dataset.py:56`). `rel_path` is relative to `<root>/<dataset>/` and upstream resolves the media as `<root>/<dataset>/<rel_path>` (`datamodule/av_dataset.py:62`).

The stored frames are 96x96 grayscale @25 fps (`preparation/detectors/mediapipe/video_process.py:59-60`). Upstream crops them to 88x88 when it reads them: a random crop for train (`datamodule/transforms.py:94`) and the centre crop for val and test (`datamodule/transforms.py:102`). The centre 88x88 is the device crop, so a 96x96 frame is the correct thing to store. The preparation step is the face-align plus mouth ROI the forks call `crop_mouth.py`.

`tools/vsr_data/to_auto_avsr.py convert` builds this tree from a `tools/vsr_data` export bundle, and `tools/vsr_data/proof_auto_avsr.py` proves the result against upstream's reading rules. The field mapping is in `tools/vsr_data/README.md`.

Only rows that already have an `accepted` provenance status may enter a real run; `research-only` data stays out of Track B. `--synthetic-data` builds a tiny stand-in tree for the CPU smoke and never touches the network. When `--data-root` holds a label file, the pilot measures that tree, so a converted tree can be validated on the CPU smoke before any venue run.

## What is real and what is stubbed

Real: the operational envelope (environment probe, GPU assertion, dtype policy, per-step structured logging, atomic rolling checkpoints, automatic resume, the kill drill with continuity verification, wall-clock budget, exit codes, artifact layout, crop-tree validation and throughput).

Stubbed: the model inside this module (tiny stdlib stand-in in `training/tiny.py`). The auto_avsr `train.py` recipe lives in `ops/kaggle/vsr-train/kernel.py` and runs only on Kaggle after this pilot succeeds. Upstream has no YAML config; flags are argparse. Vocab is not the clone's LRS3 `unigram5000`. A real GPU fit, VRAM at 250M / `max-frames` 400, and one-epoch wall clock are Kaggle-only.

`torch` is not a declared dependency of this package. Venues install CUDA torch from their image. This Mac must not get a CUDA torch install. The CPU smoke runs on the stdlib so `python -m unittest discover -s Tests` stays torch-free.

## Kaggle kernel

`ops/kaggle/vsr-train/` is the batch kernel that measures with this module and then runs `train.py`. `ops/kaggle/gpu-probe/` is the GPU inventory kernel. Packaging only; pushing is a manual, user-confirmed step. Local:

```bash
python ops/kaggle/gpu-probe/kernel.py --dry-run
python ops/kaggle/vsr-train/kernel.py --dry-run
python ops/kaggle/vsr-train/kernel.py --local-smoke
```

Stdout on Kaggle is a JSONL `.log` stream, so every measurement is a file under `/kaggle/working`. The kernel copies `train_log.jsonl`, `pilot_report.json`, checkpoints, `last.ckpt` if `train.py` wrote one, and `run_summary.json` there, then prints an HF push plan (dry-run unless a token is present and `--push` is set; upload itself is still refused).
