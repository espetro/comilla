# Remote training venues

Scaffolding so M3.4 to M3.6 can run the moment accepted data exists. Plumbing only: no dataset downloads, no Kaggle pushes, no HF Jobs submissions, no real auto_avsr training run.

Pattern adapted from tiny-tts (`ops/kaggle`, `ops/hf_jobs`, measured pilot first). Comilla-specific pieces are the auto_avsr crop+transcript contract, the VSR pilot measurements, and the 10 GPU h/week Kaggle cap shared with tiny-tts (`docs/autonomy-policy.md`).

## Venues

| Venue | Role | Gate |
| --- | --- | --- |
| Kaggle batch | Free reference. Script kernels, T4, one active session. | 10 GPU h/week for comilla. Push is user-confirmed. |
| Colab | Supervised second. Trigger-then-checkpoint, Lilo Default profile. | 2 h/session, 6 GPU h/week. Never a reCAPTCHA. |
| HF Jobs | Paid overflow. | `ops/hf_jobs/submit.py` prints the command and cost ceiling. Never submits. |

Credentials live in the repo-root `.env`. Never print them, never commit them, never write them into kernels, logs or artifact metadata.

## Layout

- `kaggle/gpu-probe/`: inventory kernel (platform, nvidia-smi, torch, fp16 vs bf16 GEMM on VSR-ish shapes).
- `vsr_train/driver.py`: unified configurable train driver for the pinned auto_avsr recipe (M3.4e). One `TrainConfig` renders the clone patches and the `train.py` argv; `run()` tees output to a log file. Both venues delegate to it.
- `kaggle/vsr-train/`: training kernel skeleton (uv/py3.11 bootstrap, `/kaggle/input/comilla-vsr/` contract, `train.py` invocation via `vsr_train.driver` with a T4 config, venue smoke stage with batch limits, measured pilot, export to `/kaggle/working/`, HF push helper that dry-runs unless creds and `--push`).
- `hf_jobs/submit.py`: prints `hf jobs run` with flavor, timeout, cost ceiling and artifact dir.
- `hf_push.py`: shared push planner. Dry-run by default; upload refused in this milestone even if a token is present.
- `training-pilot.md`: the measured-pilot contract (exit codes, dtype policy, GPU assertion, artifact layout).
- `mps/train_local.py`: local Apple-Silicon training path for the pinned auto_avsr recipe (M3.4c). Thin wrapper over `vsr_train.driver` with an MPS `TrainConfig` (bf16-mixed or fp32, CSVLogger, torchcodec decode, per-step MPS-memory metrics), installs our SPM via the kernel's `install_shipped` path, runs one bounded `train.py` epoch. Proof-scale only; Kaggle remains the venue.

The Python entry the venues actually run is `python -m training.pilot` in the repo root.

## Local smoke (no remote, no GPU)

```bash
python -m training.pilot --dry-run
python -m training.pilot --allow-cpu --synthetic-data --steps 8 --kill-resume-drill --artifact-dir /tmp/comilla-pilot
python ops/hf_jobs/submit.py
python ops/kaggle/gpu-probe/kernel.py --dry-run
python ops/kaggle/vsr-train/kernel.py --dry-run
python ops/kaggle/vsr-train/kernel.py --local-smoke
python -m unittest discover -s Tests -p 'test_*.py'
```

`--dry-run` prints the plan and exits 0. `--allow-cpu` is the Apple Silicon smoke only; a venue run without a GPU exits 2.

## What this does not contain

No training recipe, no hydra/lightning configs, no dataset fetch, no kernel push scripts that call the Kaggle API, no `hf jobs run` execution. Those wait on accepted-provenance data (M3.1/M3.2) and an explicit user confirmation for anything that spends quota or money.
