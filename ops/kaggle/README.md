# Kaggle kernels

Batch "Save & Run All" / API-push shape only, never a babysat interactive session. Account quota is shared with tiny-tts; comilla's cap is 10 GPU h/week (`docs/autonomy-policy.md`). Packaging lives here. Pushing is a manual, user-confirmed step. These files never call `kaggle kernels push`.

## gpu-probe

`gpu-probe/` records what the T4 box actually is: Python, RAM, disk, `nvidia-smi`, torch CUDA, compute capability, and a small fp16 vs bf16 GEMM bench on 88x88-crop-ish shapes. Run it once per venue generation before trusting dtype or VRAM numbers.

```bash
python ops/kaggle/gpu-probe/kernel.py --dry-run
```

Metadata: private script kernel, `enable_gpu: true`, `machine_shape: NvidiaTeslaT4`, internet on. The plumbing lesson from tiny-tts still applies: `machine_shape` can be dropped silently, so any GPU kernel re-asserts `nvidia-smi` at runtime.

Prepared, not executed:

```bash
kaggle kernels push -p ops/kaggle/gpu-probe
```

Load credentials from `.env` yourself. Do not paste keys into the shell history.

## vsr-train

`vsr-train/` is the VSR training kernel skeleton.

1. Bootstrap: uv + CPython 3.11 if `uv` is on PATH, otherwise the kernel's pip. Install auto_avsr's documented deps (`torch`, `torchvision`, `torchaudio`, `pytorch-lightning`, `sentencepiece`, `av`). Clone `mpc001/auto_avsr` at pin `182b62837773ab01052d4ac21ef1d2203ea7d267` (Apache-2.0).
1. Data-dir contract: `/kaggle/input/comilla-vsr/` must already contain auto_avsr-format mouth crops and a labels CSV. The kernel does not download data. Attach a dataset named `comilla-vsr` only after that tree is built from `accepted` provenance rows.
1. Train invocation stub: prints the `train.py --modality video --root-dir /kaggle/input/comilla-vsr ...` argv. Does not run it. Recipe and configs are M3.4 after data decisions.
1. Measured pilot: `python -m training.pilot --steps 100 --kill-resume-drill` with artifacts under `/kaggle/working/pilot_out`.
1. Export: copy `train_log.jsonl`, `pilot_report.json`, checkpoints and `run_summary.json` to `/kaggle/working`.
1. HF push helper: print the `huggingface-cli upload` plan. Dry-run unless a token is present and `--push` is set; upload is still refused in this plumbing.

```bash
python ops/kaggle/vsr-train/kernel.py --dry-run
python ops/kaggle/vsr-train/kernel.py --local-smoke
```

Off Kaggle, the kernel defaults to `--dry-run` so a stray `python kernel.py` cannot clone or train. `--local-smoke` runs the CPU pilot with synthetic crops.

Prepared, not executed:

```bash
kaggle kernels push -p ops/kaggle/vsr-train
kaggle kernels status joqsocjoq/comilla-vsr-train
kaggle kernels output joqsocjoq/comilla-vsr-train -p /tmp/comilla-vsr-train-out
```

Stdout is only a JSONL `.log` stream, so every measurement is a file. Coarse `VSR-KERNEL {...}` markers are the greppable progress line.

## Dataset

`kernel-metadata.json` names `joqsocjoq/comilla-vsr` as the input dataset. That dataset does not exist yet. Create it from accepted crops+transcripts after M3.1/M3.2; until then leave `dataset_sources` as the contract and do not push the kernel.
