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

`vsr-train/` is the VSR training kernel. Recipe details, the vocab answer, venue patches, quota, and the Kaggle-only verification list live in `ops/kaggle/vsr-train/README.md`.

1. Bootstrap: uv + CPython 3.11 if `uv` is on PATH, otherwise the kernel's pip. Install auto_avsr's documented deps (`torch`, `torchvision`, `torchaudio`, `pytorch-lightning`, `sentencepiece`, `av`). Clone `mpc001/auto_avsr` at pin `182b62837773ab01052d4ac21ef1d2203ea7d267` (Apache-2.0) and patch the clone for T4 (no wandb, 16-mixed, optional SLURM_JOB_ID, skip `ensemble` when there are fewer than 10 epoch files, 2 dataloader workers).
1. Data-dir contract: `/kaggle/input/comilla-vsr/` must already contain auto_avsr-format mouth crops and a labels CSV. The kernel does not download data. Attach a dataset named `comilla-vsr` only after that tree is built from `accepted` provenance rows. Labels are copied to a writable `data_root`; media dirs are symlinked because `/kaggle/input` is read-only.
1. Tokenizer: `train.py` has no tokenizer CLI and `TextTransform` hardcodes LRS3 `unigram5000`. The kernel installs our SPM (shipped in the tree, or trained from `*_text_seg16s`) over those filenames and refuses the clone's LRS3 files.
1. Measured pilot: `python -m training.pilot --steps 100 --kill-resume-drill` with artifacts under `/kaggle/working/pilot_out`. Runs before `train.py`.
1. Real `train.py` invocation (Kaggle only): `--modality video --num-nodes 1 --gpus 1 --max-epochs 1 --max-frames 400 --lr 0.0002`, from scratch. `--local-smoke` never calls it.
1. Export: copy pilot files, `last.ckpt` if present, `train-exp/` and `run_summary.json` to `/kaggle/working`.
1. HF push helper: print the `huggingface-cli upload` plan. Dry-run unless a token is present and `--push` is set; upload is still refused.

```bash
python ops/kaggle/vsr-train/kernel.py --dry-run
python ops/kaggle/vsr-train/kernel.py --local-smoke
```

Off Kaggle, the kernel defaults to `--dry-run` so a stray `python kernel.py` cannot clone or train. `--local-smoke` runs the CPU pilot with synthetic crops.

Prepared, not executed. Cap 10 GPU h/week (`docs/autonomy-policy.md`):

```bash
kaggle kernels push -p ops/kaggle/vsr-train
kaggle kernels status joqsocjoq/comilla-vsr-train
kaggle kernels output joqsocjoq/comilla-vsr-train -p /tmp/comilla-vsr-train-out
```

Stdout is only a JSONL `.log` stream, so every measurement is a file. Coarse `VSR-KERNEL {...}` markers are the greppable progress line.

## vsr-ssl-pretrain

`vsr-ssl-pretrain/` pretrains the video encoder with `ssl-raven` on unlabeled (video, audio) pairs, in capped sessions that resume. The runbook (data upload, cost, push, monitor, fetch, resume) is `ops/kaggle/vsr-ssl-pretrain/README.md`. Order for the SSL pilot:

1. `gpu-probe`, which has no recorded run.
1. Prepare about 10 h of pairs with `ssl_prepare.py` and upload them as `joqsocjoq/comilla-vsr-ssl`.
1. One 2 hour gate session, then resume if the stop rule says `continue`. About 15 to 17 T4-hours in total (estimated), over two quota weeks.
1. `vsr-train` from scratch and again from `ssl_encoder.pth`.

## Datasets

`joqsocjoq/comilla-vsr` (labeled crops, for `vsr-train`) was uploaded on 2026-12-22 (`docs/decisions.md`, M3.4b). `joqsocjoq/comilla-vsr-ssl` (prepared pairs, for `vsr-ssl-pretrain`) has not been created.
