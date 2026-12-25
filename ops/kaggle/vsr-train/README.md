# vsr-train kernel

Pilot-scale auto_avsr `train.py` on Kaggle batch. The kernel never calls `kaggle kernels push` and never uploads to HF.

Pin: `mpc001/auto_avsr@182b62837773ab01052d4ac21ef1d2203ea7d267` (Apache-2.0). Read at that commit, not vendored.

## What it runs on Kaggle

1. Assert `nvidia-smi` (T4 via `machine_shape: NvidiaTeslaT4`).
1. Install torch / torchvision / torchaudio / pytorch-lightning / sentencepiece / av.
1. Clone the pin into `/kaggle/working/auto_avsr` and apply the venue patches listed below.
1. Check `/kaggle/input/comilla-vsr/` (labels CSV + 96x96 mouth crops). Attach dataset `joqsocjoq/comilla-vsr` only after that tree is built from `accepted` rows.
1. Bind a writable `data_root` (copied labels, symlinked media) because `/kaggle/input` is read-only.
1. Tokenizer step (see below). Refuse the LRS3 `unigram5000` that ships in the clone.
1. `python -m training.pilot --steps 100 --kill-resume-drill` against that tree.
1. Venue smoke: the same `ops/vsr_train/driver.py` config with `limit_train_batches=4` / `limit_val_batches=2`, 1 epoch, logged to `train_smoke.log`. A non-zero exit marks `train_smoke_failed` and the full train never runs.
1. `python train.py` at 1 epoch, 1 GPU, `max-frames` at least 400, `lr=0.0002`, from scratch unless a pretrained encoder is set (below), logged to `train.log`.
1. Copy pilot artifacts plus `last.ckpt` / `train-exp/` to `/kaggle/working`.
1. Print the HF upload command. Do not run it.

Off Kaggle, `--dry-run` prints the plan (default). `--local-smoke` runs the CPU pilot with synthetic crops and does not clone or call `train.py`.

```bash
python ops/kaggle/vsr-train/kernel.py --dry-run
python ops/kaggle/vsr-train/kernel.py --local-smoke
```

## Pretrained encoder

To start from the `vsr-ssl-pretrain` encoder instead of from scratch:

1. Add `"joqsocjoq/comilla-vsr-ssl-pretrain"` to `kernel_sources` in `kernel-metadata.json`. Its latest output is then mounted under `/kaggle/input`.
1. In `kernel.py`, change the `PRETRAINED_ENCODER` default from `""` to `"auto"` (a pushed kernel gets no env vars or flags).
1. Push as usual.

The kernel then passes `--pretrained-model-path <path>/ssl_encoder.pth --transfer-encoder` to both the smoke and the full `train.py`, and prints a `pretrained_encoder` marker with the path. It exits before installing anything if there is no `ssl_encoder.pth` or more than one. The decoder and CTC head still start fresh. For the comparison, run it once with each setting, keep the same labeled dataset and seed, and fetch the first run's output before pushing the second. The current schedule is 1 epoch, which is unlikely to separate the two; settle the epoch count before spending quota on it.

Off Kaggle: `python ops/kaggle/vsr-train/kernel.py --dry-run --pretrained-encoder path/to/ssl_encoder.pth`.

## Vocab / lexicon

`train.py` has no tokenizer flag. `TextTransform` hardcodes `spm/unigram/unigram5000.model` and `unigram5000_units.txt` (`datamodule/transforms.py:20-32`). Those files in the clone are the LRS3 English model from `INSTRUCTION.md` (md5 `f2f6e8407b86538cf0c635a534eda799` / `e652da86609085b8f77e5cffcd1943bd`). That is research-corpus-built and must not enter a Track B run.

Upstream's own instruction for a new language or domain is: train SentencePiece on your corpus (`spm/train.sh`), then change `SP_MODEL_PATH` and `DICT_PATH`. This kernel keeps the hardcoded names and replaces the files in the writable clone:

- If the data tree already has our `unigram5000.model` + `unigram5000_units.txt` (under `labels/`, `spm/unigram/`, or the root), copy them over. Token ids in the CSVs are assumed to match, as `to_auto_avsr.py` writes them only with `--spm-model` / `--units`.
- Else train a unigram model from `*_text_seg16s/*.txt` (`vocab_size=500`, `hard_vocab_limit=false`), write units the way `spm/train.sh` does (`<unk> 1`, then pieces), overwrite the clone files, and rewrite the CSV token field.
- Else exit. Missing transcripts and missing our SPM is a hard stop, not a fall-back to LRS3.

A 500-piece vocab is the pilot default because accepted text is still small. M3.6 still wants a vocab trained on the full accepted corpus; this kernel does not pretend 5000 LRS3 pieces are that vocab.

## train.py surface at the pin

No YAML. Everything is argparse. Required: `--exp-dir`, `--exp-name`, `--modality`, `--root-dir`, `--train-file`, `--num-nodes`. Label files are filenames under `{root-dir}/labels/`. Video rows are `dataset,rel_path,input_length,token_id_str`. `rel_path` is relative to `{root-dir}/{dataset}/`. Stored crops are 96x96; the loader takes 88x88.

Pilot flags this kernel passes: `--modality video --num-nodes 1 --gpus 1 --max-epochs 1 --warmup-epochs 0 --max-frames 400 --train-num-buckets 8 --lr 0.0002` (`warmup=0` because `WarmupCosineScheduler` divides by `max_epochs - warmup_epochs`). From-scratch subset training in the upstream README uses `lr=0.0002`. There is no `--precision` and no architecture-size flag; the model is the 12-block 768-wide Conformer (~250M).

Gaps the CLI cannot express are patched in the clone after checkout by `ops/vsr_train/driver.py` from a `TrainConfig` (the same driver `ops/mps/train_local.py` uses; only the config values differ per venue):

- `os.environ["SLURM_JOB_ID"]` (set default `"0"`).
- `WandbLogger` imported and passed to `Trainer` (drop it, `logger=False`).
- fp32 only (`precision="16-mixed"` for T4).
- `ensemble()` always loads `epoch={n}.ckpt` for the last 10 epochs (catch and skip).
- `DataModule` default `num_workers=10` (`2` on T4).

If a patch string does not match the pin, the kernel exits instead of training an unpatched tree.

## Quota and the command to submit

Comilla cap: 10 GPU h/week on this Kaggle account, shared with tiny-tts, one batch session at a time (`docs/autonomy-policy.md`). Printed, not executed:

```bash
kaggle kernels push -p ops/kaggle/vsr-train
kaggle kernels status joqsocjoq/comilla-vsr-train
kaggle kernels output joqsocjoq/comilla-vsr-train -p /tmp/comilla-vsr-train-out
```

Load credentials from `.env` yourself. Do not paste keys into the shell history. Push only while `joqsocjoq/comilla-vsr` holds accepted-provenance crops.

## What only a real Kaggle run can verify

- T4 16 GB holds the 250M video model at `max-frames=400` with 16-mixed
- `torchvision.io.read_video` decodes our 96x96 mp4 crops
- one epoch finishes inside the batch wall clock
- SentencePiece trains on the attached transcripts
- the venue patches still apply after clone
- dataset `joqsocjoq/comilla-vsr` is attached and matches the contract
- `last.ckpt` is written after `ensemble` skips
