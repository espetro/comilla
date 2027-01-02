"""Unified configurable driver for the pinned auto_avsr ``train.py``.

One ``TrainConfig`` renders both the clone patches and the ``train.py`` argv,
so the Kaggle T4 kernel and the local MPS wrapper differ only in config values.
Stdlib only: the Kaggle kernel uploads ``kernel.py`` flat and loads this file
by path after cloning comilla.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

AUTO_AVSR_PIN = "182b62837773ab01052d4ac21ef1d2203ea7d267"

# The driver is loaded by path on Kaggle (the kernel uploads itself flat), so
# it stays stdlib-only: the QAT runtime is located next to this file instead
# of imported as a package.
QAT_RUNTIME_NAME = "qat_runtime.py"
QAT_SCHEDULES = ("none", "final-fraction")
SSL_RUNTIME_NAME = "ssl_runtime.py"
SSL_CONFIG_ENV = "COMILLA_SSL_CONFIG"
OBJECTIVES = ("supervised", "ssl-raven")
SSL_TARGET_NORMS = ("instance", "none")


def _qat_runtime_path() -> Path:
    return Path(__file__).resolve().parent / "qat.py"


@dataclass
class TrainConfig:
    """Everything that varies between venues for one ``train.py`` invocation."""

    accelerator: str = "gpu"  # "mps" | "gpu" | "cpu"
    precision: str | None = "16-mixed"  # Lightning precision; None/"32"/"fp32" = fp32, no kwarg
    strategy: str = "ddp"  # "ddp" | "auto"
    num_workers: int = 2
    devices: int = 1
    num_nodes: int = 1
    max_epochs: int = 1
    warmup_epochs: int = 0
    max_frames: int = 400
    save_top_k: int = 10
    # Upstream writes both a top-k checkpoint and ``last.ckpt``. The two copies
    # are the same weights, so on a disk-constrained box that doubles the cost
    # of every run for nothing: the top-k copy is what the monitor tracks.
    save_last: bool = True
    lr: float = 0.0002
    train_num_buckets: int = 8
    limit_train_batches: int | None = None  # smoke runs only; None = full epoch
    limit_val_batches: int | None = None
    # Wall-clock cap; Lightning stops cleanly, so on_train_end still runs.
    max_time_minutes: int | None = None
    # Encoder-only init (frontend, proj_encoder, encoder), e.g. ssl_encoder.pth.
    pretrained_encoder_path: Path | None = None
    # Full Lightning checkpoint to resume from (train.py --ckpt-path).
    ckpt_path: Path | None = None
    exp_name: str = "vsr-pilot"
    exp_dir: Path = Path("exp")
    root_dir: Path = Path(".")
    modality: str = "video"
    train_file: str = "comilla_train_transcript_lengths_seg16s.csv"
    val_file: str | None = None
    test_file: str | None = None
    logger: str = "none"  # "none" -> logger=False; "csv" -> CSVLogger under exp_dir
    sync_batchnorm: bool = True
    log_every_n_steps: int | None = None
    log_mps_memory: bool = False  # per-step torch.mps memory metrics in lightning.py
    single_process: bool = False  # all_gather returns 0-dim; guard the loss scale
    video_decoder: str = "torchcodec"  # "torchvision" | "torchcodec"; canonical AV1 needs torchcodec
    # Quantization-aware training. "none" = plain training; "final-fraction"
    # = train full precision, then enable weight-only fake quantization for
    # the last ``qat_fraction`` of the schedule (the fine-tune-then-QAT shape
    # that ParetoQ 2025 and Interspeech 2022 recommend over QAT-from-scratch).
    qat_schedule: str = "none"
    qat_fraction: float = 0.25
    qat_bits: int = 8
    qat_include_decoder: bool = False  # decoder ships FP32 today
    # "ssl-raven" swaps train.py onto ssl_raven.py (audio-visual masked
    # prediction, no transcripts). The ssl_* values only apply to it.
    objective: str = "supervised"
    ssl_mask_prob: float = 0.2
    ssl_mask_length: int = 3
    ssl_ema_momentum: float = 0.999
    ssl_predictor_dim: int = 512
    ssl_predictor_blocks: int = 2
    ssl_encoder_blocks: int = 12  # fewer only for mechanics checks
    ssl_weight_decay: float = 0.04
    # "instance" normalises each teacher channel over the clip (BRAVEn); "none"
    # is the setup that partially collapsed on the v4 calibration run.
    ssl_target_norm: str = "instance"
    # Clips per optimizer step. No extra memory, unlike a larger batch.
    ssl_accumulate: int = 1
    env: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.precision in ("32", "fp32"):
            self.precision = None
        if self.strategy not in ("auto", "ddp"):
            raise ValueError(f"strategy must be 'auto' or 'ddp', got {self.strategy!r}")
        if self.logger not in ("none", "csv"):
            raise ValueError(f"logger must be 'none' or 'csv', got {self.logger!r}")
        if self.video_decoder not in ("torchvision", "torchcodec"):
            raise ValueError(f"video_decoder must be 'torchvision' or 'torchcodec', got {self.video_decoder!r}")
        if self.qat_schedule not in QAT_SCHEDULES:
            raise ValueError(f"qat_schedule must be one of {QAT_SCHEDULES}, got {self.qat_schedule!r}")
        if not (0.0 <= self.qat_fraction <= 1.0):
            raise ValueError(f"qat_fraction must be in [0,1], got {self.qat_fraction}")
        if self.qat_bits not in (4, 8):
            raise ValueError(f"qat_bits must be 4 or 8, got {self.qat_bits}")
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}, got {self.objective!r}")
        if self.objective != "supervised":
            if self.qat_schedule != "none":
                raise ValueError("QAT applies to supervised fine-tuning, not SSL pretraining")
            if not 0.0 < self.ssl_mask_prob < 1.0 or self.ssl_mask_length < 1:
                raise ValueError("ssl_mask_prob must be in (0,1) and ssl_mask_length >= 1")
            if not 0.0 < self.ssl_ema_momentum <= 1.0:
                raise ValueError(f"ssl_ema_momentum must be in (0,1], got {self.ssl_ema_momentum}")
            if self.ssl_target_norm not in SSL_TARGET_NORMS:
                raise ValueError(f"ssl_target_norm must be one of {SSL_TARGET_NORMS}, got {self.ssl_target_norm!r}")
            if self.ssl_accumulate < 1:
                raise ValueError(f"ssl_accumulate must be >= 1, got {self.ssl_accumulate}")


@dataclass(frozen=True)
class Patch:
    rel: str
    old: str
    new: str
    name: str
    pattern: str | None = None  # regex alternative to `old`; always re-renders


def _logger_line(config: TrainConfig) -> str:
    if config.logger == "csv":
        line = "        logger=CSVLogger(save_dir=args.exp_dir, name=args.exp_name),\n"
    else:
        line = "        logger=False,\n"
    if config.precision:
        line += f'        precision="{config.precision}",\n'
    return line


def _trainer_block(config: TrainConfig) -> str:
    strategy_src = "DDPStrategy(find_unused_parameters=False)" if config.strategy == "ddp" else '"auto"'
    block = (
        f"        devices={config.devices},\n"
        f'        accelerator="{config.accelerator}",\n'
        f"        strategy={strategy_src},\n"
    )
    if config.log_every_n_steps is not None:
        block += f"        log_every_n_steps={config.log_every_n_steps},\n"
    if config.limit_train_batches is not None:
        block += f"        limit_train_batches={config.limit_train_batches},\n"
    if config.limit_val_batches is not None:
        block += f"        limit_val_batches={config.limit_val_batches},\n"
    if config.max_time_minutes is not None:
        block += f'        max_time={{"minutes": {config.max_time_minutes}}},\n'
    if config.objective == "ssl-raven" and config.ssl_accumulate > 1:
        block += f"        accumulate_grad_batches={config.ssl_accumulate},\n"
    return block


# Matches the pristine devices/accelerator/strategy lines AND any block this
# driver already rendered (including smoke-run limit_* kwargs), so re-applying
# a different config to the same clone rewrites the block instead of failing.
_TRAINER_BLOCK_PATTERN = (
    r"        devices=[^\n]*,\n"
    r'        accelerator="[^"]*",\n'
    r"        strategy=[^\n]*,\n"
    r"(?:        (?:log_every_n_steps|limit_train_batches|limit_val_batches|max_time|accumulate_grad_batches)=[^\n]*,\n)*"
)

_TRAIN_PY_TRAINER_OLD = (
    "        devices=args.gpus,\n"
    '        accelerator="gpu",\n'
    "        strategy=DDPStrategy(find_unused_parameters=False),\n"
)

# The logger line and the precision line it may carry are one rendered unit:
# matching them together lets a clone move between fp32 and mixed precision
# without a manual reset.
_LOGGER_PRECISION_PATTERN = (
    r"        logger=(?:WandbLogger\([^\n]*\)|False|CSVLogger\([^\n]*\)),\n"
    r"(?:        precision=\"[^\"]*\",\n)?"
)

_MPS_METRICS_PATCH = Patch(
    "lightning.py",
    "    def on_test_epoch_start(self):\n",
    "    def on_train_batch_end(self, outputs, batch, batch_idx):\n"
    "        if torch.backends.mps.is_available():\n"
    "            self.log(\n"
    '                "mps_allocated_gb",\n'
    "                torch.mps.current_allocated_memory() / 2**30,\n"
    "                on_step=True,\n"
    "                on_epoch=False,\n"
    "                prog_bar=False,\n"
    "            )\n"
    "            self.log(\n"
    '                "mps_driver_gb",\n'
    "                torch.mps.driver_allocated_memory() / 2**30,\n"
    "                on_step=True,\n"
    "                on_epoch=False,\n"
    "                prog_bar=False,\n"
    "            )\n"
    "            # Clip lengths vary, so cached buffers pile up over a long run.\n"
    "            torch.mps.empty_cache()\n\n"
    "    def on_test_epoch_start(self):\n",
    "per-step MPS memory metrics",
)

_ALL_GATHER_PATCH = Patch(
    "lightning.py",
    "        batch_sizes = self.all_gather(batch_size)\n"
    "        loss *= batch_sizes.size(0) / batch_sizes.sum()  # world size / batch size\n",
    "        batch_sizes = self.all_gather(batch_size)\n"
    "        loss *= (batch_sizes.size(0) / batch_sizes.sum()) if batch_sizes.dim() > 0 else 1.0  # world size / batch size\n",
    "all_gather is 0-dim on a single device",
)

_TORCHCODEC_PATCH = Patch(
    "datamodule/av_dataset.py",
    '    vid = torchvision.io.read_video(path, pts_unit="sec", output_format="THWC")[0]\n'
    "    vid = vid.permute((0, 3, 1, 2))\n"
    "    return vid\n",
    "    from torchcodec.decoders import VideoDecoder\n\n"
    "    # torchvision >= 0.29 removed io.read_video; torchcodec returns T x C x H x W uint8.\n"
    "    return VideoDecoder(path)[:]\n",
    "torchvision read_video removed; decode via torchcodec",
)


_FLAC_AUDIO_PATCH = Patch(
    "datamodule/av_dataset.py",
    '    waveform, sample_rate = torchaudio.load(path[:-4] + ".wav", normalize=True)\n'
    "    return waveform.transpose(1, 0)\n",
    "    stem = path.rsplit('.', 1)[0]\n"
    "    for suffix in ('.flac', '.wav'):\n"
    "        candidate = stem + suffix\n"
    "        if os.path.exists(candidate):\n"
    "            waveform, sample_rate = torchaudio.load(candidate, normalize=True)\n"
    "            return waveform.transpose(1, 0)\n"
    "    raise FileNotFoundError(stem + '.flac')\n",
    "canonical FLAC audio with legacy wav fallback",
)


def _objective_patches(config: TrainConfig) -> list[Patch]:
    """Point ``train.py`` at the module and datamodule for ``config.objective``.

    Always rendered, so a clone patched for SSL goes back to supervised.
    """
    ssl = config.objective == "ssl-raven"
    return [
        Patch(
            "train.py",
            "from datamodule.data_module import DataModule\n",
            "from ssl_runtime import SSLDataModule as DataModule\n" if ssl
            else "from datamodule.data_module import DataModule\n",
            f"datamodule for {config.objective}",
            pattern=r"from (?:datamodule\.data_module import DataModule|ssl_runtime import SSLDataModule as DataModule)\n",
        ),
        Patch(
            "train.py",
            "    from lightning import ModelModule\n",
            "    from ssl_runtime import SSLModule as ModelModule\n" if ssl
            else "    from lightning import ModelModule\n",
            f"lightning module for {config.objective}",
            pattern=r"    from (?:lightning import ModelModule|ssl_runtime import SSLModule as ModelModule)\n",
        ),
    ]


def ssl_env(config: TrainConfig) -> dict[str, str]:
    """The SSL settings the runtime reads; empty for supervised runs."""
    if config.objective == "supervised":
        return {}
    return {SSL_CONFIG_ENV: json.dumps({
        "mask_prob": config.ssl_mask_prob,
        "mask_length": config.ssl_mask_length,
        "ema_momentum": config.ssl_ema_momentum,
        "predictor_dim": config.ssl_predictor_dim,
        "predictor_blocks": config.ssl_predictor_blocks,
        "encoder_blocks": config.ssl_encoder_blocks,
        "weight_decay": config.ssl_weight_decay,
        "target_norm": config.ssl_target_norm,
        "accumulate": config.ssl_accumulate,
        "num_workers": config.num_workers,
    })}


def prepare_ssl(fork: Path, runtime_path: Path | None = None) -> bool:
    """Copy the SSL runtime next to the clone; returns True when it exists."""
    src = runtime_path or Path(__file__).resolve().parent / "ssl_raven.py"
    if not src.is_file():
        return False
    (Path(fork) / SSL_RUNTIME_NAME).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    return True


def build_patches(config: TrainConfig) -> list[Patch]:
    """Render the patch list for ``config`` against the pinned clone."""
    logger_import_old = "from pytorch_lightning.loggers import WandbLogger\n"
    if config.logger == "csv":
        logger_import = Patch("train.py", logger_import_old,
                              "from pytorch_lightning.loggers import CSVLogger\n",
                              "WandbLogger -> CSVLogger import")
    else:
        logger_import = Patch("train.py", logger_import_old, "",
                              "drop WandbLogger import")

    patches = [
        _FLAC_AUDIO_PATCH,
        *_objective_patches(config),
        logger_import,
        Patch(
            "train.py",
            _TRAIN_PY_TRAINER_OLD,
            _trainer_block(config),
            f"devices/accelerator/strategy for {config.accelerator}",
            pattern=_TRAINER_BLOCK_PATTERN,
        ),
        Patch(
            "train.py",
            "        num_nodes=args.num_nodes,\n",
            f"        num_nodes={config.num_nodes},\n",
            "single node",
        ),
        Patch(
            "train.py",
            "        sync_batchnorm=True,\n",
            f"        sync_batchnorm={config.sync_batchnorm},\n",
            "sync_batchnorm matches strategy",
        ),
        Patch(
            "train.py",
            '        logger=WandbLogger(name=args.exp_name, project="auto_avsr_lipreader", group=args.group_name),\n',
            _logger_line(config),
            "logger and precision for venue",
            pattern=_LOGGER_PRECISION_PATTERN,
        ),
        Patch(
            "train.py",
            '    args.slurm_job_id = os.environ["SLURM_JOB_ID"]\n',
            '    args.slurm_job_id = os.environ.get("SLURM_JOB_ID", "0")\n',
            "SLURM_JOB_ID optional",
        ),
        Patch(
            "train.py",
            "    trainer.fit(model=modelmodule, datamodule=datamodule, ckpt_path=args.ckpt_path)\n"
            "    ensemble(args)\n",
            "    trainer.fit(model=modelmodule, datamodule=datamodule, ckpt_path=args.ckpt_path)\n"
            "    try:\n"
            "        ensemble(args)\n"
            "    except Exception as exc:\n"
            '        print("ensemble skipped:", exc)\n',
            "ensemble optional under 10 epochs",
        ),
        Patch(
            "train.py",
            "        save_top_k=10,\n",
            f"        save_top_k={config.save_top_k},",
            "checkpoint top-k for disk budget",
            pattern=r"        save_top_k=\d+,",
        ),
        Patch(
            "train.py",
            "        save_last=True,\n",
            f"        save_last={config.save_last},",
            "drop the duplicate last.ckpt when the top-k copy is enough",
            pattern=r"        save_last=(True|False),",
        ),
        Patch(
            "datamodule/data_module.py",
            "        num_workers=10,\n",
            f"        num_workers={config.num_workers},",
            "dataloader workers",
            pattern=r"        num_workers=\d+,",
        ),
        Patch(
            "cosine.py",
            "super().__init__(optimizer, last_epoch=last_epoch, verbose=verbose)",
            "super().__init__(optimizer, last_epoch=last_epoch)",
            "drop removed verbose kwarg for torch>=2.6",
        ),
    ]
    if config.log_mps_memory:
        patches.append(_MPS_METRICS_PATCH)
    if config.single_process:
        patches.append(_ALL_GATHER_PATCH)
    if config.video_decoder == "torchcodec":
        patches.append(_TORCHCODEC_PATCH)
    if config.qat_schedule != "none":
        patches.append(_qat_patch(config))
    return patches


def _qat_patch(config: TrainConfig) -> Patch:
    """Inject weight-only fake quantization into the clone's ``lightning.py``.

    The QAT runtime is copied next to the clone as ``qat_runtime.py`` by the
    kernel (see ``prepare_qat``); this patch only adds the import and the
    on-epoch-start hook that enables fake quantization once the QAT phase
    starts. The schedule is config-driven: ``qat_schedule`` = "none" disables
    it, "final-fraction" enables it for the last ``qat_fraction`` of epochs.
    """
    anchor = "    def on_test_epoch_start(self):\n"
    hook = (
        "    def on_train_epoch_start(self):\n"
        "        # QAT phase: enable weight-only fake quantization once the\n"
        "        # schedule says so; no-op when qat_schedule is \"none\".\n"
        "        if not getattr(self, \"_qat_applied\", False):\n"
        "            try:\n"
        "                import qat_runtime\n"
        "                if qat_runtime.qat_active(\n"
        f"                    self.current_epoch, qat_runtime.qat_start_epoch(\n"
        f"                        self.args.max_epochs, {config.qat_fraction},\n"
        "                    ),\n"
        "                ):\n"
        "                    wrapped = qat_runtime.apply_qat(\n"
        f"                        self.model, bits={config.qat_bits},\n"
        f"                        include_decoder={config.qat_include_decoder},\n"
        "                    )\n"
        "                    self._qat_applied = True\n"
        "                    print(\"QAT: wrapped\", len(wrapped), \"modules\")\n"
        "            except Exception as exc:\n"
        "                print(\"QAT skipped:\", exc)\n"
        "\n"
    ) + anchor
    return Patch("lightning.py", anchor, hook, "QAT weight-only fake quantization")


def prepare_qat(fork: Path, runtime_path: Path | None = None) -> bool:
    """Copy the QAT runtime next to the clone; returns True when it exists.

    The kernel runs this before ``apply_patches`` so the runtime is available
    when ``lightning.py`` imports it. ``runtime_path`` defaults to the
    driver's own ``qat.py``.
    """
    src = runtime_path or _qat_runtime_path()
    if not src.is_file():
        return False
    dest = Path(fork) / QAT_RUNTIME_NAME
    dest.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    return True


def patch_names(config: TrainConfig) -> list[str]:
    return [patch.name for patch in build_patches(config)]


def apply_patches(fork: Path, config: TrainConfig) -> list[str]:
    """Apply ``build_patches(config)`` to the writable clone; fail loudly on drift."""
    applied: list[str] = []
    if config.qat_schedule != "none":
        # The clone's lightning.py imports qat_runtime at epoch start; copy it
        # before the first patch runs so a missing runtime fails here, loudly,
        # instead of being swallowed by the runtime's try/except.
        if not prepare_qat(fork):
            raise SystemExit(
                "qat_schedule is enabled but ops/vsr_train/qat.py is missing; "
                "the QAT runtime must be shipped with the driver"
            )
        applied.append("QAT runtime copied to the clone")
    if config.objective == "ssl-raven":
        if not prepare_ssl(fork):
            raise SystemExit("objective is ssl-raven but ops/vsr_train/ssl_raven.py is missing")
        applied.append("SSL runtime copied to the clone")
    for patch in build_patches(config):
        path = Path(fork) / patch.rel
        text = path.read_text(encoding="utf-8")
        if patch.pattern is not None:
            if not re.search(patch.pattern, text):
                raise SystemExit(
                    f"patch {patch.name!r} found no match for {patch.rel} at pin {AUTO_AVSR_PIN}"
                )
            rendered = re.sub(patch.pattern, lambda _m: patch.new, text, count=1)
            if rendered != text:
                path.write_text(rendered, encoding="utf-8")
                applied.append(patch.name)
            continue
        if patch.new:
            if patch.new in text:
                continue  # already rendered (idempotent re-runs)
        elif patch.old not in text:
            continue  # pure deletion already applied
        if patch.old not in text:
            raise SystemExit(f"patch {patch.name!r} did not match {patch.rel} at pin {AUTO_AVSR_PIN}")
        path.write_text(text.replace(patch.old, patch.new, 1), encoding="utf-8")
        applied.append(patch.name)
    return applied


def build_argv(config: TrainConfig, python: str) -> list[str]:
    """``train.py`` CLI args; argv[1] is ``train.py`` and argv[2:] are the flags."""
    val_file = config.val_file or config.train_file
    test_file = config.test_file or val_file
    argv = [
        python,
        "train.py",
        "--exp-dir",
        str(config.exp_dir),
        "--exp-name",
        config.exp_name,
        "--modality",
        config.modality,
        "--root-dir",
        str(config.root_dir),
        "--train-file",
        config.train_file,
        "--val-file",
        val_file,
        "--test-file",
        test_file,
        "--num-nodes",
        str(config.num_nodes),
        "--gpus",
        str(config.devices),
        "--max-epochs",
        str(config.max_epochs),
        "--warmup-epochs",
        str(config.warmup_epochs),
        "--max-frames",
        str(config.max_frames),
        "--train-num-buckets",
        str(config.train_num_buckets),
        "--lr",
        str(config.lr),
    ]
    if config.pretrained_encoder_path is not None:
        argv += ["--pretrained-model-path", str(config.pretrained_encoder_path), "--transfer-encoder"]
    if config.ckpt_path is not None:
        argv += ["--ckpt-path", str(config.ckpt_path)]
    return argv


def smoke_config(config: TrainConfig, train_batches: int = 4, val_batches: int = 2) -> TrainConfig:
    """Cheap venue smoke: one epoch, a few batches, separate exp name and top-k."""
    return replace(
        config,
        max_epochs=1,
        warmup_epochs=0,
        limit_train_batches=train_batches,
        limit_val_batches=val_batches,
        save_top_k=1,
        exp_name=f"{config.exp_name}-smoke",
    )


def run(
    config: TrainConfig,
    fork: Path,
    python: str | None = None,
    log_path: Path | None = None,
) -> int:
    """Run patched ``train.py`` with stdout/stderr teed to ``log_path``."""
    python = python or sys.executable
    argv = build_argv(config, python)
    cmd = [python, str(Path(fork) / "train.py"), *argv[2:]]
    env = os.environ.copy()
    env.update(config.env)
    env.update(ssl_env(config))
    log_path = Path(log_path) if log_path else Path(f"{config.exp_name}.train.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("TRAIN-CMD " + json.dumps(cmd), flush=True)
    t0 = time.time()
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=Path(fork),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            log.flush()
            sys.stdout.write(line)
            sys.stdout.flush()
        rc = proc.wait()
    print(
        "TRAIN-DONE "
        + json.dumps({"returncode": rc, "wall_s": round(time.time() - t0, 1), "log": str(log_path)}),
        flush=True,
    )
    return rc


_ENV_PROBE = """
import json, sys
out = {"python": sys.version.split()[0]}
try:
    import torch
    out["torch"] = torch.__version__
    out["torch_cuda"] = torch.version.cuda
    out["cuda_available"] = bool(torch.cuda.is_available())
    if out["cuda_available"]:
        out["cuda_capability"] = list(torch.cuda.get_device_capability(0))
except Exception as exc:
    out["torch_error"] = str(exc)
try:
    import pytorch_lightning as pl
    out["pytorch_lightning"] = pl.__version__
except Exception as exc:
    out["pl_error"] = str(exc)
print("__ENV__" + json.dumps(out))
"""


def probe_env(python: str) -> dict:
    """Version/capability snapshot of the training interpreter (versions unpinned)."""
    try:
        result = subprocess.run(
            [python, "-c", _ENV_PROBE],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": str(exc)}
    for line in result.stdout.splitlines():
        if line.startswith("__ENV__"):
            return json.loads(line[len("__ENV__"):])
    return {"error": "probe produced no report", "stderr": result.stderr[-500:]}
