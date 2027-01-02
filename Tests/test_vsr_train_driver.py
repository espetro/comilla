"""Unified auto_avsr train driver: TrainConfig -> patches + argv.

Builds a synthetic fork containing every patch target and checks that the T4
(Kaggle) and MPS (local) configs render different values from the same engine.
No network, no real clone, no torch.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ops.vsr_train import driver


def _write_fork(root: Path) -> Path:
    fork = root / "auto_avsr"
    (fork / "datamodule").mkdir(parents=True)
    (fork / "train.py").write_text(
        "import os\n"
        "from datamodule.data_module import DataModule\n"
        "from pytorch_lightning.loggers import WandbLogger\n"
        "def get_trainer(args):\n"
        "    return Trainer(\n"
        "        sync_batchnorm=True,\n"
        "        default_root_dir=args.exp_dir,\n"
        "        max_epochs=args.max_epochs,\n"
        "        num_nodes=args.num_nodes,\n"
        "        devices=args.gpus,\n"
        '        accelerator="gpu",\n'
        "        strategy=DDPStrategy(find_unused_parameters=False),\n"
        "        callbacks=[],\n"
        '        logger=WandbLogger(name=args.exp_name, project="auto_avsr_lipreader", group=args.group_name),\n'
        "        gradient_clip_val=10.0,\n"
        "    )\n"
        "def get_lightning_module(args):\n"
        "    from lightning import ModelModule\n"
        "    return ModelModule(args)\n"
        "def cli_main():\n"
        "    checkpoint = ModelCheckpoint(\n"
        "        save_last=True,\n"
        "        save_top_k=10,\n"
        "    )\n"
        '    args.slurm_job_id = os.environ["SLURM_JOB_ID"]\n'
        "    trainer.fit(model=modelmodule, datamodule=datamodule, ckpt_path=args.ckpt_path)\n"
        "    ensemble(args)\n",
        encoding="utf-8",
    )
    (fork / "cosine.py").write_text(
        "class WarmupCosineScheduler:\n"
        "    def __init__(self, optimizer, verbose=False):\n"
        "        super().__init__(optimizer, last_epoch=last_epoch, verbose=verbose)\n",
        encoding="utf-8",
    )
    (fork / "datamodule" / "data_module.py").write_text(
        "class DataModule:\n"
        "    def __init__(\n"
        "        self,\n"
        "        num_workers=10,\n"
        "    ):\n"
        "        pass\n",
        encoding="utf-8",
    )
    (fork / "lightning.py").write_text(
        "class ModelModule:\n"
        "    def training_step(self, batch, batch_idx):\n"
        "        batch_size = batch[\"inputs\"].size(0)\n"
        "        batch_sizes = self.all_gather(batch_size)\n"
        "        loss *= batch_sizes.size(0) / batch_sizes.sum()  # world size / batch size\n"
        "        return loss\n"
        "    def on_test_epoch_start(self):\n"
        "        pass\n",
        encoding="utf-8",
    )
    (fork / "datamodule" / "av_dataset.py").write_text(
        "import os\n"
        "import torchaudio\n"
        "import torchvision\n\n\n"
        "def load_video(path):\n"
        '    vid = torchvision.io.read_video(path, pts_unit="sec", output_format="THWC")[0]\n'
        "    vid = vid.permute((0, 3, 1, 2))\n"
        "    return vid\n\n\n"
        "def load_audio(path):\n"
        '    waveform, sample_rate = torchaudio.load(path[:-4] + ".wav", normalize=True)\n'
        "    return waveform.transpose(1, 0)\n",
        encoding="utf-8",
    )
    return fork


def _t4_config(tmp: Path) -> driver.TrainConfig:
    return driver.TrainConfig(
        accelerator="gpu",
        precision="16-mixed",
        strategy="ddp",
        num_workers=2,
        devices=1,
        max_epochs=1,
        warmup_epochs=0,
        max_frames=400,
        exp_name="vsr-pilot",
        exp_dir=tmp / "exp",
        root_dir=tmp / "data",
        train_file="comilla_train_transcript_lengths_seg16s.csv",
        val_file="comilla_val_transcript_lengths_seg16s.csv",
        test_file="comilla_test_transcript_lengths_seg16s.csv",
        logger="none",
        sync_batchnorm=True,
        env={"SLURM_JOB_ID": "0"},
    )


def _mps_config(tmp: Path) -> driver.TrainConfig:
    return driver.TrainConfig(
        accelerator="mps",
        precision="bf16-mixed",
        strategy="auto",
        num_workers=0,
        devices=1,
        max_epochs=3,
        warmup_epochs=1,
        max_frames=400,
        save_top_k=1,
        exp_name="vsr-mps-pilot",
        exp_dir=tmp / "exp",
        root_dir=tmp / "data",
        train_file="comilla_train_transcript_lengths_seg16s.csv",
        val_file="comilla_val_transcript_lengths_seg16s.csv",
        test_file="comilla_test_transcript_lengths_seg16s.csv",
        logger="csv",
        sync_batchnorm=False,
        log_every_n_steps=1,
        log_mps_memory=True,
        single_process=True,
        video_decoder="torchcodec",
        env={"PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.0"},
    )


class DriverPatchTests(unittest.TestCase):
    def test_t4_config_renders_gpu_ddp_fp16(self):
        with tempfile.TemporaryDirectory() as tmp:
            fork = _write_fork(Path(tmp))
            applied = driver.apply_patches(fork, _t4_config(Path(tmp)))
            self.assertIn("devices/accelerator/strategy for gpu", applied)
            text = (fork / "train.py").read_text()
            ast.parse(text)
            self.assertIn('accelerator="gpu"', text)
            self.assertIn('precision="16-mixed"', text)
            self.assertIn("strategy=DDPStrategy(find_unused_parameters=False)", text)
            self.assertIn("logger=False", text)
            self.assertIn("sync_batchnorm=True", text)
            self.assertNotIn("WandbLogger", text)
            self.assertNotIn("CSVLogger", text)
            self.assertNotIn("limit_train_batches", text)
            self.assertIn("ensemble skipped", text)
            self.assertIn('os.environ.get("SLURM_JOB_ID", "0")', text)
            data_module = (fork / "datamodule" / "data_module.py").read_text()
            self.assertIn("num_workers=2,", data_module)
            cosine = (fork / "cosine.py").read_text()
            self.assertNotIn("verbose=verbose", cosine)
            # venue-only patches stay off for T4
            self.assertNotIn("mps_driver_gb", (fork / "lightning.py").read_text())
            self.assertIn("read_video", (fork / "datamodule" / "av_dataset.py").read_text())

    def test_mps_config_renders_mps_auto_bf16_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            fork = _write_fork(Path(tmp))
            applied = driver.apply_patches(fork, _mps_config(Path(tmp)))
            self.assertIn("per-step MPS memory metrics", applied)
            self.assertIn("all_gather is 0-dim on a single device", applied)
            self.assertIn("torchvision read_video removed; decode via torchcodec", applied)
            self.assertIn("canonical FLAC audio with legacy wav fallback", applied)
            text = (fork / "train.py").read_text()
            ast.parse(text)
            self.assertIn('accelerator="mps"', text)
            self.assertIn('precision="bf16-mixed"', text)
            self.assertIn('strategy="auto"', text)
            self.assertIn("log_every_n_steps=1", text)
            self.assertIn("logger=CSVLogger", text)
            self.assertIn("sync_batchnorm=False", text)
            self.assertIn("save_top_k=1,", text)
            self.assertNotIn("WandbLogger", text)
            self.assertIn("from pytorch_lightning.loggers import CSVLogger", text)
            data_module = (fork / "datamodule" / "data_module.py").read_text()
            self.assertIn("num_workers=0,", data_module)
            lightning = (fork / "lightning.py").read_text()
            self.assertIn("mps_driver_gb", lightning)
            self.assertIn("batch_sizes.dim() > 0", lightning)
            av = (fork / "datamodule" / "av_dataset.py").read_text()
            self.assertIn("VideoDecoder", av)
            self.assertNotIn("torchvision.io.read_video(", av)

    def test_fp32_precision_omits_the_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            fork = _write_fork(Path(tmp))
            config = _mps_config(Path(tmp))
            config.precision = None
            driver.apply_patches(fork, config)
            text = (fork / "train.py").read_text()
            ast.parse(text)
            self.assertNotIn("precision=", text)

    def test_precision_reapplies_without_resetting_the_clone(self):
        with tempfile.TemporaryDirectory() as tmp:
            fork = _write_fork(Path(tmp))
            config = _mps_config(Path(tmp))
            driver.apply_patches(fork, config)
            config.precision = "16-mixed"
            driver.apply_patches(fork, config)
            text = (fork / "train.py").read_text()
            ast.parse(text)
            self.assertIn('precision="16-mixed"', text)
            self.assertNotIn('precision="bf16-mixed"', text)
            self.assertEqual(text.count("precision="), 1)
            config.precision = None
            driver.apply_patches(fork, config)
            text = (fork / "train.py").read_text()
            ast.parse(text)
            self.assertNotIn("precision=", text)

    def test_patches_fail_loudly_on_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            fork = _write_fork(Path(tmp))
            (fork / "train.py").write_text("# nothing to patch\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                driver.apply_patches(fork, _t4_config(Path(tmp)))

    def test_reapply_smoke_then_full_rewrites_trainer_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            fork = _write_fork(Path(tmp))
            config = _t4_config(Path(tmp))
            driver.apply_patches(fork, config)
            smoke = driver.smoke_config(config)
            driver.apply_patches(fork, smoke)
            text = (fork / "train.py").read_text()
            ast.parse(text)
            self.assertIn("limit_train_batches=4", text)
            self.assertIn("limit_val_batches=2", text)
            self.assertIn("save_top_k=1,", text)
            self.assertIn("vsr-pilot-smoke", driver.build_argv(smoke, "python"))
            driver.apply_patches(fork, config)
            text = (fork / "train.py").read_text()
            ast.parse(text)
            self.assertNotIn("limit_train_batches", text)
            self.assertNotIn("limit_val_batches", text)
            self.assertIn("save_top_k=10,", text)

    def test_save_last_defaults_to_true_and_can_be_dropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            fork = _write_fork(Path(tmp))
            config = _t4_config(Path(tmp))
            driver.apply_patches(fork, config)
            text = (fork / "train.py").read_text()
            self.assertIn("save_last=True,", text)
            config.save_last = False
            driver.apply_patches(fork, config)
            text = (fork / "train.py").read_text()
            ast.parse(text)
            self.assertIn("save_last=False,", text)
            # re-enabling rewrites the line instead of appending a second one
            config.save_last = True
            driver.apply_patches(fork, config)
            text = (fork / "train.py").read_text()
            ast.parse(text)
            self.assertIn("save_last=True,", text)
            self.assertEqual(text.count("save_last="), 1)


class DriverArgvTests(unittest.TestCase):
    def test_t4_argv_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = driver.build_argv(_t4_config(Path(tmp)), "python3")
            self.assertEqual(argv[1], "train.py")
            joined = " ".join(argv)
            for flag in (
                "--exp-dir", "--exp-name vsr-pilot", "--modality video",
                "--num-nodes 1", "--gpus 1", "--max-epochs 1",
                "--warmup-epochs 0", "--max-frames 400",
                "--train-num-buckets 8", "--lr 0.0002",
                "--train-file comilla_train_transcript_lengths_seg16s.csv",
            ):
                self.assertIn(flag, joined)
            self.assertNotIn("--pretrained-model-path", joined)

    def test_mps_argv_carries_its_own_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = driver.build_argv(_mps_config(Path(tmp)), "python3")
            self.assertEqual(argv[argv.index("--exp-name") + 1], "vsr-mps-pilot")
            self.assertEqual(argv[argv.index("--max-epochs") + 1], "3")
            self.assertEqual(argv[argv.index("--warmup-epochs") + 1], "1")
            self.assertEqual(argv[argv.index("--lr") + 1], "0.0002")

    def test_val_test_fall_back_to_train(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = _t4_config(Path(tmp))
            config.val_file = None
            config.test_file = None
            argv = driver.build_argv(config, "python3")
            self.assertEqual(argv[argv.index("--val-file") + 1], config.train_file)
            self.assertEqual(argv[argv.index("--test-file") + 1], config.train_file)


class DriverEnvTests(unittest.TestCase):
    def test_ssl_objective_swaps_modules_and_reverts(self):
        with tempfile.TemporaryDirectory() as tmp:
            fork = _write_fork(Path(tmp))
            ssl = driver.TrainConfig(objective="ssl-raven", ssl_mask_prob=0.3)
            driver.apply_patches(fork, ssl)
            text = (fork / "train.py").read_text(encoding="utf-8")
            ast.parse(text)
            self.assertIn("from ssl_runtime import SSLDataModule as DataModule\n", text)
            self.assertIn("    from ssl_runtime import SSLModule as ModelModule\n", text)
            ast.parse((fork / driver.SSL_RUNTIME_NAME).read_text(encoding="utf-8"))
            self.assertEqual(json.loads(driver.ssl_env(ssl)[driver.SSL_CONFIG_ENV])["mask_prob"], 0.3)

            driver.apply_patches(fork, driver.TrainConfig())
            text = (fork / "train.py").read_text(encoding="utf-8")
            self.assertIn("from datamodule.data_module import DataModule\n", text)
            self.assertIn("    from lightning import ModelModule\n", text)
            self.assertNotIn("ssl_runtime", text)
            self.assertEqual(driver.ssl_env(driver.TrainConfig()), {})

    def test_ssl_accumulation_renders_and_reverts(self):
        with tempfile.TemporaryDirectory() as tmp:
            fork = _write_fork(Path(tmp))
            ssl = driver.TrainConfig(objective="ssl-raven", ssl_accumulate=4)
            driver.apply_patches(fork, ssl)
            text = (fork / "train.py").read_text(encoding="utf-8")
            self.assertIn("accumulate_grad_batches=4,", text)
            env = json.loads(driver.ssl_env(ssl)[driver.SSL_CONFIG_ENV])
            self.assertEqual((env["accumulate"], env["target_norm"]), (4, "instance"))

            driver.apply_patches(fork, driver.TrainConfig())
            self.assertNotIn("accumulate_grad_batches", (fork / "train.py").read_text(encoding="utf-8"))

    def test_ssl_config_is_validated(self):
        for bad in ({"objective": "mae"},
                    {"objective": "ssl-raven", "ssl_target_norm": "layer"},
                    {"objective": "ssl-raven", "ssl_accumulate": 0},
                    {"objective": "ssl-raven", "ssl_mask_prob": 0.0},
                    {"objective": "ssl-raven", "qat_schedule": "final-fraction"}):
            with self.assertRaises(ValueError, msg=bad):
                driver.TrainConfig(**bad)

    def test_probe_env_returns_versions_or_errors(self):
        report = driver.probe_env(sys.executable)
        self.assertIn("python", report)
        # torch may be absent in the test env; either a version or an error key.
        self.assertTrue("torch" in report or "torch_error" in report or "error" in report)


class PretrainHandoffTest(unittest.TestCase):
    def test_encoder_init_and_time_cap(self):
        config = driver.TrainConfig(pretrained_encoder_path=Path("/x/ssl_encoder.pth"), max_time_minutes=130)
        argv = driver.build_argv(config, "python3")
        self.assertEqual(argv[-3:], ["--pretrained-model-path", "/x/ssl_encoder.pth", "--transfer-encoder"])
        self.assertNotIn("--transfer-encoder", driver.build_argv(driver.TrainConfig(), "python3"))
        with tempfile.TemporaryDirectory() as tmp:
            fork = _write_fork(Path(tmp))
            driver.apply_patches(fork, config)
            self.assertIn('max_time={"minutes": 130},', (fork / "train.py").read_text())
            driver.apply_patches(fork, driver.TrainConfig())
            self.assertNotIn("max_time", (fork / "train.py").read_text())


if __name__ == "__main__":
    unittest.main()
