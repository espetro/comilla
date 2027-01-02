"""QAT runtime and driver integration: fake-quant numerics + schedule + patches.

No network, no real clone, no torch for the driver-level tests. The numerics
tests need torch; they skip when torch is absent so the suite stays runnable
on a torch-free machine.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ops.vsr_train import driver, qat

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # pragma: no cover - torch-free machines
    HAVE_TORCH = False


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


class TestSchedule(unittest.TestCase):
    """The QAT phase starts in the last fraction of the schedule, never at 0."""

    def test_start_epoch_is_the_last_fraction(self):
        self.assertEqual(qat.qat_start_epoch(4, 0.25), 3)
        self.assertEqual(qat.qat_start_epoch(8, 0.25), 6)
        self.assertEqual(qat.qat_start_epoch(10, 0.2), 8)

    def test_zero_fraction_never_activates(self):
        self.assertEqual(qat.qat_start_epoch(5, 0.0), 5)
        self.assertFalse(qat.qat_active(4, qat.qat_start_epoch(5, 0.0)))

    def test_one_fraction_activates_immediately(self):
        self.assertEqual(qat.qat_start_epoch(5, 1.0), 0)
        self.assertTrue(qat.qat_active(0, 0))

    def test_min_epochs_keeps_full_precision_epochs(self):
        # A 2-epoch run with a 25% fraction would start QAT at epoch 2
        # (which never runs), so the schedule clamps to epoch 1.
        self.assertEqual(qat.qat_start_epoch(2, 0.25, min_epochs=1), 1)

    def test_active_is_a_prefix_of_epochs(self):
        start = qat.qat_start_epoch(6, 0.5)
        self.assertFalse(qat.qat_active(start - 1, start))
        self.assertTrue(qat.qat_active(start, start))


class TestSuffixMatching(unittest.TestCase):
    def test_encoder_suffixes_match_the_expected_paths(self):
        matched = [
            path
            for path in (
                "proj_encoder",
                "encoder.encoders.0.self_attn.linear_q",
                "encoder.encoders.0.feed_forward.w_1",
                "encoder.encoders.0.feed_forward_macaron.w_2",
                "encoder.encoders.0.conv_module.pointwise_cov1",
                "ctc.ctc_lo",
            )
            if qat.match_suffixes(path, qat.ENCODER_QUANTIZABLE_SUFFIXES)
        ]
        self.assertEqual(len(matched), 6)

    def test_encoder_suffixes_do_not_match_the_decoder(self):
        # The decoder ships in FP32; an unanchored suffix would match it.
        for path in (
            "decoder.decoders.0.self_attn.linear_q",
            "decoder.decoders.0.feed_forward.w_1",
            "decoder.output_layer",
        ):
            self.assertFalse(
                qat.match_suffixes(path, qat.ENCODER_QUANTIZABLE_SUFFIXES),
                path,
            )

    def test_non_quantizable_paths_are_rejected(self):
        for path in (
            "encoder.encoders.0.conv_module.depthwise_conv",
            "encoder.encoders.0.norm",
            "encoder.encoders.0.self_attn.linear_out.weight",
            "frontend.frontend3D.0.conv.weight",
        ):
            self.assertFalse(
                qat.match_suffixes(path, qat.ENCODER_QUANTIZABLE_SUFFIXES),
                path,
            )


class TestDriverConfig(unittest.TestCase):
    def test_qat_defaults_are_off(self):
        config = driver.TrainConfig()
        self.assertEqual(config.qat_schedule, "none")
        self.assertEqual(config.qat_fraction, 0.25)
        self.assertEqual(config.qat_bits, 8)
        self.assertFalse(config.qat_include_decoder)
        self.assertNotIn("QAT weight-only fake quantization", driver.patch_names(config))

    def test_invalid_qat_values_are_refused(self):
        with self.assertRaises(ValueError):
            driver.TrainConfig(qat_schedule="always")
        with self.assertRaises(ValueError):
            driver.TrainConfig(qat_fraction=1.5)
        with self.assertRaises(ValueError):
            driver.TrainConfig(qat_bits=6)

    def test_qat_schedule_adds_the_patch(self):
        config = driver.TrainConfig(qat_schedule="final-fraction", qat_fraction=0.25)
        self.assertIn("QAT weight-only fake quantization", driver.patch_names(config))


class TestDriverPatch(unittest.TestCase):
    def test_patch_writes_the_epoch_hook_and_the_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            fork = _write_fork(Path(tmp))
            config = driver.TrainConfig(
                qat_schedule="final-fraction", qat_fraction=0.25, qat_bits=8
            )
            applied = driver.apply_patches(fork, config)
            self.assertIn("QAT weight-only fake quantization", applied)
            text = (fork / "lightning.py").read_text(encoding="utf-8")
            self.assertIn("def on_train_epoch_start(self):", text)
            self.assertIn("import qat_runtime", text)
            self.assertIn("qat_runtime.apply_qat(", text)
            self.assertIn("bits=8", text)
            self.assertTrue((fork / "qat_runtime.py").is_file())

    def test_patch_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            fork = _write_fork(Path(tmp))
            config = driver.TrainConfig(qat_schedule="final-fraction")
            driver.apply_patches(fork, config)
            before = (fork / "lightning.py").read_text(encoding="utf-8")
            driver.apply_patches(fork, config)
            after = (fork / "lightning.py").read_text(encoding="utf-8")
            self.assertEqual(before, after)

    def test_patched_clone_parses(self):
        import ast

        with tempfile.TemporaryDirectory() as tmp:
            fork = _write_fork(Path(tmp))
            config = driver.TrainConfig(qat_schedule="final-fraction")
            driver.apply_patches(fork, config)
            ast.parse((fork / "lightning.py").read_text(encoding="utf-8"))
            ast.parse((fork / "qat_runtime.py").read_text(encoding="utf-8"))


@unittest.skipUnless(HAVE_TORCH, "torch is not installed")
class TestFakeQuantNumerics(unittest.TestCase):
    """The fake quantizer must match what ORT dynamic int8 stores."""

    def test_values_land_on_the_int8_grid(self):
        weight = torch.randn(8, 16) * 3.0
        quantized = qat.fake_quantize_per_channel_symmetric(weight, bits=8)
        qmax = 127
        scale = weight.abs().amax(dim=1, keepdim=True) / qmax
        levels = quantized / scale
        for level in levels.flatten():
            self.assertAlmostEqual(float(level), round(float(level)), places=4)
            self.assertLessEqual(abs(float(level)), qmax + 1e-4)

    def test_scale_is_per_output_channel(self):
        # Row 0 is tiny, row 1 is large: a per-tensor scale would crush row 0.
        weight = torch.zeros(2, 4)
        weight[0] = torch.tensor([0.01, -0.02, 0.03, -0.01])
        weight[1] = torch.tensor([10.0, -8.0, 6.0, -12.0])
        quantized = qat.fake_quantize_per_channel_symmetric(weight, bits=8)
        row0_error = float((quantized[0] - weight[0]).abs().max())
        row1_error = float((quantized[1] - weight[1]).abs().max())
        # Per-channel: the small row is resolved to ~half a step of its own
        # scale (0.03/127), not to a step of the whole-tensor scale (12/127).
        self.assertLess(row0_error, 0.03 / 127 * 0.6)
        self.assertLess(row1_error, 12.0 / 127 * 0.6)
        # A per-tensor scale would give the small row an error of ~0.09.
        self.assertLess(row0_error, 0.001)

    def test_straight_through_gradient_reaches_the_master_weight(self):
        weight = torch.randn(4, 6, requires_grad=True)
        quantized = qat.fake_quantize_per_channel_symmetric(weight, bits=8)
        quantized.sum().backward()
        self.assertIsNotNone(weight.grad)
        self.assertTrue(torch.all(torch.isfinite(weight.grad)))
        self.assertGreater(float(weight.grad.abs().sum()), 0.0)

    def test_four_bits_coarser_than_eight(self):
        weight = torch.randn(8, 16)
        eight = qat.fake_quantize_per_channel_symmetric(weight, bits=8)
        four = qat.fake_quantize_per_channel_symmetric(weight, bits=4)
        err8 = float((eight - weight).abs().max())
        err4 = float((four - weight).abs().max())
        self.assertGreater(err4, err8)


@unittest.skipUnless(HAVE_TORCH, "torch is not installed")
class TestApplyQAT(unittest.TestCase):
    def _model(self):
        # Mirrors the real pinned E2E naming: encoder blocks live under
        # ``encoder.encoders.N``, so the suffix list is exercised as it will
        # run against the real network.
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = torch.nn.Module()
                self.self_attn.linear_q = torch.nn.Linear(8, 8)
                self.self_attn.linear_out = torch.nn.Linear(8, 8)
                self.feed_forward = torch.nn.Module()
                self.feed_forward.w_1 = torch.nn.Linear(8, 16)
                self.feed_forward.w_2 = torch.nn.Linear(16, 8)
                self.conv_module = torch.nn.Module()
                self.conv_module.depthwise_conv = torch.nn.Conv1d(8, 8, 3, padding=1)
                self.conv_module.pointwise_cov1 = torch.nn.Conv1d(8, 16, 1)

        class Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoders = torch.nn.ModuleList([Block() for _ in range(2)])

        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj_encoder = torch.nn.Linear(512, 768)
                self.encoder = Encoder()
                self.ctc = torch.nn.Module()
                self.ctc.ctc_lo = torch.nn.Linear(768, 244)

        return Net()

    def test_only_the_quantizable_modules_are_wrapped(self):
        model = self._model()
        wrapped = set(qat.apply_qat(model, bits=8))
        expected = {
            "proj_encoder",
            "encoder.encoders.0.self_attn.linear_q",
            "encoder.encoders.0.self_attn.linear_out",
            "encoder.encoders.1.self_attn.linear_q",
            "encoder.encoders.0.feed_forward.w_1",
            "encoder.encoders.0.feed_forward.w_2",
            "encoder.encoders.0.conv_module.pointwise_cov1",
            "ctc.ctc_lo",
        }
        self.assertTrue(expected.issubset(wrapped), expected - wrapped)
        self.assertNotIn("encoder.encoders.0.conv_module.depthwise_conv", wrapped)
        self.assertNotIn("encoder.encoders.0.feed_forward.w_1.weight", wrapped)
    def test_state_dict_keys_are_unchanged(self):
        model = self._model()
        before = set(model.state_dict().keys())
        qat.apply_qat(model, bits=8)
        after = set(model.state_dict().keys())
        self.assertEqual(before, after)

    def test_remove_qat_restores_the_model(self):
        model = self._model()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        qat.apply_qat(model, bits=8)
        qat.remove_qat(model)
        after = model.state_dict()
        self.assertEqual(set(before), set(after))
        for key, value in before.items():
            self.assertTrue(torch.allclose(value, after[key]), key)

    def test_wrapped_forward_runs_and_matches_the_fp32_shape(self):
        model = self._model()
        x = torch.randn(2, 512)
        fp32 = model.proj_encoder(x)
        qat.apply_qat(model, bits=8)
        quantized = model.proj_encoder(x)
        self.assertEqual(fp32.shape, quantized.shape)
        self.assertTrue(torch.allclose(fp32, quantized, atol=1e-2))


if __name__ == "__main__":
    unittest.main()
