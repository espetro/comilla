"""M3.4a training-ops plumbing: dry-run, GPU assert, dtype, kernels, CPU smoke.

No network, no Kaggle push, no HF Jobs submit. Torch is not required.
"""

from __future__ import annotations

import ast
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.crops import inspect_root, write_smoke_dataset
from training.dtypesel import select_dtype
from training.checkpoint import latest_checkpoint, load_checkpoint, save_checkpoint


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DTypeTests(unittest.TestCase):
    def test_bf16_on_ampere_and_newer(self):
        for cc in ((8, 0), (8, 6), (9, 0), (10, 0)):
            choice = select_dtype(cc)
            self.assertEqual(choice.name, "bf16", cc)
            self.assertFalse(choice.use_grad_scaler, cc)

    def test_fp16_with_scaler_on_turing_t4(self):
        choice = select_dtype((7, 5))
        self.assertEqual(choice.name, "fp16")
        self.assertTrue(choice.use_grad_scaler)
        self.assertIn("Turing", choice.reason)

    def test_fp16_with_scaler_on_older(self):
        choice = select_dtype((6, 1))
        self.assertEqual(choice.name, "fp16")
        self.assertTrue(choice.use_grad_scaler)

    def test_cpu_is_fp32_no_scaler(self):
        choice = select_dtype(None)
        self.assertEqual(choice.name, "fp32")
        self.assertFalse(choice.use_grad_scaler)

    def test_rejects_invalid_capability(self):
        with self.assertRaises(ValueError):
            select_dtype((-1, 0))

    def test_pilot_source_never_calls_is_bf16_supported(self):
        source = (ROOT / "training" / "pilot.py").read_text()
        self.assertNotIn("is_bf16_supported", source)
        self.assertIn("get_device_capability", source)


class CropContractTests(unittest.TestCase):
    def test_smoke_dataset_matches_auto_avsr_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            contract = write_smoke_dataset(tmp, n_clips=3)
            self.assertTrue(contract.ok)
            self.assertEqual(len(contract.records), 3)
            self.assertTrue(contract.label_path.is_file())
            line = contract.label_path.read_text().splitlines()[0]
            dataset, rel_path, length, tokens = line.split(",", 3)
            self.assertEqual(dataset, "comilla")
            self.assertTrue(rel_path.startswith("comilla_video_seg16s/"))
            self.assertTrue(int(length) > 0)
            self.assertTrue(all(part.isdigit() for part in tokens.split()))
            again = inspect_root(tmp)
            self.assertTrue(again.ok)

    def test_missing_root_is_not_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            contract = inspect_root(tmp)
            self.assertFalse(contract.ok)
            self.assertTrue(contract.missing)


class CheckpointTests(unittest.TestCase):
    def test_atomic_write_roundtrip_and_prune(self):
        with tempfile.TemporaryDirectory() as tmp:
            for step in (25, 50, 75):
                save_checkpoint(
                    tmp,
                    step,
                    {
                        "step": step,
                        "model": {"w": [step]},
                        "optimizer": {"opt_m": [0.0]},
                        "sampler": {"index": step},
                        "config_hash": "abc",
                        "git_revision": "test",
                    },
                    keep=2,
                )
            remaining = sorted(p.name for p in Path(tmp).glob("ckpt_step_*.pkl"))
            self.assertEqual(remaining, ["ckpt_step_00000050.pkl", "ckpt_step_00000075.pkl"])
            latest = latest_checkpoint(tmp)
            loaded = load_checkpoint(latest)
            self.assertEqual(loaded["step"], 75)
            self.assertFalse(list(Path(tmp).glob("*.tmp")))

    def test_stray_tmp_is_never_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            stale = Path(tmp) / ".ckpt_step_00000010.pkl.9999.tmp"
            stale.write_bytes(b"garbage")
            path, _ = save_checkpoint(
                tmp,
                10,
                {
                    "step": 10,
                    "model": {},
                    "optimizer": {},
                    "sampler": {"index": 0},
                    "config_hash": "x",
                },
            )
            self.assertEqual(latest_checkpoint(tmp), path)
            self.assertFalse(latest_checkpoint(tmp).name.endswith(".tmp"))


class SubmitTests(unittest.TestCase):
    def test_dry_run_prints_command_cost_and_artifact_dir(self):
        submit = _load(ROOT / "ops" / "hf_jobs" / "submit.py", "comilla_hf_submit")
        buffer = io.StringIO()
        with mock.patch("sys.stdout", buffer):
            code = submit.main(["--tier", "t4-small", "--timeout-minutes", "30"])
        self.assertEqual(code, 0)
        text = buffer.getvalue()
        self.assertIn("cost ceiling: $0.20", text)
        self.assertIn("artifact dir: /run/artifacts/pilot", text)
        self.assertIn("hf jobs run", text)
        self.assertIn("dry run only", text)

    def test_submit_flag_is_refused(self):
        submit = _load(ROOT / "ops" / "hf_jobs" / "submit.py", "comilla_hf_submit")
        buffer = io.StringIO()
        with mock.patch("sys.stderr", buffer):
            code = submit.main(["--submit"])
        self.assertEqual(code, 2)
        self.assertIn("intentionally unimplemented", buffer.getvalue())

    def test_command_shape(self):
        submit = _load(ROOT / "ops" / "hf_jobs" / "submit.py", "comilla_hf_submit")
        command = submit.build_command("a10g-small", 60, submit.DEFAULT_IMAGE, submit.DEFAULT_VOLUME)
        self.assertIn("hf jobs run", command)
        self.assertIn("--flavor a10g-small-gpu", command)
        self.assertIn("--timeout 60m", command)
        self.assertIn("PILOT_ARTIFACT_DIR=/run/artifacts/pilot", command)
        self.assertIn("python -m training.pilot --steps 100 --kill-resume-drill", command)
        self.assertEqual(submit.estimate("t4-small", 60), 0.40)

    def test_source_never_calls_hf_jobs(self):
        source = (ROOT / "ops" / "hf_jobs" / "submit.py").read_text()
        self.assertNotIn("subprocess", source)
        self.assertNotIn("os.system", source)


class HfPushTests(unittest.TestCase):
    def test_dry_run_without_token(self):
        from ops.hf_push import plan_push, token_present

        cleared = {key: value for key, value in os.environ.items() if key not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
        with mock.patch.dict(os.environ, cleared, clear=True):
            self.assertFalse(token_present())
            plan = plan_push("/tmp/not-a-dir", push=True)
            self.assertTrue(plan["dry_run"])
            self.assertFalse(plan["would_upload"])
            self.assertFalse(plan["token_present"])


class KernelTests(unittest.TestCase):
    def test_gpu_probe_metadata(self):
        meta = json.loads((ROOT / "ops/kaggle/gpu-probe/kernel-metadata.json").read_text())
        self.assertEqual(meta["id"], "joqsocjoq/comilla-gpu-probe")
        self.assertTrue(meta["enable_gpu"])
        self.assertEqual(meta["machine_shape"], "NvidiaTeslaT4")
        self.assertEqual(meta["kernel_type"], "script")
        self.assertTrue(meta["is_private"])

    def test_vsr_train_metadata(self):
        meta = json.loads((ROOT / "ops/kaggle/vsr-train/kernel-metadata.json").read_text())
        self.assertEqual(meta["id"], "joqsocjoq/comilla-vsr-train")
        self.assertTrue(meta["enable_gpu"])
        self.assertIn("comilla-vsr", meta["dataset_sources"][0])
        self.assertTrue(meta["enable_internet"])

    def test_kernels_parse_and_name_the_data_contract(self):
        for rel in ("ops/kaggle/gpu-probe/kernel.py", "ops/kaggle/vsr-train/kernel.py"):
            source = (ROOT / rel).read_text()
            ast.parse(source)
            self.assertNotIn("HF_TOKEN=", source)
            self.assertNotIn("KAGGLE_KEY", source)
        train = (ROOT / "ops/kaggle/vsr-train/kernel.py").read_text()
        self.assertIn("/kaggle/input/comilla-vsr", train)
        self.assertIn("train.py", train)
        self.assertIn("182b62837773ab01052d4ac21ef1d2203ea7d267", train)
        self.assertIn("python", train)
        self.assertIn("3.11", train)

    def test_gpu_probe_dry_run(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "ops/kaggle/gpu-probe/kernel.py"), "--dry-run"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("dry-run", result.stdout)

    def test_vsr_train_dry_run(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "ops/kaggle/vsr-train/kernel.py"), "--dry-run"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertNotIn("train_stub", plan)
        self.assertEqual(plan["train_argv"][1], "train.py")
        self.assertIn("--max-epochs", plan["train_argv"])
        self.assertEqual(plan["train_argv"][plan["train_argv"].index("--max-epochs") + 1], "1")
        self.assertEqual(plan["train_argv"][plan["train_argv"].index("--gpus") + 1], "1")
        self.assertEqual(plan["train_argv"][plan["train_argv"].index("--lr") + 1], "0.0002")
        self.assertTrue(plan["hf_push"]["dry_run"])
        self.assertIn("pilot", plan)
        self.assertFalse(plan["tokenizer"]["upstream_train_py_tokenizer_cli"])
        self.assertIn(plan["tokenizer"]["action"], ("block", "train_from_transcripts", "install_shipped"))
        self.assertFalse(plan["kaggle_submission"]["executed"])
        self.assertIn("kaggle kernels push -p ops/kaggle/vsr-train", plan["kaggle_submission"]["commands"])
        self.assertIn("10 GPU h/week", plan["kaggle_submission"]["quota"])
        self.assertIn("T4 16 GB", plan["kaggle_submission"]["only_a_real_kaggle_run_can_verify"][0])
        source = (ROOT / "ops/kaggle/vsr-train/kernel.py").read_text()
        self.assertNotIn("kernels.push", source)
        self.assertNotIn('"kernels", "push"', source)
        # the only kaggle CLI call allowed is the dataset download fallback
        self.assertEqual(source.count('["kaggle"'), 1)
        self.assertIn('"datasets", "download"', source)


class VsrTrainRecipeTests(unittest.TestCase):
    def setUp(self):
        self.kernel = _load(ROOT / "ops/kaggle/vsr-train/kernel.py", "vsr_train_kernel")

    def test_discover_label_files_prefers_split_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            labels = Path(tmp) / "labels"
            labels.mkdir()
            (labels / "comilla_train_transcript_lengths_seg16s.csv").write_text("x\n")
            (labels / "comilla_val_transcript_lengths_seg16s.csv").write_text("x\n")
            (labels / "comilla_test_transcript_lengths_seg16s.csv").write_text("x\n")
            found = self.kernel.discover_label_files(Path(tmp))
            self.assertEqual(found["train"], "comilla_train_transcript_lengths_seg16s.csv")
            self.assertEqual(found["val"], "comilla_val_transcript_lengths_seg16s.csv")
            self.assertEqual(found["test"], "comilla_test_transcript_lengths_seg16s.csv")

    def test_val_falls_back_to_train_when_only_train_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            labels = Path(tmp) / "labels"
            labels.mkdir()
            (labels / "grid_train_transcript_lengths_seg16s.csv").write_text("x\n")
            found = self.kernel.discover_label_files(Path(tmp))
            self.assertEqual(found["val"], found["train"])
            self.assertEqual(found["test"], found["train"])

    def test_longest_clip_frames_reads_input_length(self):
        with tempfile.TemporaryDirectory() as tmp:
            labels = Path(tmp) / "labels"
            labels.mkdir()
            name = "comilla_train_transcript_lengths_seg16s.csv"
            (labels / name).write_text(
                "comilla,comilla_video_seg16s/a.mp4,40,1 2\n"
                "comilla,comilla_video_seg16s/b.mp4,400,1 2 3\n"
            )
            self.assertEqual(self.kernel.longest_clip_frames(Path(tmp), name), 400)

    def test_tokenizer_plan_blocks_without_our_vocab_or_transcripts(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = self.kernel.tokenizer_plan(Path(tmp))
            self.assertEqual(plan["action"], "block")
            self.assertIn(self.kernel.UPSTREAM_SPM_MD5, plan["detail"])

    def test_tokenizer_plan_trains_from_transcripts(self):
        with tempfile.TemporaryDirectory() as tmp:
            text = Path(tmp) / "comilla" / "comilla_text_seg16s"
            text.mkdir(parents=True)
            (text / "clip.txt").write_text("HELLO\n")
            plan = self.kernel.tokenizer_plan(Path(tmp))
            self.assertEqual(plan["action"], "train_from_transcripts")

    def test_find_our_spm_skips_upstream_md5(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "labels").mkdir()
            model = root / "labels" / "unigram5000.model"
            units = root / "labels" / "unigram5000_units.txt"
            model.write_bytes(b"not-the-upstream-model")
            units.write_text("<unk> 1\n")
            found = self.kernel.find_our_spm(root)
            self.assertEqual(found, (model, units))

    def test_venue_patches_apply_to_pinned_snippets(self):
        with tempfile.TemporaryDirectory() as tmp:
            fork = Path(tmp)
            (fork / "datamodule").mkdir()
            (fork / "train.py").write_text(
                "import os\n"
                "from pytorch_lightning.loggers import WandbLogger\n"
                "from datamodule.data_module import DataModule\n"
                "def get_trainer(args):\n"
                "    return Trainer(\n"
                "        sync_batchnorm=True,\n"
                "        num_nodes=args.num_nodes,\n"
                "        devices=args.gpus,\n"
                '        accelerator="gpu",\n'
                "        strategy=DDPStrategy(find_unused_parameters=False),\n"
                "        logger=WandbLogger(name=args.exp_name, project=\"auto_avsr_lipreader\", group=args.group_name),\n"
                "        gradient_clip_val=10.0,\n"
                "    )\n"
                "def get_lightning_module(args):\n"
                "    from lightning import ModelModule\n"
                "def cli_main():\n"
                "    checkpoint = ModelCheckpoint(\n"
                "        save_last=True,\n"
                "        save_top_k=10,\n"
                "    )\n"
                '    args.slurm_job_id = os.environ["SLURM_JOB_ID"]\n'
                "    trainer.fit(model=modelmodule, datamodule=datamodule, ckpt_path=args.ckpt_path)\n"
                "    ensemble(args)\n"
            )
            (fork / "cosine.py").write_text(
                "class WarmupCosineScheduler:\n"
                "    def __init__(self, optimizer, verbose=False):\n"
                "        super().__init__(optimizer, last_epoch=last_epoch, verbose=verbose)\n"
            )
            (fork / "datamodule" / "data_module.py").write_text(
                "class DataModule:\n"
                "    def __init__(\n"
                "        num_workers=10,\n"
                "    ):\n"
                "        pass\n"
            )
            (fork / "datamodule" / "av_dataset.py").write_text(
                "import os\n"
                "import torchaudio\n"
                "import torchvision\n"
                "def load_video(path):\n"
                '    vid = torchvision.io.read_video(path, pts_unit="sec", output_format="THWC")[0]\n'
                "    vid = vid.permute((0, 3, 1, 2))\n"
                "    return vid\n\n\n"
                "def load_audio(path):\n"
                '    waveform, sample_rate = torchaudio.load(path[:-4] + ".wav", normalize=True)\n'
                "    return waveform.transpose(1, 0)\n"
            )
            applied = self.kernel.apply_venue_patches(fork)
            # save_top_k=10 and sync_batchnorm=True already match the T4 config,
            # so the driver skips them as no-ops.
            self.assertEqual(len(applied), 10)
            text = (fork / "train.py").read_text()
            self.assertNotIn("WandbLogger", text)
            self.assertIn('accelerator="gpu"', text)
            self.assertIn('precision="16-mixed"', text)
            self.assertIn("ensemble skipped", text)
            data_module = (fork / "datamodule" / "data_module.py").read_text()
            self.assertIn("num_workers=2,", data_module)

    def test_bind_data_root_copies_labels_and_links_datasets(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            dest = Path(tmp) / "dest"
            (src / "labels").mkdir(parents=True)
            (src / "comilla" / "comilla_video_seg16s").mkdir(parents=True)
            (src / "labels" / "comilla_train_transcript_lengths_seg16s.csv").write_text(
                "comilla,comilla_video_seg16s/a.mp4,8,1 2\n"
            )
            (src / "comilla" / "comilla_video_seg16s" / "a.mp4").write_bytes(b"mp4")
            bound = self.kernel.bind_data_root(src, dest)
            label = bound / "labels" / "comilla_train_transcript_lengths_seg16s.csv"
            media = bound / "comilla" / "comilla_video_seg16s" / "a.mp4"
            self.assertTrue(label.is_file())
            self.assertTrue(media.is_file())
            label.write_text("rewritten\n")
            original = src / "labels" / "comilla_train_transcript_lengths_seg16s.csv"
            self.assertEqual(original.read_text(), "comilla,comilla_video_seg16s/a.mp4,8,1 2\n")

    def test_train_argv_is_pilot_scale_video(self):
        argv = self.kernel.train_argv(
            "python",
            Path("/kaggle/working/data_root"),
            Path("/kaggle/working/exp"),
            {
                "train": "comilla_train_transcript_lengths_seg16s.csv",
                "val": "comilla_val_transcript_lengths_seg16s.csv",
                "test": "comilla_test_transcript_lengths_seg16s.csv",
            },
            400,
        )
        self.assertEqual(argv[1], "train.py")
        joined = " ".join(argv)
        self.assertIn("--modality video", joined)
        self.assertIn("--num-nodes 1", joined)
        self.assertNotIn("--pretrained-model-path", joined)


class SslKernelTests(unittest.TestCase):
    PATH = ROOT / "ops/kaggle/vsr-ssl-pretrain/kernel.py"

    def setUp(self):
        self.kernel = _load(self.PATH, "vsr_ssl_kernel")
        self.base = self.kernel.load_base()
        self.driver = self.base._driver()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _run(self, *extra):
        result = subprocess.run(
            [sys.executable, str(self.PATH), *extra],
            cwd=self.tmp, capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_metadata_is_private_t4_with_the_pairs_dataset(self):
        meta = json.loads((self.PATH.parent / "kernel-metadata.json").read_text())
        self.assertEqual(meta["id"], "joqsocjoq/comilla-vsr-ssl-pretrain")
        self.assertEqual(meta["machine_shape"], "NvidiaTeslaT4")
        self.assertTrue(meta["is_private"])
        self.assertEqual(meta["dataset_sources"], ["joqsocjoq/comilla-vsr-ssl"])

    def test_source_never_calls_the_kaggle_cli(self):
        source = self.PATH.read_text()
        self.assertNotIn('["kaggle"', source)
        self.assertNotIn("kernels.push", source)

    def test_dry_run_is_the_default_and_uses_pilot_settings(self):
        plan = json.loads(self._run())
        argv = plan["train_argv"]
        flag = lambda name: argv[argv.index(name) + 1]
        self.assertEqual(flag("--max-epochs"), "20")
        self.assertEqual(flag("--warmup-epochs"), "1")
        self.assertEqual(flag("--max-frames"), "400")
        self.assertEqual(flag("--lr"), "0.0002")
        self.assertNotIn("--ckpt-path", argv)
        self.assertEqual(plan["ssl_config"]["target_norm"], "instance")
        self.assertEqual(plan["ssl_config"]["accumulate"], 1)
        self.assertEqual(plan["ssl_config"]["ema_momentum"], 0.999)
        self.assertEqual(plan["precision"], "16-mixed")
        self.assertFalse(plan["kaggle_submission"]["executed"])

    def test_local_smoke_writes_pairs_and_summary(self):
        self._run("--local-smoke")
        summary = json.loads((self.tmp / "pilot_out/kaggle-working/ssl_smoke/run_summary.json").read_text())
        self.assertEqual(summary["returncode"], 0)
        self.assertEqual(summary["data"]["clips"], 4)

    def test_check_pairs_drops_long_clips_and_rejects_missing_audio(self):
        self.kernel.write_smoke_pairs(self.tmp, clips=2, frames=8)
        label = self.tmp / "labels" / "ssl_train.csv"
        label.write_text(label.read_text() + "youtube-commons,long.mp4,401,\n")
        rows, stats = self.kernel.check_pairs(self.tmp, 400)
        self.assertEqual((len(rows), stats["dropped_over_max_frames"]), (2, 1))
        next(self.tmp.rglob("*.flac")).unlink()
        with self.assertRaises(SystemExit):
            self.kernel.check_pairs(self.tmp, 400)

    def test_data_root_is_found_at_any_mount_depth(self):
        nested = self.tmp / "datasets" / "owner" / "comilla-vsr-ssl"
        self.kernel.write_smoke_pairs(nested, clips=1)
        self.assertEqual(self.kernel.find_data_root(self.tmp), nested)
        with self.assertRaises(SystemExit):
            self.kernel.find_data_root(self.tmp / "absent")

    def test_resume_and_smoke_configs(self):
        config = self.kernel.ssl_venue_config(
            self.driver, self.tmp, self.tmp, 300, resume=Path("/in/last.ckpt"))
        argv = self.driver.build_argv(config, "python")
        self.assertEqual(argv[-2:], ["--ckpt-path", "/in/last.ckpt"])
        smoke = self.kernel.smoke_of(self.driver, config)
        self.assertNotIn("--ckpt-path", self.driver.build_argv(smoke, "python"))
        self.assertIsNone(smoke.max_time_minutes)
        checkpoint = {"callbacks": {"Timer": {"time_elapsed": {"train": 6000.0}}}}
        self.assertEqual(self.kernel.elapsed_minutes(checkpoint), 100)
        self.assertEqual(self.kernel.elapsed_minutes({}), 0)

    def test_stop_rule(self):
        def rows(epoch, margin, gap, spread):
            return [{"epoch": str(epoch), "loss_minus_bound": str(margin),
                     "shuffle_gap": str(gap), "teacher_spread": str(spread)}]

        verdict = lambda r: self.kernel.stop_rule(r)["verdict"]
        self.assertEqual(verdict(rows(0, 0.0, 0.0, 0.028)), "too_early")
        self.assertEqual(verdict(rows(1, -0.5, 0.6, 0.025)), "continue")
        self.assertEqual(verdict(rows(1, -0.1, 0.6, 0.025)), "stop")
        self.assertEqual(verdict(rows(0, -0.5, 0.6, 0.013)), "stop")

    def test_export_moves_encoder_checkpoint_and_metrics(self):
        exp, working = self.tmp / "exp", self.tmp / "working"
        (exp / "version_0").mkdir(parents=True)
        (exp / "version_0" / "metrics.csv").write_text("epoch,loss\n0,1\n")
        (exp / "ssl_encoder.pth").write_bytes(b"e")
        (exp / "last.ckpt").write_bytes(b"c")
        summary = self.kernel.export_outputs(exp, working, {"returncode": 0})
        self.assertEqual(summary["copied"], ["ssl_encoder.pth", "last.ckpt", "metrics_version_0.csv"])
        self.assertTrue((working / "run_summary.json").is_file())


class EncoderHandoffTests(unittest.TestCase):
    PATH = ROOT / "ops/kaggle/vsr-train/kernel.py"

    def setUp(self):
        self.kernel = _load(self.PATH, "vsr_train_kernel")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_auto_needs_exactly_one_encoder(self):
        with self.assertRaises(SystemExit):
            self.kernel.resolve_input("auto", "ssl_encoder.pth", self.tmp)
        (self.tmp / "a").mkdir()
        (self.tmp / "a" / "ssl_encoder.pth").write_bytes(b"x")
        found = self.kernel.resolve_input("auto", "ssl_encoder.pth", self.tmp)
        self.assertEqual(found, self.tmp / "a" / "ssl_encoder.pth")
        self.assertIsNone(self.kernel.resolve_input("", "ssl_encoder.pth", self.tmp))

    def test_dry_run_passes_the_encoder_to_train_py(self):
        encoder = self.tmp / "ssl_encoder.pth"
        encoder.write_bytes(b"x")
        result = subprocess.run(
            [sys.executable, str(self.PATH), "--dry-run", "--pretrained-encoder", str(encoder)],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        for argv in (plan["train_argv"], plan["train_smoke"]["argv"]):
            self.assertEqual(argv[-3:], ["--pretrained-model-path", str(encoder), "--transfer-encoder"])


class PilotProcessTests(unittest.TestCase):
    def _run(self, extra: list[str], env: dict | None = None) -> subprocess.CompletedProcess:
        merged = os.environ.copy()
        if env:
            merged.update(env)
        merged["PYTHONPATH"] = str(ROOT) + os.pathsep + merged.get("PYTHONPATH", "")
        return subprocess.run(
            [sys.executable, "-m", "training.pilot", *extra],
            cwd=ROOT,
            capture_output=True,
            text=True,
            env=merged,
            check=False,
        )

    def test_dry_run_exits_zero_and_prints_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run(["--dry-run", "--artifact-dir", tmp, "--kill-resume-drill"])
            self.assertEqual(result.returncode, 0, result.stderr)
            plan = json.loads(result.stdout)
            self.assertIn("gpu_assertion_would_pass", plan)
            self.assertEqual(plan["kill_step"], 40)
            self.assertEqual(plan["dtype"]["name"], "fp32")
            self.assertIn("stub", plan["train_recipe"])

    def test_gpu_assertion_exits_two_without_allow_cpu(self):
        from training.pilot import probe_environment

        probe = probe_environment()
        if probe["cuda_available"] and probe["nvidia_smi_present"]:
            self.skipTest("GPU present; assertion path is for CPU machines")
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run(["--steps", "2", "--artifact-dir", tmp])
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn("GPU assertion failed", result.stderr)

    def test_cpu_smoke_kill_resume_writes_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run(
                [
                    "--allow-cpu",
                    "--synthetic-data",
                    "--steps",
                    "8",
                    "--kill-resume-drill",
                    "--ckpt-every",
                    "4",
                    "--artifact-dir",
                    tmp,
                ]
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((Path(tmp) / "pilot_report.json").read_text())
            self.assertEqual(report["steps_completed"], 8)
            self.assertIsNotNone(report["performance"]["median_s_per_step"])
            self.assertIn("crops_per_s", report["crop_throughput"])
            self.assertTrue(report["drill"]["continuity"]["all_match"])
            log_events = [
                json.loads(line)["event"]
                for line in (Path(tmp) / "train_log.jsonl").read_text().splitlines()
            ]
            self.assertIn("kill", log_events)
            self.assertIn("resume", log_events)
            self.assertTrue((Path(tmp) / "checkpoints").is_dir())

    def test_budget_exhaustion_exits_three(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run(
                [
                    "--allow-cpu",
                    "--synthetic-data",
                    "--steps",
                    "50",
                    "--max-seconds",
                    "0.0001",
                    "--artifact-dir",
                    tmp,
                ]
            )
            self.assertEqual(result.returncode, 3, result.stderr)
            self.assertTrue(latest_checkpoint(Path(tmp) / "checkpoints"))


if __name__ == "__main__":
    unittest.main()
