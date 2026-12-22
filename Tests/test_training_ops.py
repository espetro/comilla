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
        self.assertIn("train_stub", plan)
        self.assertEqual(plan["train_stub"][1], "train.py")
        self.assertTrue(plan["hf_push"]["dry_run"])
        self.assertIn("pilot", plan)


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
