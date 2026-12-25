import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

VSR = Path(__file__).resolve().parents[1] / "ops" / "vsr_train"


def load(name):
    spec = importlib.util.spec_from_file_location(name, VSR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


gate = load("ssl_gate")
probe = load("ssl_probe")

COLUMNS = ["epoch", "step", "loss", "constant_bound", "shuffle_gap", "teacher_spread"]


def rows(n=200, lmb=lambda i: -0.5 - i / 400, gap=1.0, spread=0.023, epoch=lambda i: i // 100):
    return [{"epoch": epoch(i), "step": i, "constant_bound": -0.5, "loss": -0.5 + lmb(i),
             "shuffle_gap": gap, "teacher_spread": spread(i) if callable(spread) else spread}
            for i in range(n)]


def good_encoder(_path):
    return [f"{part}.w{i}" for i, part in enumerate(gate.PARTS)] + [
        f"encoder.x{i}" for i in range(gate.ENCODER_TENSORS - 3)], []


class GateTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.encoder = self.dir / "ssl_encoder.pth"
        self.encoder.write_bytes(b"x")

    def write(self, data, name="metrics.csv", columns=COLUMNS):
        path = self.dir / name
        with open(path, "w", newline="") as handle:
            writer = csv.DictWriter(handle, columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerow({"step": 0})  # a learning-rate row, no loss
            writer.writerows(data)
        return path

    def run_gate(self, data, load=good_encoder, **kwargs):
        return gate.gate([self.write(data, **kwargs)], self.encoder, load)

    def test_healthy_run_passes(self):
        result = self.run_gate(rows())
        self.assertEqual((result["verdict"], result["action"]), ("PASS", "go"), result)

    def test_loss_at_the_constant_bound_aborts(self):
        result = self.run_gate(rows(lmb=lambda i: 0.04, gap=0.004))
        self.assertEqual(result["action"], "abort")
        self.assertFalse(result["checks"]["bound"]["ok"])

    def test_collapse_aborts_even_after_partial_recovery(self):
        result = self.run_gate(rows(spread=lambda i: 0.013 if 50 <= i < 90 else 0.025))
        self.assertEqual(result["action"], "abort")
        self.assertFalse(result["checks"]["spread"]["ok"])

    def test_rising_loss_asks_for_adjustment(self):
        result = self.run_gate(rows(lmb=lambda i: -1.0 + (0.3 if i >= 150 else 0.0)))
        self.assertEqual(result["action"], "adjust")
        self.assertFalse(result["checks"]["trend"]["ok"])

    def test_honest_plateau_passes(self):
        self.assertEqual(self.run_gate(rows(lmb=lambda i: -1.0))["verdict"], "PASS")

    def test_short_run_is_resume_not_pass(self):
        result = self.run_gate(rows(n=60, lmb=lambda i: -0.1, gap=0.1, epoch=lambda i: 0))
        self.assertEqual((result["verdict"], result["action"]), ("FAIL", "resume"))

    def test_non_finite_loss_aborts(self):
        data = rows()
        data[10]["loss"] = float("nan")
        self.assertEqual(self.run_gate(data)["action"], "abort")

    def test_metrics_without_the_bound_cannot_pass(self):
        result = self.run_gate(rows(), columns=["epoch", "step", "loss", "teacher_spread"])
        self.assertEqual(result["verdict"], "FAIL")
        self.assertEqual(result["action"], "refetch")
        self.assertIn("constant_bound", result["checks"]["metrics"]["reason"])

    def test_later_session_replaces_overlapping_steps(self):
        first = self.write(rows(n=150, lmb=lambda i: 0.0), "a.csv")
        second = self.write(rows()[100:], "b.csv")
        read = gate.read_rows([first, second])
        self.assertEqual(len(read), 200)
        self.assertLess(read[120]["loss"], -1.0)

    def test_bad_checkpoints_fail(self):
        def truncated(_path):
            raise RuntimeError("failed finding central directory")

        def no_torch(_path):
            raise ImportError("torch")

        def short(_path):
            return good_encoder(_path)[0][:-1], []

        def nan(_path):
            return good_encoder(_path)[0], ["encoder.x0"]

        for loader in (truncated, no_torch, short, nan):
            with self.subTest(loader.__name__):
                result = self.run_gate(rows(), load=loader)
                self.assertEqual((result["verdict"], result["action"]), ("FAIL", "refetch"))
        self.assertFalse(gate.check_encoder(self.dir / "absent.pth", good_encoder)["ok"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch not installed")
    def test_real_loader_reads_a_state_dict(self):
        import torch

        torch.save({"encoder.a": torch.ones(2), "frontend.b": torch.tensor([float("inf")])}, self.encoder)
        self.assertEqual(gate.load_state(self.encoder), (["encoder.a", "frontend.b"], ["frontend.b"]))


def arm(offset, n=400, jitter=0.0):
    train = {i: 300 - i / 4 + 40 * ((i * 7) % 11) + offset + jitter * ((i * 13) % 5) for i in range(n)}
    return train, {s: 200.0 + offset for s in (100, 200, 300, 400)}


class ProbeTests(unittest.TestCase):
    def test_verdicts(self):
        self.assertEqual(probe.compare(arm(-20, jitter=1), arm(0))["verdict"], "better")
        self.assertEqual(probe.compare(arm(20, jitter=1), arm(0))["verdict"], "worse")
        self.assertEqual(probe.compare(arm(0), arm(0))["verdict"], "inconclusive")

    def test_a_tiny_but_steady_difference_is_inconclusive(self):
        self.assertEqual(probe.compare(arm(-1.4), arm(0))["verdict"], "inconclusive")

    def test_train_and_validation_must_agree(self):
        train, _ = arm(-20)
        self.assertEqual(probe.compare((train, {400: 210.0}), arm(0))["verdict"], "inconclusive")

    def test_too_few_steps_is_inconclusive(self):
        self.assertEqual(probe.compare(arm(-20, n=40), arm(0, n=40))["verdict"], "inconclusive")

    def test_unmatched_batches_are_invalid(self):
        train = {i: float((i * 3) % 17) for i in range(400)}
        self.assertEqual(probe.compare((train, {400: 1.0}), arm(0))["verdict"], "invalid")
        self.assertEqual(probe.compare(({}, {}), arm(0))["verdict"], "invalid")

    def test_read_arm(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "metrics.csv"
            path.write_text("loss_step,loss_val,step\n,,0\n5.0,,0\n4.0,,1\n,3.0,1\n")
            self.assertEqual(probe.read_arm(path), ({0: 5.0, 1: 4.0}, {2: 3.0}))

    def test_arms_differ_only_in_the_encoder_and_save_nothing(self):
        args = probe.parse_args(["--encoder", "e.pth", "--stage", "s1"])
        pre, scratch = (probe.arm_argv(args, a, Path("/o")) for a in probe.ARMS)
        strip = lambda argv: [a.replace("pretrained", "scratch") for a in argv]
        self.assertEqual(strip(pre[:-2]), scratch)
        self.assertEqual(pre[-2], "--pretrained-encoder")
        self.assertIn("--no-save-last", scratch)
        self.assertEqual(probe.enqueue_argv(args, [])[:4], ["coordinate", "enqueue", "--slot", "mps:gpu"])

    def test_stage_cannot_escape_the_work_directory(self):
        with self.assertRaises(SystemExit):
            probe.parse_args(["--encoder", "e.pth", "--stage", "../x"])


if __name__ == "__main__":
    unittest.main()
