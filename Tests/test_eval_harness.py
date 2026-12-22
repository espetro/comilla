"""Tests for the evaluation harness.

The harness is the scorer of record, so its own behaviour needs a check that
does not depend on a model: error rates, normalization versioning, manifest
validation and the rule that a research-only suite can never gate a shipping
artifact.

Run with:

    uv run --no-project --python 3.12 python -m unittest discover -s Tests -p 'test_*.py'
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from comilla_eval import metrics, normalization, records, suites  # noqa: E402
from comilla_eval.runner import score_suite  # noqa: E402


class NormalizationTests(unittest.TestCase):
    def test_case_and_punctuation_fold(self):
        self.assertEqual(normalization.normalize("Hello, World!", "en"), "hello world")

    def test_apostrophes_survive(self):
        self.assertEqual(normalization.normalize("don't", "en"), "don't")

    def test_unicode_punctuation_folds(self):
        self.assertEqual(normalization.normalize("it’s here", "en"), "it's here")

    def test_versions_are_versioned(self):
        self.assertEqual(normalization.NORMALIZATION_VERSION, "v1")
        self.assertIn(normalization.NORMALIZATION_VERSION, normalization.known_versions())

    def test_unknown_version_is_refused(self):
        with self.assertRaises(ValueError):
            normalization.normalize("hello", "en", version="v99")

    def test_old_versions_are_not_edited_by_new_ones(self):
        # A frozen version must keep producing the same output forever.
        first = normalization.normalize("Hello, World!", "en", version="v1")
        second = normalization.normalize("Hello, World!", "en", version="v1")
        self.assertEqual(first, second)


class MetricTests(unittest.TestCase):
    def test_perfect_match_is_zero(self):
        _metric, value, counts = metrics.error_rate("hello world", "hello world", "en")
        self.assertEqual(value, 0.0)
        self.assertEqual(counts.reference_units, 2)

    def test_substitution_is_counted(self):
        _metric, value, counts = metrics.error_rate("hello world", "hello word", "en")
        self.assertEqual(counts.substitutions, 1)
        self.assertEqual(counts.deletions, 0)
        self.assertEqual(counts.insertions, 0)
        self.assertAlmostEqual(value, 0.5)

    def test_deletion_and_insertion_are_counted(self):
        _metric, _value, counts = metrics.error_rate("a b c", "a c", "en")
        self.assertEqual(counts.deletions, 1)
        _metric, _value, counts = metrics.error_rate("a c", "a b c", "en")
        self.assertEqual(counts.insertions, 1)

    def test_cer_is_used_for_spaceless_scripts(self):
        self.assertEqual(metrics.metric_name("ja"), "cer")
        self.assertEqual(metrics.metric_name("zh"), "cer")
        self.assertEqual(metrics.metric_name("en"), "wer")

    def test_aggregation_is_corpus_level(self):
        one = metrics.word_counts("a b", "a c", "en")
        two = metrics.word_counts("d e f", "d e f", "en")
        total = metrics.aggregate([one, two])
        self.assertEqual(total.reference_units, 5)
        self.assertEqual(total.errors, 1)
        self.assertAlmostEqual(total.rate, 0.2)

    def test_normalization_is_applied_before_scoring(self):
        _metric, value, _counts = metrics.error_rate("Hello, World!", "hello world", "en")
        self.assertEqual(value, 0.0)


class ManifestTests(unittest.TestCase):
    def _write(self, data):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "suite.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def _base(self, **overrides):
        data = {
            "id": "test-suite",
            "kind": "app-smoke",
            "provenance": {"status": "accepted"},
            "lang": "en",
            "clips_dir": "clips",
            "references": "refs.jsonl",
            "backend": {"kind": "fixture", "hypotheses": "hyp.jsonl"},
        }
        data.update(overrides)
        return data

    def test_research_only_suite_cannot_gate_shipping(self):
        path = self._write(self._base(kind="shipping-gate", provenance={"status": "research-only"}))
        with self.assertRaises(suites.ManifestError) as caught:
            suites.load_manifest(path)
        self.assertIn("accepted", str(caught.exception))

    def test_unknown_provenance_status_is_refused(self):
        path = self._write(self._base(provenance={"status": "public-domain"}))
        with self.assertRaises(suites.ManifestError):
            suites.load_manifest(path)

    def test_unknown_backend_kind_is_refused(self):
        path = self._write(self._base(backend={"kind": "magic"}))
        with self.assertRaises(suites.ManifestError):
            suites.load_manifest(path)

    def test_command_backend_needs_a_command(self):
        path = self._write(self._base(backend={"kind": "command"}))
        with self.assertRaises(suites.ManifestError):
            suites.load_manifest(path)

    def test_missing_field_is_refused(self):
        data = self._base()
        del data["clips_dir"]
        path = self._write(data)
        with self.assertRaises(suites.ManifestError):
            suites.load_manifest(path)


class RecordTests(unittest.TestCase):
    def test_record_needs_the_required_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            with self.assertRaises(ValueError):
                records.append_record(path, {"suite_id": "x"})

    def test_record_round_trips(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            row = {
                "suite_id": "x",
                "model_hash": "m",
                "dataset_hash": "d",
                "metric": "wer",
                "value": 0.5,
                "ts": "2026-12-23T00:00:00Z",
                "command": "cmd",
            }
            records.append_record(path, row)
            self.assertEqual(records.read_records(path), [row])


class FixtureRunTests(unittest.TestCase):
    def test_fixture_suite_scores_without_a_model(self):
        manifest = EVAL_DIR / "suites" / "fixture-smoke.json"
        suite = suites.load_manifest(manifest)
        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory) / "results.jsonl"
            outcome = score_suite(suite, results_path=results)
            self.assertEqual(len(outcome.clips), 3)
            self.assertEqual(outcome.metric, "wer")
            self.assertGreater(outcome.value, 0.0)
            self.assertTrue(results.exists())
            rows = records.read_records(results)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["suite_id"], "fixture-smoke")
            self.assertIn("model_hash", rows[0])
            self.assertIn("dataset_hash", rows[0])

    def test_dry_run_writes_no_record(self):
        manifest = EVAL_DIR / "suites" / "fixture-smoke.json"
        suite = suites.load_manifest(manifest)
        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory) / "results.jsonl"
            score_suite(suite, results_path=results, dry_run=True)
            self.assertFalse(results.exists())

    def test_parity_suite_reports_a_delta(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "clips").mkdir()
            (root / "clips" / "a.mp4").write_bytes(b"clip-a")
            (root / "clips" / "b.mp4").write_bytes(b"clip-b")
            (root / "refs.jsonl").write_text(
                '{"id": "a", "text": "one two"}\n{"id": "b", "text": "three four"}\n',
                encoding="utf-8",
            )
            (root / "hyp.jsonl").write_text(
                '{"id": "a", "text": "one two"}\n{"id": "b", "text": "three wrong"}\n',
                encoding="utf-8",
            )
            (root / "base.jsonl").write_text(
                '{"id": "a", "text": "one two"}\n{"id": "b", "text": "three four"}\n',
                encoding="utf-8",
            )
            manifest = root / "parity.json"
            manifest.write_text(
                json.dumps(
                    {
                        "id": "parity",
                        "kind": "runtime-parity",
                        "provenance": {"status": "research-only"},
                        "lang": "en",
                        "clips_dir": "clips",
                        "references": "refs.jsonl",
                        "backend": {"kind": "fixture", "hypotheses": "hyp.jsonl"},
                        "compare": {"kind": "fixture", "hypotheses": "base.jsonl"},
                        "thresholds": {"max_wer_delta": 0.3},
                    }
                ),
                encoding="utf-8",
            )
            suite = suites.load_manifest(manifest)
            outcome = score_suite(suite, results_path=root / "results.jsonl")
            self.assertEqual(outcome.metric, "wer_delta")
            # One substitution over four reference words is 0.25.
            self.assertAlmostEqual(outcome.value, 0.25)
            self.assertEqual(outcome.verdict, "pass")

    def test_dataset_hash_changes_when_the_references_change(self):
        manifest = EVAL_DIR / "suites" / "fixture-smoke.json"
        suite = suites.load_manifest(manifest)
        clips = sorted(suite.clips_dir.glob("*.mp4"))
        first = suites.dataset_hash(clips, suite.references)
        with tempfile.TemporaryDirectory() as directory:
            other = Path(directory) / "refs.jsonl"
            other.write_text('{"id": "fixture-01", "text": "different"}\n', encoding="utf-8")
            second = suites.dataset_hash(clips, other)
        self.assertNotEqual(first, second)


if __name__ == "__main__":
    unittest.main()
