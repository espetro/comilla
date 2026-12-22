# Evaluation harness

The harness is the scorer of record for Comilla. It is the only thing in this repository that writes a score.

## The one rule

**Nothing grades itself.** An agent may propose an experiment, change a model, change a suite, and run this harness. An agent may not write a score record by hand, edit `eval/results.jsonl`, or claim a quality number that did not come out of a harness run. A number with no score record behind it is not evidence; it is an opinion.

Concretely:

- `eval/comilla_eval/records.py` is the only writer of score records. Nothing else in the repository writes one.
- `eval/results.jsonl` is append-only. Do not edit existing lines; rerun and append.
- The verdict printed by a run is the harness's verdict. An agent cannot argue with it in the same breath. If a gate is wrong, the fix is a change to the suite manifest or to the code, with a migration note, not a rewritten result.

## Layout

```
eval/
  README.md            this file
  run.py               command line entry point
  results.jsonl        append-only score records (the ledger)
  comilla_eval/
    normalization.py   versioned text normalization (the only place it lives)
    metrics.py         WER/CER computed from scratch, stdlib only
    suites.py          suite manifest loading and validation
    runner.py          backend invocation, scoring, gate verdict
  suites/
    *.json             suite manifests
  fixtures/            tiny synthetic clips for offline runs
  datasets/            real evaluation material, one directory per suite
```

## Running a suite

```sh
python3 eval/run.py list                              # what suites exist
python3 eval/run.py show --suite fixture-smoke        # the manifest
python3 eval/run.py run --suite fixture-smoke --dry-run   # score, write nothing
python3 eval/run.py run --suite fixture-smoke         # score, append a record
python3 eval/run.py run --suite fixture-smoke --per-clip  # one line per clip
python3 eval/run.py run --suite vsr-eval-grid --per-clip  # labeled GRID, needs prepare.sh
python3 eval/run.py records --suite fixture-smoke     # what has been recorded
```

Use the interpreter the repository uses: `uv run --no-project --python 3.12 python eval/run.py ...`. The harness needs Python 3.9 or newer and nothing else.

`--dry-run` refuses to run a suite whose backend is a real command. A dry run is for the fixture backend: it proves the plumbing without downloading a model.

Exit codes: `0` the suite passed or was informational, `1` the suite failed or errored, `2` the invocation was wrong.

## Suite kinds

| Kind | What it is | Gates a shipping artifact? |
| --- | --- | --- |
| `app-smoke` | Plumbing checks. Proves the app and the harness still work together. | No |
| `research-reference` | Quality information from research-only data. | Never |
| `runtime-parity` | Two runtimes of the same model on the same clips, compared. | Gates a runtime switch (M1.4) |
| `shipping-gate` | Quality of a shipping artifact on accepted-provenance data. | Yes, this is the only one |

The manifest's `kind` and `provenance.status` decide what a run means. A `shipping-gate` suite whose provenance is not `accepted` is refused by the loader, before anything runs.

## Suite manifests

A manifest is JSON. See `eval/suites/fixture-smoke.json` for a complete working example.

```json
{
  "id": "shipping-permissive-v1",
  "title": "Permissive shipping gate",
  "kind": "shipping-gate",
  "provenance": {"status": "accepted", "register": "docs/provenance-register.md#..."},
  "lang": "en",
  "metric": "wer",
  "clips_dir": "../datasets/shipping-permissive-v1/clips",
  "references": "../datasets/shipping-permissive-v1/references.jsonl",
  "backend": {"kind": "command", "command": [".build/lipread"], "args": ["--model", "{model}", "{clip}"],
              "env": {"COMILLA_EVAL_MODEL_PATH": "models/lipread.onnx"}},
  "compare": {"kind": "command", "command": [".build/lipread"], "args": ["--mlx", "--model", "{model}", "{clip}"],
              "env": {"COMILLA_EVAL_MODEL_PATH": "models/lipread.mlx"}},
  "thresholds": {"max_wer": 0.6},
  "notes": "why this suite exists"
}
```

`clips_dir` and `references` are relative to the manifest file. `references` is JSONL with one `{"id", "text"}` row per clip, and the clip id is the clip's filename stem.

### Backends

A `command` backend is an executable plus arguments. `{clip}` is replaced by the clip path, `{model}` by `COMILLA_EVAL_MODEL_PATH`, and `{tokens}` by `COMILLA_EVAL_TOKENS_PATH`, all from the manifest `env` (resolved relative to the manifest). The backend prints one line of hypothesis text on stdout; the last non-empty line wins. Empty stdout is a valid empty hypothesis. A non-zero exit fails the clip and fails the run.

Clips may be video (`mp4`, `mov`, `webm`, `mkv`, `avi`) or pre-cropped mouth frames (`.gray`, 88x88 uint8, concatenated). The M1.4 suite uses `.gray` so capture is not in the comparison.

A command backend may also write one stderr line `COMILLA_EVAL {…}` with JSON keys `argmax` (per-frame CTC ids), `encode_ms`, `decode_ms` (hybrid loop), `window_latency_ms` (T=37/73/151), and `greedy_text`. The harness records those as extra columns. For a parity suite it computes mean frame argmax agreement and `greedy_wer_delta`. A clip whose reference text is empty is scored for those extras and kept out of corpus WER.

The backend is a separate process on purpose. The harness imports no torch, no onnxruntime and no numpy, so it runs anywhere with a Python interpreter and it always scores the shipped binary rather than a Python re-implementation of it.

A `fixture` backend reads stored hypotheses from the JSONL file named in `hypotheses`. It needs no model and no network, and it is what makes the offline dry run possible.

### Comparison suites

When a manifest has a `compare` block, the harness runs both backends over the same clips and reports the metric as the difference: `wer_delta` is the candidate's error rate minus the reference's. `max_wer_delta` in the thresholds caps it. This is the shape of the M1.4 parity gate.

Latency bounds are opt-in threshold keys: `max_window_latency_ms_37` caps the candidate backend's mean `window_latency_ms` at T=37, `max_compare_window_latency_ms_73` caps the compare backend's, and dropping the `_<T>` suffix bounds every reported window length. They apply to the per-T means the sidecar reports, fail the run when exceeded, and fail when a declared window length was never reported. Records evaluated against a bound gain a `window_latency_thresholds` column with the observed means. See `docs/eval-plan.md` for the MLX budget these keys enforce.

## Score records

One JSONL row per run, appended to `eval/results.jsonl`:

```json
{"suite_id": "...", "model_hash": "...", "dataset_hash": "...", "metric": "wer",
 "value": 0.1818, "ts": "2026-12-23T10:00:00Z", "command": "...", "normalization": "v1",
 "suite_kind": "...", "provenance": "...", "clips_scored": 3, "clips_failed": 0,
 "reference_units": 11, "substitutions": 2, "deletions": 0, "insertions": 0,
 "threshold": 0.34, "verdict": "pass", "dry_run": false}
```

A parity suite adds `compare_command`, `compare_model_hash`, `compare_value` and `compare_reference_units`. When both backends emit the sidecar it also records `argmax_agreement`, `window_latency_ms`, `compare_window_latency_ms`, and `greedy_wer_delta`. A run with a real backend also records `latency_ms_mean` and `latency_ms_max`.

`model_hash` and `dataset_hash` are what make a number reproducible later. `model_hash` is the SHA-256 of the model file the backend was pointed at. `dataset_hash` covers every clip byte plus the references file, so a changed clip or a changed transcript changes the hash. `command` is the exact backend invocation. `normalization` is the version of the normalization that produced the number.

A record whose `dry_run` is true is a plumbing check and never a quality claim.

## Normalization

Text normalization lives in `eval/comilla_eval/normalization.py` and carries an explicit version constant. Changing it changes every historical number, so:

- a new version is a new function; old versions are never edited,
- every record stores the version that produced it,
- changing the default needs a migration note in `docs/eval-plan.md` and a row in `docs/decisions.md`.

Cross-version comparison needs the migration note to say it is allowed. Absent that note, records from different versions are not comparable.

## Adding a suite

1. Write the provenance row in `docs/provenance-register.md` before any clip lands.
2. Create `eval/datasets/<suite-id>/` with `clips/` and `references.jsonl`.
3. Write `eval/suites/<suite-id>.json`.
4. Run it with `--dry-run` where the backend allows, then for real.
5. Commit the manifest, the material and the provenance row together.

## What the harness does not do

- It does not train, fine-tune or export anything.
- It does not download corpora or models.
- It does not score audio; it scores text against text.
- It does not decide whether a gate threshold is the right number. It applies the number in the manifest. Choosing a threshold is a human decision with a migration note.
