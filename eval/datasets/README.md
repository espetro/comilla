# Evaluation datasets

One directory per suite, one suite per directory. A dataset directory holds the material a suite scores.

```
eval/datasets/<suite-id>/
  clips/           video files, one per clip, id = filename stem
  references.jsonl one row per clip: {"id": "<stem>", "text": "<reference transcript>"}
  hypotheses.jsonl only for fixture-backed suites
```

The suite manifest points at these paths. `clips_dir` and `references` in a manifest are relative to the manifest file.

## Rules

- Material enters a dataset directory only after its row in `docs/provenance-register.md` exists.
- A `shipping-gate` suite may only hold `accepted` material. The manifest loader refuses the suite otherwise.
- `research-only` material belongs to a `research-reference` or `runtime-parity` suite and stays isolated from the shipping gate.
- Clips and transcripts go in. Model weights and binaries never do.
- Nothing here is downloaded by the harness. Material arrives by hand, with its provenance row.

## What is here today

Nothing yet. The manifests for `research-reference-en`, `onnx-mlx-parity` and `shipping-permissive-v1` name directories that do not exist yet, because their contents need M3.1/M3.2 accepted material and the M1.0 ONNX artifact. The harness reports a missing clips directory clearly when they are run.

The only material that ships is the tiny synthetic set under `eval/fixtures/`, which is what makes an offline dry run possible.
