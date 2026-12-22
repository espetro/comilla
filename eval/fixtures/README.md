# Fixtures

Tiny synthetic material that lets the harness run end to end with no model download, no network and no third-party data.

## What is here

| File | What it is |
| --- | --- |
| `clips/fixture-01.mp4` | 1 s, 96x96, 25 fps, generated with `ffmpeg -f lavfi -i "testsrc=..."` |
| `clips/fixture-02.mp4` | 2 s, 96x96, 25 fps, generated with `ffmpeg -f lavfi -i "smptebars=..."` |
| `clips/fixture-03.mp4` | 1 s, 96x96, 25 fps, generated with `ffmpeg -f lavfi -i "testsrc2=..."` |
| `references.jsonl` | One row per clip: `{"id": "<clip stem>", "text": "<reference transcript>"}` |
| `hypotheses.jsonl` | One row per clip: `{"id": "<clip stem>", "text": "<hypothesis the fixture backend replays>"}` |

The clips are colour bars and test patterns. They carry no speech and no lip motion. The reference transcripts are stand-in labels chosen so that the fixture backend produces a known, non-zero error rate. A passing fixture run proves the harness computes an error rate and writes a score record. It proves nothing about recognition quality, and no fixture score may ever be quoted as a quality number.

## Provenance

The clips are generated locally from FFmpeg's built-in patterns. FFmpeg is LGPL/GPL licensed software; its output patterns are synthetic and carry no third-party rights. `references.jsonl` and `hypotheses.jsonl` are written by hand in this repository, so they are ours and carry our repository's license. The provenance status for this material is `accepted` in the manifest (`eval/suites/fixture-smoke.json`).

No corpus is ever downloaded into this directory. A real corpus needs a row in `docs/provenance-register.md` first, and the status on that row decides whether the material may live in `eval/fixtures/` at all.

## Adding a clip

1. Write the provenance row first. It needs the license text, the source URL and the retrieval date. A `candidate` row may be used for experiments, but a `research-only` row may only be used by a suite whose kind is `research-reference` or `runtime-parity`, never by a `shipping-gate` suite.
2. Put the clip in `clips/` with a name whose stem is its id. Video suffixes the harness accepts: `.mp4`, `.mov`, `.webm`, `.mkv`, `.avi`.
3. Add a row to `references.jsonl`: `{"id": "<stem>", "text": "<reference transcript>"}`.
4. If the suite uses the fixture backend, add the matching row to `hypotheses.jsonl`.
5. Run the harness:

```sh
python3 eval/run.py run --suite fixture-smoke --dry-run
```

6. Commit the clip, the rows and the manifest change together.

## Adding real evaluation material

Real clips do not belong in this directory. They go in `eval/datasets/<suite-id>/`, one directory per suite, with the same `clips/` plus `references.jsonl` layout and a manifest that points at it. See `eval/README.md` for the layout and `docs/eval-plan.md` for the rules.

## Rules that do not bend

- A clip enters the repository only after its provenance row exists.
- `research-only` material never lands in a `shipping-gate` suite. The harness refuses such a manifest outright.
- Binaries and model weights never enter the repository. The `clips/` directory holds video and transcripts only.
