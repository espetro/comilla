# vsr-eval-grid dataset (M1.4 labeled follow-up)

Forty short GRID sentences with published word alignments, cropped to the same 88x88 grayscale mouth-crop contract as `onnx-mlx-parity`. The suite scores compiled ONNX hybrid and MLX hybrid binaries on those crops so capture is not in the comparison.

GRID is CC BY 4.0 (Cooke, Barker, Cunningham and Shao 2006). Attribution is in `subset.json` and `docs/provenance-register.md`. The grammar is tiny (command, colour, preposition, letter, digit, adverb), so a number here is not a dictation quality claim.

Clips and model symlinks stay local. `references.jsonl` is committed.

```sh
# MouthTracker crop binary, if ops/onnx/fixtures.sh has not already built it
COMILLA_ONNX_DIR=/Volumes/Sandisk/agents/tmp/comilla-onnx bash ops/onnx/fixtures.sh
eval/datasets/vsr-eval-grid/prepare.sh
uv run --no-project --python 3.12 python eval/run.py run --suite vsr-eval-grid --per-clip
```

`prepare.sh` downloads four Sheffield speaker zips (normal-quality MPEG-1, about 1.67 GB total), extracts the 40 listed utterances, crops them with `ops/onnx/crop.swift`, and links the same research-only checkpoints `onnx-parity/prepare.sh` uses. Override the cache with `COMILLA_GRID_DIR`.

| | |
| --- | --- |
| Speakers | s1, s2, s4, s29 (conventional unseen-speaker split) |
| Clips | 40, ten per speaker, covering all four commands / colours / prepositions / adverbs and digits 0-9 |
| Crop | MouthTracker, 88x88 uint8, concatenated `.gray` |
| Transcripts | Sheffield `.align` files, `sil`/`sp` dropped, then `eval/comilla_eval/normalization.py` v1 |
| Provenance | `accepted` (CC BY 4.0). The checkpoint being scored is still research-only. |

The clip id is `{speaker}_{utterance}`, for example `s1_bbaf2n` → "bin blue at f two now". GRID digit words are the spoken forms (`two`, not `2`).

First harness row: `eval/results.jsonl` ts `2026-12-22T13:37:59Z`, `dataset_hash` `a23c6632cdc94cbf80df9f20b44a15b4d019e00826160ff52bdd5d894fcfb6ae`. ONNX hybrid WER 0.600, MLX hybrid WER 0.608, wer_delta -0.0083, argmax 0.996. Research-eval of a research-only checkpoint; not a shipping number.
