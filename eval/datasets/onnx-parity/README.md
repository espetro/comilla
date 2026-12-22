# onnx-mlx-parity dataset (M1.4)

Mouth-crop clips for the ONNX-vs-MLX runtime-parity suite. The suite scores compiled binaries on the same 88x88 grayscale frames so capture is not in the comparison.

Clips and model symlinks are local. They are research-only and are not committed. `prepare.sh` copies whatever `ops/onnx/fixtures.sh` already made and links the int8 graph plus the MLX English pack.

```sh
# crops, if they are not already in COMILLA_ONNX_DIR/fixtures
COMILLA_ONNX_DIR=/Volumes/Sandisk/agents/tmp/comilla-onnx bash ops/onnx/fixtures.sh
eval/datasets/onnx-parity/prepare.sh
```

| Clip | Source | Frames | Reference | What it scores |
| --- | --- | --- | --- | --- |
| `english.gray` | MultiVSR sample `GBfc471SoSo-00000.mp4` | 100 | published GT: "So this is part of the Paradise Papers that came out this weekend" | WER, argmax, T=37/73 |
| `face.gray` | TorchAudio AVSR `original.gif` | 186 | none found (empty row) | argmax, T=37/73/151. Not corpus WER |

The English transcript is the MultiVSR README ground truth, not a model output. The face clip has no independent published transcript in this repo, so its reference is empty and the harness keeps it out of corpus WER.

## What is not here

The labeled GRID follow-up lives in `eval/datasets/vsr-eval-grid/` (40 sentences, speakers 1/2/4/29, CC BY 4.0). This two-clip suite stays as the original M1.4 smoke; it is not replaced. LRS3 remains research-only and is not in this set.

The ONNX candidate is now `--mode hybrid` (`0.9 · decoder_step + 0.1 · CTC`). CTC-only beam remains `--mode beam`.

Command once labeled 88x88 `.gray` crops exist:

```sh
# after dropping labeled 88x88 .gray files into clips/ and rows into references.jsonl
uv run --no-project --python 3.12 python eval/run.py run --suite onnx-mlx-parity --per-clip
```

Checkpoints stay outside git. The suite hashes whatever `prepare.sh` linked.
