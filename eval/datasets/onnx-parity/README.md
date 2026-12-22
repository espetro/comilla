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

Two follow-ups before treating WER as more than a two-clip smoke:

1. Wire the M1.1 `decoder_step` graph into the ONNX beam so the candidate is the same hybrid as MLX. CTC-only beam failed this gate.
2. A labeled LRS3 / GRID held-out set. Earlier local checks used 20 English LRS3 clips (`docs/evaluation.md`); the public pointer is [mattymchen/lrs3-test](https://huggingface.co/datasets/mattymchen/lrs3-test). LRS3 is research-only and the download is large, so this run was not fetched here. GRID is CC BY 4.0 bootstrap-scale (toy grammar).

Command once labeled 88x88 `.gray` crops exist:

```sh
# after dropping labeled 88x88 .gray files into clips/ and rows into references.jsonl
uv run --no-project --python 3.12 python eval/run.py run --suite onnx-mlx-parity --per-clip
```

Checkpoints stay outside git. The suite hashes whatever `prepare.sh` linked.
