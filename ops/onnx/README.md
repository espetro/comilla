# The ONNX pipeline

Exports the English encoder as ONNX, quantises it for shipping, and checks the result against
PyTorch.

The model is the one the Mac app already runs, in its published form: the SafeTensors checkpoint
that `Resources/English.json` pins, and the network definition from the upstream Auto-AVSR
repository. Nothing is vendored and nothing is written by hand from the checkpoint; the graph is
built by PyTorch's exporter and shrunk by onnxruntime's quantiser.

The output is a research-only derivative: the checkpoint descends from the LRS2, LRS3, VoxCeleb2
and AVSpeech training data, so it is labelled as such wherever it is distributed.

## What comes out

    input   video      float32  [1, 1, T, 88, 88]  normalised mouth crops
    output  log_probs  float32  [T, 5049]          log-probabilities, one row per frame

`T` is dynamic, up to 500 frames (20 s at 25 fps). The app caps utterances at 400 frames. The
crops are the app's own: 88x88 grayscale, upright and unmirrored, normalised as
`(x / 255 - 0.421) / 0.165`.

Decoding is greedy CTC in Python: take the best token per frame, collapse the repeats, drop the
blanks. The token table is `tokens.json`, 5049 entries, `<blank>` first and `<eos>` last.

## Running it

Python 3.11, with `uv`:

    cd ops/onnx
    uv sync
    uv run python convert.py     # the checkpoint -> model.pth, model.json, tokens.json
    uv run python export.py      # the FP32 graph, checked against PyTorch
    uv run python quantize.py    # the INT8 graph
    uv run python regress.py     # PyTorch against both graphs, with the gates

Everything lands in `COMILLA_ONNX_DIR` (default `~/.cache/comilla-onnx`): the downloads, the
upstream checkout, the checkpoint, the two graphs and the reports. Set the variable to put it on
another disk.

The speech clips the regression checks need are made by `fixtures.sh` (macOS only: it uses the
app's own `MouthTracker`):

    COMILLA_ONNX_DIR=~/.cache/comilla-onnx bash ops/onnx/fixtures.sh

## The steps

**convert.py** renames the published tensors to the upstream module names. The checkpoint calls
the video front-end `encoder.frontend.*` and the projection `encoder.embed.0.*`; the upstream
network calls them `frontend.*` and `proj_encoder.*`. Everything else keeps its name. The result
loads into the upstream network with nothing missing and nothing unexpected.

**export.py** exports the video front-end, the conformer encoder and the CTC head as one graph,
then checks it against PyTorch at three utterance lengths. The check is the point of the step: a
graph that does not match the weights is not the model, whatever its size.

The relative-position table of the encoder holds 9999 rows and only the rows within the longest
window are ever read. The export trims it to 999 rows first, keeping the centre row in place, so
the relative positions the attention sees do not change.

**quantize.py** shrinks the graph in three passes:

* the conformer block's 24 one-by-one convolutions are rewritten as matrix multiplications, so
  they can use the same quantised path as every other linear layer;
* the matrix multiplications with a constant weight become dynamic int8: int8 weights per channel,
  activations quantised at run time. The attention's QK and AV products have no constant weight
  and stay FP32;
* the dense convolutions of the visual front-end (the 3D stem and the ResNet trunk) are stored as
  FP16 with a cast back to FP32. The runtime folds the cast when it loads the graph, so the
  arithmetic stays FP32 and only the file gets smaller.

Only standard ONNX operators are used: no contrib op, so the graph loads in onnxruntime,
onnxruntime-web and anything else that speaks opset 17.

**regress.py** runs PyTorch, the FP32 graph and the INT8 graph on the same inputs and gates the
differences: at most 5e-3 of drift and at least 99% frame agreement for the FP32 graph, at least
95% for the INT8 graph, and under 220 MB. The report is written to `regression.json`.

## Measured

On an Apple silicon Mac, Python 3.11, torch 2.8.0, onnx 1.24.0, onnxruntime 1.32.0:

| graph | size | against PyTorch |
|---|---|---|
| FP32 | 747.1 MB | 100% frame agreement, drift up to 1.6e-03 |
| INT8 | 203.4 MB | 99.73% mean frame agreement on the speech clips |

The INT8 graph is bit-identical to the reference INT8 build of the same recipe on every input
tested, and the FP32 graph matches the reference FP32 graph to 4e-05 at T=37.

## What is not here

* The attention decoder and beam search. They stay in Python; the graph is the encoder and the
  CTC head, which is what the app runs.
* Any word error rate. Recognition quality comes from the evaluation harness
  (`docs/evaluation.md`), never from a script in this folder.

## Licences

The upstream network definition is Apache-2.0 (`mpc001/auto_avsr`, commit
`182b62837773ab01052d4ac21ef1d2203ea7d267`, the same commit `Resources/English.json` pins for the
token table). It is fetched into the cache, not copied into this repository. The checkpoint is
fetched from the URL in `Resources/English.json` and verified against the SHA-256 in the same
file.

The exported weights are a research-only derivative of the LRS2, LRS3, VoxCeleb2 and AVSpeech
training data. See `Resources/Licenses/AutoAVSR.txt`.
