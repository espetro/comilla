#!/usr/bin/env bash
# Post-training pipeline for a local MPS auto_avsr run: wait for the training
# job, convert the final checkpoint through ops/onnx, refresh the app's model
# directory, and score the vsr-youtube-test suite through eval/run.py.
#
# Usage: TRAIN_JOB=507 ops/mps/post_train.sh
# Runs as a coordinate job; every heavy step already lives behind the queue.
set -euo pipefail

REPO=/Users/josocjoq/Documents/prjcts/_own/comilla
TRAIN_JOB=${TRAIN_JOB:-507}
CKPT_DIR=${CKPT_DIR:-/Volumes/Sandisk/agents/tmp/comilla-mps/exp-v1/vsr-mps-v1}
UNITS=${UNITS:-/Volumes/Sandisk/agents/tmp/comilla-vsr-autoavsr/labels/unigram5000_units.txt}
ONNX_DIR=${ONNX_DIR:-/Volumes/Sandisk/agents/tmp/comilla-onnx-final}
APP_MODELS=${APP_MODELS:-"$HOME/Library/Application Support/Comilla/Models/onnx-en-v1"}
DECODE=${DECODE:-/Volumes/Sandisk/agents/rust-target/comilla/release/decode}
STATUS_FILE=${STATUS_FILE:-/Volumes/Sandisk/agents/tmp/comilla-post-train.status}

say() { echo "[$(date +%H:%M:%S)] $*"; }

# 1. Wait for the training job to reach a terminal state.
while :; do
    st=$(coordinate status "$TRAIN_JOB" | python3 -c 'import json,sys;print(json.load(sys.stdin)["status"])')
    case "$st" in
        done|failed|cancelled) break ;;
    esac
    sleep 120
done
say "train job $TRAIN_JOB finished: $st"
if [ "$st" != "done" ]; then
    say "FAIL: training did not finish cleanly ($st); aborting"
    echo "failed: train job $st" > "$STATUS_FILE"
    exit 1
fi

CKPT="$CKPT_DIR/last.ckpt"
[ -f "$CKPT" ] || CKPT=$(ls -t "$CKPT_DIR"/epoch=*.ckpt 2>/dev/null | head -1)
[ -n "${CKPT:-}" ] && [ -f "$CKPT" ] || { say "FAIL: no checkpoint in $CKPT_DIR"; exit 1; }
say "checkpoint: $CKPT"

# 2. ONNX pipeline into a fresh directory.
export COMILLA_ONNX_DIR="$ONNX_DIR"
mkdir -p "$ONNX_DIR"
cd "$REPO/ops/onnx"
say "convert"
uv run python convert.py --ckpt "$CKPT" --units "$UNITS"
say "export"
uv run python export.py
say "quantize"
uv run python quantize.py
say "expose_memory"
uv run python expose_memory.py
say "export_decoder"
uv run python export_decoder.py
say "bench_decoder"
uv run python bench_decoder.py || say "bench_decoder reported issues; continuing"

# 3. Point the app's model directory and the eval suite's model dir at the
# new graphs. The suite env pins COMILLA_EVAL_MODEL_PATH/DECODER into
# eval/datasets/vsr-youtube-test/models, so both must be repointed.
MODELS_DIR="$REPO/eval/datasets/vsr-youtube-test/models"
for dir in "$APP_MODELS" "$MODELS_DIR"; do
    for f in encoder_ctc.int8.onnx encoder_ctc.int8.with_memory.onnx tokens.json decoder_step.onnx; do
        if [ -f "$ONNX_DIR/$f" ]; then
            ln -sfn "$ONNX_DIR/$f" "$dir/$f"
            say "model link: $dir/$f -> $ONNX_DIR/$f"
        else
            say "WARN: $ONNX_DIR/$f missing; $dir keeps previous link"
        fi
    done
done
# The suite decodes encoder_ctc.int8.onnx (no memory output needed for beam).
[ -f "$ONNX_DIR/encoder_ctc.onnx" ] && ln -sfn "$ONNX_DIR/encoder_ctc.onnx" "$MODELS_DIR/encoder_ctc.onnx" || true

# 4. Score through the eval harness only.
cd "$REPO"
export COMILLA_EVAL_DECODE="$DECODE"
say "eval vsr-youtube-test"
uv run --no-project --python 3.12 python eval/run.py run --suite vsr-youtube-test

say "DONE"
echo "done: $(date -u +%FT%TZ) onnx=$ONNX_DIR" > "$STATUS_FILE"
