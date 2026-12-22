#!/bin/bash
# Copy local research-only mouth crops and symlink the checkpoints the M1.4
# suite hashes. Does not download anything.
#
#     eval/datasets/onnx-parity/prepare.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$here/clips" "$here/models"

onnx_dir=${COMILLA_ONNX_DIR:-/Volumes/Sandisk/agents/tmp/comilla-onnx}
if [[ ! -d $onnx_dir/fixtures ]]; then
    onnx_dir=${HOME}/.cache/comilla-onnx
fi
spike=/tmp/avsr-spike

copy_clip() {
    local src=$1 dest=$2
    if [[ -f $src ]]; then
        cp -c "$src" "$here/clips/$dest"
        echo "clip $dest ($(wc -c < "$src" | tr -d ' ') bytes)"
    fi
}

copy_clip "$onnx_dir/fixtures/english.gray" english.gray
copy_clip "$onnx_dir/fixtures/face.gray" face.gray

link_model() {
    local src=$1 dest=$2
    if [[ -f $src ]]; then
        ln -sfn "$src" "$here/models/$dest"
        echo "model $dest -> $src"
    fi
}

link_model "$onnx_dir/encoder_ctc.int8.onnx" encoder_ctc.int8.onnx
if [[ ! -e $here/models/encoder_ctc.int8.onnx ]]; then
    link_model "$spike/lipread_ctc_comilla.int8.onnx" encoder_ctc.int8.onnx
fi
link_model "$onnx_dir/tokens.json" tokens.json
if [[ ! -e $here/models/tokens.json ]]; then
    link_model "$spike/tokens.json" tokens.json
fi

mlx=${COMILLA_EVAL_MLX_MODEL:-$HOME/Library/Application Support/Comilla/Models/english-v1/en}
link_model "${mlx}.safetensors" en.safetensors
link_model "${mlx}.txt" en.txt

if [[ ! -f $here/clips/english.gray ]]; then
    echo "english.gray is missing. Run: COMILLA_ONNX_DIR=$onnx_dir bash ops/onnx/fixtures.sh" >&2
    exit 1
fi
echo "ready: $here/clips"
