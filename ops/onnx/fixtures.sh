#!/bin/bash
# Mouth-crop clips for regress.py. macOS only: it uses the app's own MouthTracker.
#
#     ops/onnx/fixtures.sh
#
# Writes COMILLA_ONNX_DIR/fixtures/*.gray, one file per clip: raw 88x88 grayscale bytes, one
# frame after another. The clips are the public ones Scripts/test.sh already downloads.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${COMILLA_ONNX_DIR:-$HOME/.cache/comilla-onnx}/fixtures
mkdir -p "$out/source"

if [[ ! -x "$out/crop" ]]; then
    swiftc -O -parse-as-library "$root/Sources/Comilla/MouthTracker.swift" "$here/crop.swift" \
        -o "$out/crop"
fi

fetch() {  # name url sha256
    local file="$out/source/${2##*/}"
    if [[ ! -f $file ]]; then
        curl --retry 3 -fLsS --proto '=https' "$2" -o "$file.part"
        mv "$file.part" "$file"
    fi
    printf '%s  %s\n' "$3" "$file" | shasum -a 256 -c - >/dev/null
}

clip() {  # name url sha256
    fetch "$@"
    local base="$out/source/${2##*/}"
    # The tracker needs the frames at 25 fps; the GIF is not, so it goes through FFmpeg first.
    local movie="$base"
    if [[ $base == *.gif ]]; then
        movie="$out/source/$1.mp4"
        ffmpeg -loglevel error -y -i "$base" -an -vf fps=25 -pix_fmt yuv420p "$movie"
    fi
    "$out/crop" "$movie" "$out/$1.gray"
}

clip face https://download.pytorch.org/torchaudio/doc-assets/avsr/original.gif \
    69731af86cd2d5887d2e031f52887d6458dffd3151684e183830ca662b087034
clip english https://raw.githubusercontent.com/Sindhu-Hegde/multivsr/af28d8c4b687ee7e41942732eb240e0cdfff3ccd/samples/GBfc471SoSo-00000.mp4 \
    7064ecbd32964576a3169a4e01ee10d170f458217a1a0c47cfc820d57ad96986

echo "fixtures in $out"
