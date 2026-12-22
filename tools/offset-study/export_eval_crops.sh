#!/bin/bash
# Export MediaPipe-path eval crops: run capture-landmarks on each source clip
# and collect the 25 fps 88x88 crops.gray files under the eval clip-id names.
#
#   tools/offset-study/export_eval_crops.sh <clips-dir-with-videos> <out-dir>
#
# <clips-dir-with-videos> holds one video per clip named <clip-id>.<ext>
# (e.g. the GRID s1_bbaf2n.mpg files). <out-dir> gets <clip-id>.gray in the
# eval .gray contract (concatenated 88x88 uint8 frames). The capture-landmarks
# binary is built with `forge build --release` inside crates/capture.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
videos=${1:?usage: export_eval_crops.sh <videos-dir> <out-dir>}
out=${2:?usage: export_eval_crops.sh <videos-dir> <out-dir>}
bin=${COMILLA_CAPTURE_LANDMARKS:-$repo/crates/capture/target/release/capture-landmarks}

if [[ ! -x $bin ]]; then
    echo "capture-landmarks not built; run forge build --release in crates/capture" >&2
    exit 1
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$out"

shopt -s nullglob
for video in "$videos"/*; do
    id=$(basename "$video")
    id=${id%.*}
    dest="$out/$id.gray"
    if [[ -f $dest ]]; then
        continue
    fi
    "$bin" "$video" "$work/$id" >/dev/null
    crops="$work/$id/crops.gray"
    size=$(stat -f%z "$crops")
    if [[ $((size % 7744)) -ne 0 || $size -eq 0 ]]; then
        echo "$id: $size bytes is not a whole number of 88x88 frames" >&2
        exit 1
    fi
    cp "$crops" "$dest"
    echo "$id -> $dest ($((size / 7744)) frames)"
done
