#!/bin/sh
# Crop one transfer unit on the overflow host. Foreground only: run from an Orca
# terminal or a coordinate job. Never nohup.
set -eu
CLONE_DIR="${CLONE_DIR:-/tmp/comilla-crop}"
UNIT_DIR="${UNIT_DIR:-/tmp/vsr-pro-unit}"
CROP_DIR="${CROP_DIR:-/tmp/vsr-pro-crops}"
MODEL_CACHE="${MODEL_CACHE:-$HOME/.cache/comilla}"

[ -f "$CLONE_DIR/tools/vsr_data/crop_video.py" ] || {
  printf 'run_crop: clone %s first\n' "$CLONE_DIR" >&2
  exit 1
}
[ -f "$UNIT_DIR/manifest.jsonl" ] || {
  printf 'run_crop: %s is not a unit\n' "$UNIT_DIR" >&2
  exit 1
}

mkdir -p "$CROP_DIR"
cd "$CLONE_DIR"
# /usr/bin/time -l prints peak RSS on Darwin.
/usr/bin/time -l uv run --no-project --python 3.12 \
  tools/vsr_data/crop_video.py \
  "$UNIT_DIR/manifest.jsonl" "$CROP_DIR" \
  --register "$UNIT_DIR/REGISTER.md" \
  --model-cache "$MODEL_CACHE" \
  --shard 0/1
