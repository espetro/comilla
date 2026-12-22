#!/usr/bin/env bash
# Rebuilds models/*.onnx from Google's official face_landmarker.task.
# tf2onnx output is not byte-reproducible, so after running this, compare numerically and update
# the SHA-256 pins in src/landmarks.rs.
set -euo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
url=https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

curl -sSfL -o "$work/face_landmarker.task" "$url"
(cd "$work" && shasum -a 256 -c "$here/scripts/upstream.sha256" --ignore-missing)
unzip -q "$work/face_landmarker.task" face_detector.tflite face_landmarks_detector.tflite -d "$work"
(cd "$work" && shasum -a 256 -c "$here/scripts/upstream.sha256")

for model in face_detector face_landmarks_detector; do
  (cd "$work" && uv run --no-project --python 3.11 --with 'tensorflow==2.15.*' \
    --with 'tf2onnx==1.16.1' --with 'onnx==1.16.*' --with 'numpy<2' \
    python -P -m tf2onnx.convert --opset 17 --tflite "$model.tflite" --output "$here/models/$model.onnx")
done

(cd "$work" && uv run --no-project --python 3.11 --with 'tensorflow==2.15.*' \
  --with 'onnxruntime==1.20.*' --with 'numpy<2' \
  python -P "$here/scripts/check_conversion.py" "$work" "$here/models")
shasum -a 256 "$here"/models/*.onnx
