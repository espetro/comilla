#!/bin/bash
# Type-checks tools/vsr_data and ops/vsr_train; scope and exclusions are in pyrefly.toml.
set -euo pipefail
cd "$(dirname "$0")/.."
exec uv run --no-project --isolated --python 3.12 \
    --with pyrefly==1.5.3 --with mediapipe==1.5.0 --with 'numpy>=2,<3' --with 'sentencepiece>=0.2,<0.3' \
    pyrefly check "$@"
