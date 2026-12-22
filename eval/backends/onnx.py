#!/usr/bin/env python3
"""ONNX-int8 eval backend: run the compiled `decode` CLI on a .gray clip.

Stdout is the beam transcript. The CLI's COMILLA_EVAL sidecar on stderr is
forwarded unchanged. Research-only checkpoint; not a shipping quality number.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import decode_bin, onnx_model, tokens  # noqa: E402


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: onnx.py <clip.gray>", file=sys.stderr)
        return 2
    clip = Path(argv[1])
    cmd = [
        str(decode_bin()),
        "--model",
        str(onnx_model()),
        "--tokens",
        str(tokens()),
        "--input",
        str(clip),
        "--mode",
        "beam",
        "--eval",
    ]
    env = os.environ.copy()
    completed = subprocess.run(cmd, env=env)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
