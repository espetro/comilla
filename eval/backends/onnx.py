#!/usr/bin/env python3
"""ONNX-int8 eval backend: run the compiled `decode` CLI on a .gray clip.

Stdout is the hybrid (0.9 decoder_step + 0.1 CTC) transcript. Pass
COMILLA_EVAL_DECODE_MODE=beam to keep the CTC-only beam. The CLI's
COMILLA_EVAL sidecar on stderr is forwarded unchanged. Research-only
checkpoint; not a shipping quality number.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import decode_bin, decoder_step, onnx_model, tokens  # noqa: E402


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: onnx.py <clip.gray>", file=sys.stderr)
        return 2
    clip = Path(argv[1])
    mode = os.environ.get("COMILLA_EVAL_DECODE_MODE", "hybrid")
    cmd = [
        str(decode_bin()),
        "--model",
        str(onnx_model()),
        "--tokens",
        str(tokens()),
        "--input",
        str(clip),
        "--mode",
        mode,
        "--eval",
    ]
    if mode == "hybrid":
        cmd.extend(["--decoder", str(decoder_step())])
    env = os.environ.copy()
    completed = subprocess.run(cmd, env=env)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
