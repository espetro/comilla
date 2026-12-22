"""Locate local M1.4 binaries and research-only checkpoints.

The harness scores compiled artifacts. These helpers only resolve paths so the
suite JSON does not bake in a machine-specific layout. Override any of them
with the matching COMILLA_EVAL_* environment variable.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HOME = Path.home()
SANDisk_ONNX = Path("/Volumes/Sandisk/agents/tmp/comilla-onnx")
SPIKE = Path("/tmp/avsr-spike")
CACHE = Path(os.environ.get("COMILLA_ONNX_DIR", HOME / ".cache/comilla-onnx"))


def _first_file(*candidates: Path) -> Path | None:
    for path in candidates:
        if path and path.is_file():
            return path
    return None


def _first_executable(*candidates: Path) -> Path | None:
    for path in candidates:
        if path and path.is_file() and os.access(path, os.X_OK):
            return path
    return None


def onnx_model() -> Path:
    env = os.environ.get("COMILLA_EVAL_ONNX_MODEL") or os.environ.get("COMILLA_EVAL_MODEL_PATH")
    if env:
        return Path(env)
    found = _first_file(
        SANDisk_ONNX / "encoder_ctc.int8.onnx",
        SPIKE / "lipread_ctc_comilla.int8.onnx",
        CACHE / "encoder_ctc.int8.onnx",
    )
    if found is None:
        raise FileNotFoundError(
            "no ONNX-int8 graph found; set COMILLA_EVAL_ONNX_MODEL or run ops/onnx"
        )
    return found


def tokens() -> Path:
    env = os.environ.get("COMILLA_EVAL_TOKENS_PATH")
    if env:
        return Path(env)
    model = onnx_model()
    found = _first_file(model.parent / "tokens.json", SANDisk_ONNX / "tokens.json", SPIKE / "tokens.json")
    if found is None:
        raise FileNotFoundError("no tokens.json next to the ONNX graph; set COMILLA_EVAL_TOKENS_PATH")
    return found


def mlx_model_prefix() -> Path:
    env = os.environ.get("COMILLA_EVAL_MLX_MODEL")
    if env:
        return Path(env)
    candidates = [
        HOME / "Library/Application Support/Comilla/Models/english-v1/en",
        REPO / ".build/Comilla.app/Contents/Resources/Models/en",
        REPO / ".build/models/en",
    ]
    for prefix in candidates:
        if prefix.with_suffix(".safetensors").is_file() and prefix.with_suffix(".txt").is_file():
            return prefix
    raise FileNotFoundError(
        "no MLX English pack found; set COMILLA_EVAL_MLX_MODEL to the en prefix (no extension)"
    )


def decode_bin() -> Path:
    env = os.environ.get("COMILLA_EVAL_DECODE")
    if env:
        return Path(env)
    cargo = os.environ.get("CARGO_TARGET_DIR")
    found = _first_executable(
        Path(cargo) / "release/decode" if cargo else Path(),
        REPO / "crates/decode/target/release/decode",
        REPO / ".build/decode",
    )
    if found is None:
        raise FileNotFoundError(
            "decode CLI not built; set COMILLA_EVAL_DECODE or forge build --release --bin decode"
        )
    return found


def lipread_bin() -> Path:
    env = os.environ.get("COMILLA_EVAL_LIPREAD")
    if env:
        return Path(env)
    found = _first_executable(
        REPO / ".build/lipread",
        REPO / ".build/Comilla.app/Contents/MacOS/lipread",
        Path("/Volumes/Sandisk/agents/tmp/comilla-m14/lipread"),
    )
    if found is None:
        raise FileNotFoundError(
            "lipread helper not built; set COMILLA_EVAL_LIPREAD or compile Engine/*.cpp"
        )
    return found
