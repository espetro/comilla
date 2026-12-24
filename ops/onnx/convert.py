"""Turn a checkpoint into what the exporter needs.

    uv run python ops/onnx/convert.py                      # the published SafeTensors
    uv run python ops/onnx/convert.py --ckpt exp/last.ckpt  # a Lightning training run

Writes, next to each other under COMILLA_ONNX_DIR:

    model.pth     the checkpoint with upstream module names, loadable by the upstream network
    model.json    what the exporter needs to know: the vocabulary size and the hashes
    tokens.json   index -> token, 5049 entries, "<blank>" first and "<eos>" last

The published SafeTensors file names its tensors after the serving wrapper ("vsr.encoder.…"),
the upstream network names them after its own modules ("encoder.frontend.…"). Same tensors,
different names: this step renames them and nothing else.

A Lightning checkpoint from ``ops/vsr_train`` is already in the upstream layout, nested one
level deeper under ``state_dict["model.*"]``. The QAT wrappers reuse the original parameters,
so the same keys survive a quantized run: pass the file straight through and the exported
graph is the trained model, quantized weights included.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from common import OUT, pinned, sha256, token_list, upstream_name

VOCAB = 5049
LIGHTNING_PREFIX = "model."


def from_lightning(ckpt: Path):
    """Extract the upstream E2E state dict from a Lightning checkpoint."""
    import torch

    payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    state = payload.get("state_dict", payload)
    keys = [key for key in state if key.startswith(LIGHTNING_PREFIX)]
    if not keys:
        raise SystemExit(f"{ckpt} has no '{LIGHTNING_PREFIX}*' entries; is it a Lightning checkpoint?")
    return {key[len(LIGHTNING_PREFIX):]: value for key, value in state.items()
            if key.startswith(LIGHTNING_PREFIX)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", type=Path, default=None,
                        help="Lightning checkpoint from a training run; default is the published "
                             "SafeTensors file from Resources/English.json")
    args = parser.parse_args()

    units = pinned("tokens", "unigram5000_units.txt")

    if args.ckpt:
        state = from_lightning(args.ckpt)
        source = sha256(args.ckpt)
        source_kind = "lightning"
    else:
        from safetensors.torch import load_file

        weights = pinned("weights", "model.safetensors")
        published = load_file(str(weights))
        state = {upstream_name(key): value for key, value in published.items()}
        if len(state) != len(published):
            raise SystemExit("two published tensors map onto the same upstream name")
        source = sha256(weights)
        source_kind = "published"

    tokens = token_list(units.read_text(encoding="utf-8"))
    if len(tokens) != VOCAB:
        raise SystemExit(f"the token table has {len(tokens)} entries, expected {VOCAB}")

    import torch

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(state, OUT / "model.pth")
    (OUT / "tokens.json").write_text(json.dumps(tokens, ensure_ascii=False), encoding="utf-8")
    (OUT / "model.json").write_text(json.dumps({
        "vocab_size": VOCAB,
        "tokens": len(tokens),
        "tensors": len(state),
        "source": source_kind,
        "checkpoint_sha256": source,
        "token_table_sha256": sha256(units),
    }, indent=1), encoding="utf-8")

    print(f"model.pth   {len(state)} tensors ({source_kind})")
    print(f"tokens.json {len(tokens)} tokens")
    print(f"model.json  {OUT / 'model.json'}")


if __name__ == "__main__":
    main()
