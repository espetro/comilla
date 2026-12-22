"""Turn the published checkpoint into what the exporter needs.

    uv run python ops/onnx/convert.py

Writes, next to each other under COMILLA_ONNX_DIR:

    model.pth     the checkpoint with upstream module names, loadable by the upstream network
    model.json    what the exporter needs to know: the vocabulary size and the hashes
    tokens.json   index -> token, 5049 entries, "<blank>" first and "<eos>" last

The published SafeTensors file names its tensors after the serving wrapper ("vsr.encoder.…"),
the upstream network names them after its own modules ("encoder.frontend.…"). Same tensors,
different names: this step renames them and nothing else.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from common import OUT, pinned, sha256, token_list, upstream_name

VOCAB = 5049


def main() -> None:
    weights = pinned("weights", "model.safetensors")
    units = pinned("tokens", "unigram5000_units.txt")

    from safetensors.torch import load_file

    published = load_file(str(weights))
    state = {upstream_name(key): value for key, value in published.items()}
    if len(state) != len(published):
        raise SystemExit("two published tensors map onto the same upstream name")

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
        "checkpoint_sha256": sha256(weights),
        "token_table_sha256": sha256(units),
    }, indent=1), encoding="utf-8")

    print(f"model.pth   {len(state)} tensors")
    print(f"tokens.json {len(tokens)} tokens")
    print(f"model.json  {OUT / 'model.json'}")


if __name__ == "__main__":
    main()
