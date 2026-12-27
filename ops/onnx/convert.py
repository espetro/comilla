"""Turn a checkpoint into what the exporter needs.

    uv run python ops/onnx/convert.py                      # the published SafeTensors
    uv run python ops/onnx/convert.py --ckpt exp/last.ckpt --units labels/unigram5000_units.txt

Writes, next to each other under COMILLA_ONNX_DIR:

    model.pth     the checkpoint with upstream module names, loadable by the upstream network
    model.json    what the exporter needs to know: the vocabulary size and the hashes
    tokens.json   index -> token, "<blank>" first and "<eos>" last

The published SafeTensors file names its tensors after the serving wrapper ("vsr.encoder.…"),
the upstream network names them after its own modules ("encoder.frontend.…"). Same tensors,
different names: this step renames them and nothing else.

A Lightning checkpoint from ``ops/vsr_train`` (comilla-vsr repo) is already in the upstream layout, nested one
level deeper under ``state_dict["model.*"]``. The QAT wrappers reuse the original parameters,
so the same keys survive a quantized run: pass the file straight through and the exported
graph is the trained model, quantized weights included.

A trained checkpoint carries its own vocabulary: the CTC head's output width is the token
count including blank and end-of-sequence, and the pieces come from the SentencePiece units
file the run trained against (``--units``). The published model's 5049-token table does not
describe a scratch run, so ``--ckpt`` refuses to guess and requires the file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from common import OUT, pinned, sha256, token_list, upstream_name

PUBLISHED_VOCAB = 5049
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


def vocab_size(state) -> int:
    """The token count the checkpoint was trained for, from its CTC head."""
    weight = state.get("ctc.ctc_lo.weight")
    if weight is None:
        raise SystemExit("the checkpoint has no ctc.ctc_lo.weight; cannot read its vocabulary")
    return int(weight.shape[0])


def token_table(units_text: str, expected: int) -> list[str]:
    """tokens.json content; refuses a units file that does not match the checkpoint."""
    tokens = token_list(units_text)
    if len(tokens) != expected:
        raise SystemExit(f"the units file yields {len(tokens)} tokens, the checkpoint has "
                         f"{expected}; pass the units file the run trained against")
    return tokens


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", type=Path, default=None,
                        help="Lightning checkpoint from a training run; default is the published "
                             "SafeTensors file from Resources/English.json")
    parser.add_argument("--units", type=Path, default=None,
                        help="SentencePiece units file the training run used; required with "
                             "--ckpt, ignored for the published model")
    args = parser.parse_args()

    if args.ckpt and args.units is None:
        raise SystemExit("--ckpt needs --units: the training vocabulary is not the "
                         "published 5049-token table")

    if args.ckpt:
        state = from_lightning(args.ckpt)
        vocab = vocab_size(state)
        tokens = token_table(args.units.read_text(encoding="utf-8"), vocab)
        units = args.units
        source = sha256(args.ckpt)
        source_kind = "lightning"
    else:
        from safetensors.torch import load_file

        weights = pinned("weights", "model.safetensors")
        published = load_file(str(weights))
        state = {upstream_name(key): value for key, value in published.items()}
        if len(state) != len(published):
            raise SystemExit("two published tensors map onto the same upstream name")
        vocab = PUBLISHED_VOCAB
        tokens = token_list(pinned("tokens", "unigram5000_units.txt").read_text(encoding="utf-8"))
        if len(tokens) != vocab:
            raise SystemExit(f"the token table has {len(tokens)} entries, expected {vocab}")
        units = pinned("tokens", "unigram5000_units.txt")
        source = sha256(weights)
        source_kind = "published"

    import torch

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(state, OUT / "model.pth")
    (OUT / "tokens.json").write_text(json.dumps(tokens, ensure_ascii=False), encoding="utf-8")
    (OUT / "model.json").write_text(json.dumps({
        "vocab_size": vocab,
        "tokens": len(tokens),
        "tensors": len(state),
        "source": source_kind,
        "checkpoint_sha256": source,
        "token_table_sha256": sha256(units),
        "units": str(units),
    }, indent=1), encoding="utf-8")

    print(f"model.pth   {len(state)} tensors ({source_kind})")
    print(f"tokens.json {len(tokens)} tokens (vocab {vocab})")
    print(f"model.json  {OUT / 'model.json'}")


if __name__ == "__main__":
    main()
