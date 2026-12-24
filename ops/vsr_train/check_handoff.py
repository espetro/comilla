"""Check that ssl_encoder.pth initialises the fine-tuning model, weight for weight.

    python ops/vsr_train/check_handoff.py AUTO_AVSR_CLONE ssl_encoder.pth

Run with the training interpreter against a clone the driver has patched. Builds
auto_avsr's ModelModule twice with the same seed, with and without the file, and
compares the encoder tensors.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PARTS = ("frontend", "proj_encoder", "encoder")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clone", type=Path)
    parser.add_argument("encoder", type=Path)
    args = parser.parse_args()
    encoder_path = str(args.encoder.resolve())
    sys.path.insert(0, str(args.clone.resolve()))
    os.chdir(args.clone)  # the tokenizer paths are clone-relative

    import torch
    from lightning import ModelModule

    def build(path):
        torch.manual_seed(0)
        return ModelModule(argparse.Namespace(
            modality="video", ctc_weight=0.1, pretrained_model_path=path, transfer_encoder=True
        )).model.state_dict()

    saved = torch.load(encoder_path, map_location="cpu")
    loaded, scratch = build(encoder_path), build(None)
    expected = {k for k in loaded if k.split(".")[0] in PARTS}
    missing, extra = expected - set(saved), set(saved) - expected
    unequal = [k for k in saved if k in loaded and not torch.equal(saved[k], loaded[k])]
    nonfinite = [k for k, v in saved.items() if v.is_floating_point() and not torch.isfinite(v).all()]
    moved = sum(1 for k in saved if k in scratch and not torch.equal(saved[k], scratch[k]))
    print({"saved": len(saved), "expected": len(expected), "missing": len(missing), "extra": len(extra),
           "unequal_after_load": len(unequal), "nonfinite": len(nonfinite), "differ_from_scratch": moved})
    return 0 if not (missing or extra or unequal or nonfinite) and moved else 1


if __name__ == "__main__":
    sys.exit(main())
