"""Greedy-decode smoke test for a comilla auto_avsr MPS checkpoint.

Loads a Lightning ``.ckpt`` written by ``ops/mps/train_local.py`` into the pinned
auto_avsr ``ModelModule``, runs the val split through the same
``DataModule.val_dataloader`` preprocessing the trainer used, and greedily
decodes each clip through frontend -> proj_encoder -> encoder -> CTC head.

This is the void-training guard applied to checkpoints: it asserts the decoded
token ids are finite, in-vocabulary, non-empty and not a single repeated token.
It says nothing about recognition quality; at proof scale the model is expected
to produce near-chance text. WER belongs to the eval harness.

    /Volumes/Sandisk/agents/tmp/comilla-mps/.venv/bin/python ops/mps/decode_smoke.py \
        --auto-avsr /Volumes/Sandisk/agents/tmp/comilla-onnx/auto_avsr \
        --data-root /Volumes/Sandisk/agents/tmp/comilla-vsr-autoavsr-v2 \
        --ckpt /Volumes/Sandisk/agents/tmp/comilla-mps/exp/vsr-mps-e2e/last.ckpt
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KERNEL_PATH = REPO / "ops" / "kaggle" / "vsr-train" / "kernel.py"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Greedy CTC decode smoke for an auto_avsr ckpt")
    parser.add_argument("--auto-avsr", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--val-file", default=None, help="defaults to the discovered val CSV")
    parser.add_argument("--max-clips", type=int, default=5)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    fork = args.auto_avsr
    sys.path.insert(0, str(fork))

    import torch

    spec = importlib.util.spec_from_file_location("vsr_kaggle_kernel", KERNEL_PATH)
    kernel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernel)

    labels = kernel.discover_label_files(args.data_root)
    val_file = args.val_file or labels.get("val")
    if not val_file:
        raise SystemExit("no val label file discovered under " + str(args.data_root / "labels"))

    module_args = Namespace(
        modality="video",
        root_dir=str(args.data_root),
        train_file=labels.get("train") or val_file,
        val_file=val_file,
        test_file=labels.get("test") or val_file,
        max_frames=1000,
        decode_snr_target=999999,
        ctc_weight=0.1,
        lr=2e-4,
        weight_decay=0.03,
        warmup_epochs=0,
        max_epochs=1,
        num_nodes=1,
        gpus=1,
        exp_dir="",
        exp_name="decode-smoke",
        group_name=None,
        pretrained_model_path=None,
        transfer_frontend=False,
        transfer_encoder=False,
        slurm_job_id=0,
        debug=False,
    )

    from datamodule.data_module import DataModule
    from datamodule.transforms import TextTransform
    from lightning import ModelModule

    module = ModelModule(module_args)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    state = {k.removeprefix("model."): v for k, v in state.items() if k.startswith("model.")}
    missing, unexpected = module.model.load_state_dict(state, strict=False)
    if unexpected:
        raise SystemExit(f"unexpected checkpoint keys: {unexpected[:5]}")
    print(f"loaded {args.ckpt.name}: epoch={ckpt.get('epoch')} step={ckpt.get('global_step')} "
          f"missing={len(missing)}")

    module.model.eval()
    dataloader = DataModule(module_args, train_num_buckets=8).val_dataloader()
    text_transform = TextTransform()
    token_list = text_transform.token_list
    odim = len(token_list)
    blank, eos = 0, odim - 1

    results = []
    failures = []
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if batch_idx >= args.max_clips:
                break
            inputs = batch["inputs"]
            targets = batch["targets"]
            feats = module.model.frontend(inputs)
            feats = module.model.proj_encoder(feats)
            enc, _ = module.model.encoder(feats, None)
            logits = module.model.ctc.ctc_lo(module.model.ctc.dropout(enc))
            if not torch.isfinite(logits).all():
                failures.append(f"batch {batch_idx}: non-finite logits")
                continue
            logp = torch.log_softmax(logits, dim=-1)
            for row, tgt in zip(logp, targets):
                greedy = row.argmax(dim=-1).tolist()
                collapsed = [t for i, t in enumerate(greedy) if i == 0 or t != greedy[i - 1]]
                ids = [t for t in collapsed if t not in (blank, eos) and 0 <= t < odim]
                oov = [t for t in collapsed if not (0 <= t < odim)]
                tgt_ids = [int(t) for t in torch.as_tensor(tgt).reshape(-1).tolist() if int(t) >= 0]
                decoded = text_transform.post_process(torch.tensor(ids)).strip()
                overlap = len(set(ids) & set(tgt_ids)) / max(len(set(tgt_ids)), 1)
                rec = {
                    "clip": batch_idx,
                    "frames": int(row.shape[0]),
                    "target_tokens": len(tgt_ids),
                    "decoded_tokens": len(ids),
                    "unique_tokens": len(set(ids)),
                    "oov_tokens": len(oov),
                    "target_overlap": round(overlap, 3),
                    "decoded_text": decoded[:120],
                }
                results.append(rec)
                if not ids:
                    failures.append(f"batch {batch_idx}: empty decode")
                if len(set(ids)) < 2:
                    failures.append(f"batch {batch_idx}: degenerate single-token decode {ids[:5]}")
                if oov:
                    failures.append(f"batch {batch_idx}: {len(oov)} out-of-vocab ids")

    out = {
        "ckpt": str(args.ckpt),
        "val_file": val_file,
        "odim": odim,
        "clips": results,
        "failures": failures,
        "verdict": "PASS" if results and not failures else "FAIL",
    }
    print(json.dumps(out, indent=2))
    return 0 if out["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
