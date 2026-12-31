# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface_hub>=0.26", "torch>=2.4"]
# ///
"""Load one MIT/Apache VSR checkpoint and print tensor names. No training.

    HF_HOME=/Volumes/sddhub/agents/cache/huggingface uv run ops/vsr_train/apache_smoke.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files, model_info

HF_HOME = Path(os.environ.get("HF_HOME", "/Volumes/sddhub/agents/cache/huggingface"))
CANDIDATES = (
    ("RecoVox/autoavsr-lrs3-checkpoint", None),
    ("enactic/japanese-avhubert-base", None),
)


def pick_weight(repo: str) -> str | None:
    names = list_repo_files(repo)
    prefer = [n for n in names if n.endswith((".pt", ".pth", ".ckpt", ".bin", ".safetensors"))]
    prefer = [n for n in prefer if "optimizer" not in n.lower()]
    if not prefer:
        return None
    prefer.sort(key=lambda n: (0 if n.endswith((".pt", ".pth", ".ckpt")) else 1, len(n)))
    return prefer[0]


def load_torch(path: Path) -> dict:
    import torch

    blob = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(blob, dict) and "state_dict" in blob:
        blob = blob["state_dict"]
    if not isinstance(blob, dict):
        return {"type": type(blob).__name__, "path": str(path)}
    keys = list(blob.keys())[:40]
    shapes = {}
    for key in keys:
        value = blob[key]
        shapes[key] = list(getattr(value, "shape", []))
    return {"path": str(path), "n_tensors": len(blob), "sample": shapes}


def smoke_repo(repo: str) -> dict:
    info = model_info(repo)
    license_id = getattr(info.cardData, "license", None) if info.cardData else None
    if isinstance(info.cardData, dict):
        license_id = info.cardData.get("license", license_id)
    weight = pick_weight(repo)
    result = {"repo": repo, "license": license_id, "weight": weight}
    if not weight:
        result["status"] = "no_weight_file"
        return result
    path = Path(hf_hub_download(repo, weight, cache_dir=str(HF_HOME / "hub")))
    result.update(load_torch(path))
    result["status"] = "loaded"
    return result


def main() -> int:
    reports = []
    for repo, _ in CANDIDATES:
        try:
            reports.append(smoke_repo(repo))
            if reports[-1].get("status") == "loaded":
                break
        except Exception as err:  # noqa: BLE001 — smoke must report and try the next card
            reports.append({"repo": repo, "status": "error", "error": str(err)[:400]})
    print(json.dumps({"reports": reports}, indent=2))
    ok = any(r.get("status") == "loaded" for r in reports)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
