"""HF Hub artifact push helper.

Dry-run unless a token is present in the environment AND ``push=True``.
Never prints token values. Never writes them into reports, logs, kernels
or commits. Presence is reported as a boolean only.

This plumbing does not create Hub repos and does not upload unless both
gates pass. The live ``huggingface_hub.upload_folder`` path is a stub
that callers can fill once M3.6 produces a real checkpoint.
"""

from __future__ import annotations

import os
from pathlib import Path

TOKEN_ENV_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
DEFAULT_REPO = "espetro/comilla-artifacts"


def token_present() -> bool:
    for name in TOKEN_ENV_VARS:
        value = os.environ.get(name)
        if value:
            return True
    return False


def plan_push(
    local_dir: os.PathLike | str,
    repo_id: str = DEFAULT_REPO,
    path_in_repo: str = "pilot",
    push: bool = False,
) -> dict:
    """Return a push plan. Does not upload."""
    local_dir = Path(local_dir)
    has_token = token_present()
    would_upload = bool(push and has_token and local_dir.is_dir())
    return {
        "local_dir": str(local_dir),
        "repo_id": repo_id,
        "path_in_repo": path_in_repo,
        "token_present": has_token,
        "push_requested": push,
        "would_upload": would_upload,
        "dry_run": not would_upload,
        "command": (
            "huggingface-cli upload "
            f"{repo_id} {local_dir} --path-in-repo {path_in_repo}"
        ),
    }


def push_artifacts(
    local_dir: os.PathLike | str,
    repo_id: str = DEFAULT_REPO,
    path_in_repo: str = "pilot",
    push: bool = False,
) -> dict:
    """Print the plan. Upload only when ``push`` and a token are both set.

    The upload call is still refused in this milestone: there is no
    shipping checkpoint to publish. Presence of credentials must not
    cause a surprise network write.
    """
    result = plan_push(local_dir, repo_id, path_in_repo, push=push)
    if result["dry_run"]:
        print(
            "HF push dry-run: "
            f"would upload {result['local_dir']} to "
            f"{result['repo_id']}:{result['path_in_repo']} "
            f"(token_present={result['token_present']}, "
            f"push_requested={result['push_requested']})"
        )
        print("command:", result["command"])
        return result
    raise RuntimeError(
        "HF upload is unimplemented in M3.4a plumbing; "
        "re-run without --push. The printed command is the contract."
    )
