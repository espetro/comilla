"""Training dtype selection by compute capability.

The rule (ops/training-pilot.md, copied from tiny-tts): bf16 on Ampere-class
GPUs (compute capability >= 8.0), fp16 with gradient scaling on older GPUs
(T4-class, cc 7.5). ``torch.cuda.is_bf16_supported()`` is deliberately NOT
used: it answers "can this GPU run bf16" (true on T4), not "is bf16 fast
here" (false on T4, roughly 4x slower in project measurements). Compute
capability is the deciding input.

Pure functions, no torch import: unit-testable on any machine.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DTypeChoice:
    """Resolved training dtype policy for one device."""

    name: str  # "bf16" | "fp16" | "fp32"
    torch_dtype: str  # attribute name on torch, e.g. "bfloat16"
    use_grad_scaler: bool
    compute_capability: tuple[int, int] | None  # None = CPU
    reason: str


def select_dtype(compute_capability: tuple[int, int] | None) -> DTypeChoice:
    """Pick the training dtype for a device.

    ``compute_capability`` is a ``(major, minor)`` CUDA capability tuple,
    or None for a CPU device. Raises ValueError on negative components.
    """
    if compute_capability is None:
        return DTypeChoice(
            name="fp32",
            torch_dtype="float32",
            use_grad_scaler=False,
            compute_capability=None,
            reason="CPU device: no half-precision training, smoke tests only",
        )
    major, minor = compute_capability
    if major < 0 or minor < 0:
        raise ValueError(f"invalid compute capability: {compute_capability}")
    if (major, minor) >= (8, 0):
        return DTypeChoice(
            name="bf16",
            torch_dtype="bfloat16",
            use_grad_scaler=False,
            compute_capability=(major, minor),
            reason=(
                f"compute capability {major}.{minor} >= 8.0 (Ampere+): "
                "bf16, no gradient scaler needed"
            ),
        )
    if (major, minor) >= (7, 0):
        return DTypeChoice(
            name="fp16",
            torch_dtype="float16",
            use_grad_scaler=True,
            compute_capability=(major, minor),
            reason=(
                f"compute capability {major}.{minor} < 8.0 (Turing, e.g. T4): "
                "fp16 with GradScaler; bf16 is functional but ~4x slower here"
            ),
        )
    return DTypeChoice(
        name="fp16",
        torch_dtype="float16",
        use_grad_scaler=True,
        compute_capability=(major, minor),
        reason=(
            f"compute capability {major}.{minor} < 7.0: fp16 with GradScaler"
        ),
    )
