"""Kaggle GPU probe for Comilla VSR venues.

Packaging only. Pushing is a manual, user-confirmed step. Locally:

    python ops/kaggle/gpu-probe/kernel.py --dry-run
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORKING = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path(".")


def mark(label: str, text: str) -> None:
    print(f"{label}: {text}", flush=True)


def probe_platform() -> None:
    print("== platform ==")
    mark("python", sys.version.split()[0])
    mark("platform", platform.platform())
    mark("cpu_count", str(os.cpu_count()))
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("MemTotal"):
                    mark("mem_total_gb", str(round(int(line.split()[1]) / 1024 / 1024, 1)))
                    break
    except FileNotFoundError:
        mark("mem_total_gb", "n/a (not linux)")
    mark("env CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES") or "")


def probe_nvidia() -> None:
    print("== nvidia-smi ==")
    try:
        result = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30)
        print(result.stdout or result.stderr or "nvidia-smi produced no output")
    except Exception as exc:
        mark("nvidia-smi FAILED", repr(exc))


def probe_disk() -> None:
    print("== disk ==")
    try:
        usage = shutil.disk_usage(str(WORKING))
        mark(
            f"disk {WORKING}",
            f"total={usage.total / 1e9:.1f}GB free={usage.free / 1e9:.1f}GB",
        )
    except Exception as exc:
        mark("disk ERROR", repr(exc))


def probe_torch() -> None:
    print("== torch ==")
    try:
        import torch
    except Exception as exc:
        mark("torch FAILED", repr(exc)[:500])
        return
    mark("torch_version", torch.__version__)
    mark("torch_cuda_version", str(torch.version.cuda))
    mark("cuda_available", str(torch.cuda.is_available()))
    if not torch.cuda.is_available():
        return
    mark("device_count", str(torch.cuda.device_count()))
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        mark(
            f"device{index}",
            f"{props.name} cc={props.major}.{props.minor} mem={props.total_memory / 1e9:.1f}GB",
        )
    # Logged for comparison only. Training dtype is decided by compute
    # capability, never by this flag (ops/training-pilot.md).
    mark("bf16_supported_flag", str(torch.cuda.is_bf16_supported()))


def bench_vsr_shapes() -> None:
    """Small GEMM shapes in the auto_avsr visual-frontend ballpark (88x88 crops)."""
    print("== matmul microbench fp16 vs bf16 autocast ==")
    try:
        import torch
    except Exception as exc:
        mark("bench FAILED", repr(exc)[:500])
        return
    if not torch.cuda.is_available():
        print("no cuda, skipping bench")
        return
    torch.manual_seed(0)
    device = "cuda:0"
    # (batch*time, channels*patch) x (in, out) around 88x88 gray crops.
    shapes = [(88 * 8, 256, 256), (88 * 25, 512, 512), (2048, 1024, 1024)]
    iters = 20
    for rows, dim_in, dim_out in shapes:
        left = torch.randn(rows, dim_in, device=device, dtype=torch.float32)
        right = torch.randn(dim_in, dim_out, device=device, dtype=torch.float32)
        for name, dtype in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
            with torch.autocast(device_type="cuda", dtype=dtype):
                for _ in range(3):
                    product = left @ right
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast(device_type="cuda", dtype=dtype):
                for _ in range(iters):
                    product = left @ right
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / iters
            flops = 2 * rows * dim_in * dim_out
            mark(
                f"bench {name} rows={rows} in={dim_in} out={dim_out}",
                f"{dt * 1000:.1f}ms/iter {flops / dt / 1e12:.1f}TFLOPS",
            )
            del product
    torch.cuda.empty_cache()


def probe_flash_attn() -> None:
    print("== flash_attn ==")
    try:
        mark("flash_attn importable", str(bool(importlib.util.find_spec("flash_attn"))))
    except Exception as exc:
        mark("flash_attn check ERROR", repr(exc))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Comilla Kaggle GPU probe")
    parser.add_argument("--dry-run", action="store_true", help="print plan, skip GPU work")
    args, _unknown = parser.parse_known_args(argv)
    if args.dry_run:
        print("gpu-probe dry-run: would record platform, nvidia-smi, torch, VSR GEMM bench")
        print(f"working dir: {WORKING}")
        print(f"nvidia-smi on PATH: {bool(shutil.which('nvidia-smi'))}")
        return 0
    probe_platform()
    probe_nvidia()
    probe_disk()
    probe_torch()
    probe_flash_attn()
    bench_vsr_shapes()
    print("== done ==")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
