#!/usr/bin/env python3
"""MPS dtype capability and microbenchmark probe for comilla VSR.

Run under the shared GPU lease, for example:

    coordinate run --key mps:gpu --wait 2h --label comilla-mps-dtype-bench -- \
        /Volumes/Sandisk/agents/tmp/comilla-mps/.venv/bin/python \
        ops/mps/dtype_bench.py --json-out /tmp/vsr-mps-dtype-bench.json

The probe is deliberately small: it checks which dtypes MPS accepts for the
ops used by the auto_avsr Conformer, then times forward passes for the
linear/attention shapes that dominate the encoder. It does not run training.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import warnings
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F

DEVICE = "mps"
FLOAT_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
STORAGE_DTYPES = FLOAT_DTYPES + (torch.float8_e4m3fn, torch.int8, torch.uint8)


def sync() -> None:
    torch.mps.synchronize()


def allocated_bytes() -> int:
    fn = getattr(torch.mps, "current_allocated_memory", None)
    return int(fn()) if fn is not None else -1


def driver_allocated_bytes() -> int:
    fn = getattr(torch.mps, "driver_allocated_memory", None)
    return int(fn()) if fn is not None else -1


def dtype_name(dtype: torch.dtype | str | None) -> str:
    if dtype is None:
        return "none"
    if isinstance(dtype, str):
        return dtype
    return str(dtype).replace("torch.", "")


def error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}".replace("\n", " ")[:500]


def record_capability(rows: list[dict[str, Any]], name: str, fn: Callable[[], Any]) -> Any:
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            value = fn()
            sync()
        row = {"probe": "capability", "name": name, "ok": True}
        if isinstance(value, torch.Tensor):
            row["out_dtype"] = dtype_name(value.dtype)
            row["out_shape"] = list(value.shape)
        if caught:
            row["warnings"] = [str(w.message)[:300] for w in caught[:3]]
        rows.append(row)
        return value
    except Exception as exc:  # capability probes are expected to fail for unsupported dtypes
        rows.append({"probe": "capability", "name": name, "ok": False, "error": error_text(exc)})
        return None


def make_tensor(shape: tuple[int, ...], dtype: torch.dtype, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if dtype in (torch.float8_e4m3fn, torch.float8_e5m2, torch.float8_e4m3fnuz, torch.float8_e5m2fnuz):
        # FP8 has no randn kernel on every backend; make fp32 values and cast.
        return torch.randn(shape, generator=gen).to(DEVICE, dtype)
    if dtype in (torch.int8, torch.uint8):
        return torch.randint(-100, 100, shape, generator=gen).to(DEVICE, dtype=dtype)
    return torch.randn(shape, generator=gen, dtype=torch.float32).to(DEVICE, dtype)


def quantize_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    limit = torch.finfo(torch.float8_e4m3fn).max
    scale = x.detach().abs().amax().clamp_min(1e-12) / limit
    return (x / scale).to(torch.float8_e4m3fn), scale


def fake_quant_int8_per_channel(weight: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """Mirror auto_avsr.qat_runtime.fake_quantize_per_channel_symmetric."""
    qmax = 2 ** (bits - 1) - 1
    reduce_dims = list(range(1, weight.dim()))
    scale = weight.detach().abs().amax(dim=reduce_dims, keepdim=True).clamp_min(1e-12) / qmax
    quantized = torch.round(weight / scale).clamp_(-qmax, qmax) * scale
    return weight + (quantized - weight).detach()


def capability_probe(rows: list[dict[str, Any]]) -> None:
    rows.append(
        {
            "probe": "environment",
            "torch": torch.__version__,
            "mps_available": torch.backends.mps.is_available(),
            "mps_built": torch.backends.mps.is_built(),
            "mps_name": torch.backends.mps.get_name() if torch.backends.mps.is_available() else None,
            "mps_core_count": torch.backends.mps.get_core_count() if torch.backends.mps.is_available() else None,
            "mps_mpp_available": torch.backends.mps.is_mpp_available() if torch.backends.mps.is_available() else None,
            "autocast_default_dtype": dtype_name(torch.get_autocast_dtype(DEVICE)),
            "macos13_or_newer": torch.backends.mps.is_macos13_or_newer() if torch.backends.mps.is_available() else None,
        }
    )

    small = (32, 64)
    for dtype in STORAGE_DTYPES:
        record_capability(rows, f"alloc:{dtype_name(dtype)}", lambda dt=dtype: torch.zeros(small, device=DEVICE, dtype=dt))
        record_capability(
            rows,
            f"cast_fp32_to_{dtype_name(dtype)}",
            lambda dt=dtype: make_tensor(small, torch.float32).to(dt),
        )
        record_capability(
            rows,
            f"matmul_{dtype_name(dtype)}",
            lambda dt=dtype: make_tensor((16, 64), dt) @ make_tensor((64, 32), dt),
        )
        record_capability(
            rows,
            f"linear_{dtype_name(dtype)}",
            lambda dt=dtype: F.linear(make_tensor((8, 64), dt), make_tensor((32, 64), dt)),
        )
        if dtype in FLOAT_DTYPES or dtype == torch.float8_e4m3fn:
            record_capability(
                rows,
                f"sdpa_{dtype_name(dtype)}",
                lambda dt=dtype: F.scaled_dot_product_attention(
                    make_tensor((1, 2, 8, 16), dt),
                    make_tensor((1, 2, 8, 16), dt),
                    make_tensor((1, 2, 8, 16), dt),
                ),
            )
        record_capability(
            rows,
            f"conv1d_pointwise_{dtype_name(dtype)}",
            lambda dt=dtype: F.conv1d(make_tensor((2, 64, 16), dt), make_tensor((64, 64, 1), dt)),
        )

    # FP8 has a dedicated scaled-mm path on MPS in torch 2.15+; check it
    # separately because ordinary matmul/linear are expected to reject it.
    xf = make_tensor((16, 64), torch.float32)
    wf = make_tensor((32, 64), torch.float32)
    xq, xs = quantize_fp8(xf)
    wq, ws = quantize_fp8(wf)
    record_capability(
        rows,
        "scaled_mm_fp8_tensorwise",
        lambda: F.scaled_mm(
            xq,
            wq.t(),
            scale_a=xs,
            scale_recipe_a=F.ScalingType.TensorWise,
            scale_b=ws,
            scale_recipe_b=F.ScalingType.TensorWise,
            output_dtype=torch.bfloat16,
        ),
    )

    for autocast_dtype in (None, torch.float16, torch.bfloat16):
        label = "default" if autocast_dtype is None else dtype_name(autocast_dtype)
        x = make_tensor((8, 64), torch.float32)
        w = make_tensor((32, 64), torch.float32)

        def run_linear(dt=autocast_dtype):
            ctx = torch.autocast(DEVICE, dtype=dt) if dt is not None else torch.autocast(DEVICE)
            with ctx:
                return F.linear(x, w)

        record_capability(rows, f"autocast_{label}_linear", run_linear)

        qkv = make_tensor((1, 2, 8, 16), torch.float32)

        def run_sdpa(dt=autocast_dtype):
            ctx = torch.autocast(DEVICE, dtype=dt) if dt is not None else torch.autocast(DEVICE)
            with ctx:
                return F.scaled_dot_product_attention(qkv, qkv, qkv)

        record_capability(rows, f"autocast_{label}_sdpa", run_sdpa)


def bench_case(
    rows: list[dict[str, Any]],
    name: str,
    make_fn: Callable[[], Callable[[], torch.Tensor]],
    warmup: int,
    repeats: int,
    flops: float | None = None,
) -> None:
    """Time ``make_fn()`` after warmup; ``make_fn`` returns the timed callable."""
    try:
        fn = make_fn()
        for _ in range(warmup):
            fn()
            sync()
        times: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            sync()
            times.append((time.perf_counter() - t0) * 1000.0)
        median = statistics.median(times)
        row = {
            "probe": "bench",
            "name": name,
            "ok": True,
            "median_ms": round(median, 4),
            "min_ms": round(min(times), 4),
            "max_ms": round(max(times), 4),
            "repeats": repeats,
            "warmup": warmup,
            "mps_allocated_bytes_after": allocated_bytes(),
            "mps_driver_allocated_bytes_after": driver_allocated_bytes(),
        }
        if flops is not None and median > 0:
            row["tflops"] = round(flops / (median * 1e-3) / 1e12, 4)
        rows.append(row)
    except Exception as exc:
        rows.append({"probe": "bench", "name": name, "ok": False, "error": error_text(exc)})


def linear_bench(rows: list[dict[str, Any]], name: str, m: int, k: int, n: int, dtype: torch.dtype, warmup: int, repeats: int) -> None:
    x = make_tensor((m, k), dtype, seed=11)
    w = make_tensor((n, k), dtype, seed=12)
    b = make_tensor((n,), dtype, seed=13)
    flops = 2.0 * m * k * n

    def make() -> Callable[[], torch.Tensor]:
        return lambda: F.linear(x, w, b)

    bench_case(rows, f"{name}:{dtype_name(dtype)}", make, warmup, repeats, flops=flops)


def fp8_linear_bench(rows: list[dict[str, Any]], name: str, m: int, k: int, n: int, warmup: int, repeats: int) -> None:
    xf = make_tensor((m, k), torch.float32, seed=21)
    wf = make_tensor((n, k), torch.float32, seed=22)
    bf = make_tensor((n,), torch.float32, seed=23).to(DEVICE, torch.bfloat16)
    xq, xs = quantize_fp8(xf)
    wq, ws = quantize_fp8(wf)
    wt = wq.t()
    flops = 2.0 * m * k * n

    def make() -> Callable[[], torch.Tensor]:
        return lambda: F.scaled_mm(
            xq,
            wt,
            scale_a=xs,
            scale_recipe_a=F.ScalingType.TensorWise,
            scale_b=ws,
            scale_recipe_b=F.ScalingType.TensorWise,
            bias=bf,
            output_dtype=torch.bfloat16,
        )

    bench_case(rows, f"{name}:fp8_e4m3fn_scaled_mm", make, warmup, repeats, flops=flops)


def qat8_linear_bench(rows: list[dict[str, Any]], name: str, m: int, k: int, n: int, warmup: int, repeats: int) -> None:
    # Mirrors the QAT path: fp32 master weight, per-channel fake quant, bf16 autocast linear.
    x = make_tensor((m, k), torch.bfloat16, seed=31)
    w = make_tensor((n, k), torch.float32, seed=32)
    b = make_tensor((n,), torch.float32, seed=33)
    flops = 2.0 * m * k * n

    def make() -> Callable[[], torch.Tensor]:
        def step() -> torch.Tensor:
            with torch.autocast(DEVICE, dtype=torch.bfloat16):
                return F.linear(x, fake_quant_int8_per_channel(w), b)

        return step

    bench_case(rows, f"{name}:int8_fakequant_bf16_autocast", make, warmup, repeats, flops=flops)


def sdpa_bench(rows: list[dict[str, Any]], name: str, bsz: int, heads: int, seq: int, head_dim: int, dtype: torch.dtype, warmup: int, repeats: int) -> None:
    q = make_tensor((bsz, heads, seq, head_dim), dtype, seed=41)
    k = make_tensor((bsz, heads, seq, head_dim), dtype, seed=42)
    v = make_tensor((bsz, heads, seq, head_dim), dtype, seed=43)
    flops = 4.0 * bsz * heads * seq * seq * head_dim

    def make() -> Callable[[], torch.Tensor]:
        return lambda: F.scaled_dot_product_attention(q, k, v)

    bench_case(rows, f"{name}:{dtype_name(dtype)}", make, warmup, repeats, flops=flops)


def conv_pointwise_bench(rows: list[dict[str, Any]], name: str, batch: int, channels: int, length: int, dtype: torch.dtype, warmup: int, repeats: int) -> None:
    x = make_tensor((batch, channels, length), dtype, seed=51)
    w = make_tensor((channels, channels, 1), dtype, seed=52)
    b = make_tensor((channels,), dtype, seed=53)
    flops = 2.0 * batch * length * channels * channels

    def make() -> Callable[[], torch.Tensor]:
        return lambda: F.conv1d(x, w, b)

    bench_case(rows, f"{name}:{dtype_name(dtype)}", make, warmup, repeats, flops=flops)


def run_benchmarks(rows: list[dict[str, Any]], args: argparse.Namespace) -> None:
    # auto_avsr Conformer: d_model=768, heads=12, ff=3072, proj 512->768.
    linear_shapes = [
        ("linear_proj_encoder_512_768", 2048, 512, 768),
        ("linear_attn_768_768", 2048, 768, 768),
        ("linear_ffn_768_3072", 2048, 768, 3072),
        ("linear_ffn_3072_768", 2048, 3072, 768),
    ]
    for name, m, k, n in linear_shapes:
        for dtype in FLOAT_DTYPES:
            linear_bench(rows, name, m, k, n, dtype, args.warmup, args.repeats)
        fp8_linear_bench(rows, name, m, k, n, args.warmup, args.repeats)
        qat8_linear_bench(rows, name, m, k, n, max(1, args.warmup // 2), max(1, args.repeats // 2))

    # Encoder self-attention and decoder cross-attention shapes. 400 frames is
    # the local probe cap; the batch factor approximates bucketed clips.
    sdpa_shapes = [
        ("sdpa_encoder_b4_h12_s400_d64", 4, 12, 400, 64),
        ("sdpa_cross_b4_h12_sq80_skv400_d64", 4, 12, 80, 64, 400),
    ]
    for name, bsz, heads, seq, head_dim, *rest in sdpa_shapes:
        kv_seq = rest[0] if rest else seq
        for dtype in FLOAT_DTYPES:
            q = make_tensor((bsz, heads, seq, head_dim), dtype, seed=61)
            k = make_tensor((bsz, heads, kv_seq, head_dim), dtype, seed=62)
            v = make_tensor((bsz, heads, kv_seq, head_dim), dtype, seed=63)
            flops = 4.0 * bsz * heads * seq * kv_seq * head_dim

            def make(q=q, k=k, v=v) -> Callable[[], torch.Tensor]:
                return lambda: F.scaled_dot_product_attention(q, k, v)

            bench_case(rows, f"{name}:{dtype_name(dtype)}", make, args.warmup, args.repeats, flops=flops)

    conv_pointwise_bench(rows, "conv1d_pointwise_768_b4_t400", 4, 768, 400, torch.float32, args.warmup, args.repeats)
    conv_pointwise_bench(rows, "conv1d_pointwise_768_b4_t400", 4, 768, 400, torch.bfloat16, args.warmup, args.repeats)
    conv_pointwise_bench(rows, "conv1d_pointwise_768_b4_t400", 4, 768, 400, torch.float16, args.warmup, args.repeats)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--skip-bench", action="store_true", help="only run capability probes")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not torch.backends.mps.is_available():
        raise SystemExit("MPS is not available")
    rows: list[dict[str, Any]] = []
    capability_probe(rows)
    if not args.skip_bench:
        run_benchmarks(rows, args)
    payload = {"rows": rows}
    text = json.dumps(payload, indent=2)
    print(text)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
