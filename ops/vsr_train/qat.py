"""Weight-only fake quantization for quantization-aware training of auto_avsr.

The shipping encoder path is ONNX Runtime *dynamic* int8: int8 weights per
output channel, activations quantized per token at run time
(`ops/onnx/quantize.py`). A QAT wrapper therefore has to fake-quantize the
**weights only**, per output channel, symmetric, with the scale taken from the
fp32 master weight — matching what ORT will do at inference.

Why weight-only: ORT's dynamic activation quantization cannot be reproduced
exactly during training, so activation fake-quant would add calibration state
for an error the deployment path does not have either. Weight error is the
dominant, static error source.

Why a fine-tune schedule and not QAT from step 0: the SoTA evidence is
consistent that QAT from scratch underperforms fine-tune-then-QAT, and that the
QAT share of the budget should be small.
- ParetoQ (NeurIPS 2025): "QAT finetuning consistently surpasses both PTQ
  ... and QAT from scratch"; accuracy peaks at roughly 90% of the budget spent
  on full-precision training.
- Ding et al., Interspeech 2022 (4-bit Conformer ASR with native QAT): the
  production recipe is QAT fine-tuning of a trained float model.
- Kim & Yoo, 2020 (StatAssist/GradBoost): plain STE QAT from scratch carries a
  gradient-approximation error that shows up as vanishing gradients; it needs
  extra machinery to be stable at all.

At int8 weight-only granularity the residual PTQ loss is already small
(measured 99.73% mean frame agreement for the exported encoder), so the
expected win is insurance against the residual, not a repair.

Parameter names are preserved by the wrappers, so a QAT checkpoint loads into
the unmodified upstream model and exports through `ops/onnx` unchanged.

The file is imported by the upstream clone's `lightning.py` (copied there as
`qat_runtime.py` by the driver), so it must stay self-contained: no imports
from the rest of comilla, and torch is imported lazily.
"""

from __future__ import annotations

QAT_SCHEDULES = ("none", "final-fraction")

# The modules that ship as int8 in the ONNX graph: every constant-weight
# MatMul, which is every nn.Linear plus the 1x1 pointwise convolutions that
# `ops/onnx/quantize.py` rewrites into MatMul. The depthwise convolutions,
# the attention QK/AV products, LayerNorm, the embeddings and the dense
# front-end convolutions stay fp32 (or fp16-stored), matching the ORT recipe.
#
# The real module paths in the pinned E2E network: encoder layers live under
# ``encoder.encoders.N`` and decoder layers under ``decoder.decoders.N``. The
# suffixes are matched against the full path, so an unanchored suffix like
# "self_attn.linear_q" would match BOTH the encoder and the decoder. To keep
# the decoder in FP32 (as it ships) the encoder suffixes carry the
# "encoder." prefix.
ENCODER_QUANTIZABLE_SUFFIXES = (
    "proj_encoder",
    "encoder.encoders.N.self_attn.linear_q",
    "encoder.encoders.N.self_attn.linear_k",
    "encoder.encoders.N.self_attn.linear_v",
    "encoder.encoders.N.self_attn.linear_out",
    "encoder.encoders.N.self_attn.linear_pos",
    "encoder.encoders.N.feed_forward.w_1",
    "encoder.encoders.N.feed_forward.w_2",
    "encoder.encoders.N.feed_forward_macaron.w_1",
    "encoder.encoders.N.feed_forward_macaron.w_2",
    "encoder.encoders.N.conv_module.pointwise_cov1",
    "encoder.encoders.N.conv_module.pointwise_cov2",
    "ctc.ctc_lo",
)

# The attention decoder ships in FP32 (`ops/onnx/README.md`), so it is not in
# the default set. It becomes the next int8 target if a tier needs it, and
# `output_layer` (768 -> odim) is the layer where PTQ error would show first.
DECODER_QUANTIZABLE_SUFFIXES = (
    "decoder.decoders.N.self_attn.linear_q",
    "decoder.decoders.N.self_attn.linear_k",
    "decoder.decoders.N.self_attn.linear_v",
    "decoder.decoders.N.self_attn.linear_out",
    "decoder.decoders.N.src_attn.linear_q",
    "decoder.decoders.N.src_attn.linear_k",
    "decoder.decoders.N.src_attn.linear_v",
    "decoder.decoders.N.src_attn.linear_out",
    "decoder.decoders.N.feed_forward.w_1",
    "decoder.decoders.N.feed_forward.w_2",
    "decoder.output_layer",
)


def _torch():
    import torch

    return torch


def match_suffixes(module_path: str, suffixes: tuple[str, ...]) -> bool:
    """True when ``module_path`` ends with one of the quantizable suffixes.

    The suffixes use ``.`` as a path separator and match the *tail* of the
    path, with one wildcard segment allowed: ``encoder.encoders.N.self_attn``
    matches ``encoder.encoders.self_attn.linear_q``. The wildcard is the
    layer index, so the pattern covers every block.
    """
    parts = module_path.split(".")
    for suffix in suffixes:
        sparts = suffix.split(".")
        if len(sparts) > len(parts):
            continue
        tail = parts[-len(sparts):]
        if all(tail[i] == sparts[i] or sparts[i] == "N" for i in range(len(sparts))):
            return True
    return False


def fake_quantize_per_channel_symmetric(weight, bits: int = 8):
    """Quantize-dequantize a weight per output channel, symmetric, STE.

    The scale is ``max|W| / (2**(bits-1) - 1)`` per output channel, computed
    from the fp32 master weight. ORT's ``quantize_dynamic`` with
    ``per_channel=True`` and ``QInt8`` uses the same per-output-channel
    symmetric scheme, so the fake-quantized weight is the value ORT stores.
    This is what makes the training forward match the deployed graph.

    The gradient flows to the master weight unchanged (straight-through
    estimator): rounding is a step function, so its derivative is
    approximated as identity.
    """
    torch = _torch()
    qmax = 2 ** (bits - 1) - 1
    if weight.dim() < 2:
        return weight
    # Per output channel: dim 0 is the output dimension for nn.Linear and for
    # a 1x1 Conv1d (weight shape [out, in, 1]).
    reduce_dims = list(range(1, weight.dim()))
    scale = weight.detach().abs().amax(dim=reduce_dims, keepdim=True) / qmax
    scale = scale.clamp_min(1e-12)
    quantized = torch.round(weight / scale).clamp_(-qmax, qmax) * scale
    return weight + (quantized - weight).detach()


class FakeQuantLinear:
    """Factory for the Linear wrapper; the class is built lazily per torch."""

    def build(self, linear, bits: int):
        torch = _torch()

        class _FakeQuantLinear(torch.nn.Module):
            """nn.Linear with a weight-only per-channel fake quantizer."""

            def __init__(self, module):
                super().__init__()
                # Reuse the same Parameter objects so the state dict keys stay
                # ``<path>.weight`` and the optimizer keeps updating them.
                self.weight = module.weight
                self.bias = module.bias
                self.bits = bits
                self.in_features = module.in_features
                self.out_features = module.out_features

            def forward(self, x):
                weight = fake_quantize_per_channel_symmetric(self.weight, self.bits)
                return torch.nn.functional.linear(x, weight, self.bias)

            def extra_repr(self):
                return (
                    f"in_features={self.in_features}, out_features={self.out_features}, "
                    f"bits={self.bits}"
                )

        return _FakeQuantLinear(linear)


class FakeQuantPointwiseConv1d:
    """Factory for the 1x1 Conv1d wrapper (the pointwise conformer convs)."""

    def build(self, conv, bits: int):
        torch = _torch()

        class _FakeQuantConv1d(torch.nn.Module):
            """Conv1d(k=1) with a weight-only per-channel fake quantizer."""

            def __init__(self, module):
                super().__init__()
                self.weight = module.weight
                self.bias = module.bias
                self.bits = bits
                self.in_channels = module.in_channels
                self.out_channels = module.out_channels
                self.kernel_size = module.kernel_size

            def forward(self, x):
                weight = fake_quantize_per_channel_symmetric(self.weight, self.bits)
                return torch.nn.functional.conv1d(
                    x, weight, self.bias, stride=1, padding=0
                )

            def extra_repr(self):
                return f"in_channels={self.in_channels}, out_channels={self.out_channels}"

        return _FakeQuantConv1d(conv)


def _is_pointwise_conv1d(module) -> bool:
    torch = _torch()
    if not isinstance(module, torch.nn.Conv1d):
        return False
    kernel = module.kernel_size
    if isinstance(kernel, (tuple, list)):
        return all(k == 1 for k in kernel)
    return kernel == 1


def quantizable_paths(model, suffixes: tuple[str, ...]) -> list[str]:
    """Module paths of the quantizable layers, in ``named_modules`` order."""
    torch = _torch()
    paths: list[str] = []
    for name, module in model.named_modules():
        if not name:
            continue
        if not match_suffixes(name, suffixes):
            continue
        if isinstance(module, torch.nn.Linear) or _is_pointwise_conv1d(module):
            paths.append(name)
    return paths


def apply_qat(model, bits: int = 8, include_decoder: bool = False,
              suffixes: tuple[str, ...] | None = None) -> list[str]:
    """Wrap the quantizable layers of ``model`` in fake-quant modules.

    The wrappers are installed in place on the parent module and reuse the
    original Parameter objects, so ``model.state_dict()`` keeps the same keys
    and a QAT checkpoint loads into the unmodified upstream model.

    ``include_decoder`` extends the quantizable set to the attention decoder,
    which ships in FP32 today and is therefore off by default.
    """
    wanted = list(suffixes) if suffixes else list(ENCODER_QUANTIZABLE_SUFFIXES)
    if include_decoder:
        wanted = wanted + list(DECODER_QUANTIZABLE_SUFFIXES)
    targets = set(quantizable_paths(model, tuple(wanted)))
    if not targets:
        return []
    torch = _torch()
    linear_factory = FakeQuantLinear()
    conv_factory = FakeQuantPointwiseConv1d()
    wrapped: list[str] = []
    for name, module in list(model.named_modules()):
        if name not in targets:
            continue
        parent_path, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        if isinstance(module, torch.nn.Linear):
            setattr(parent, attr, linear_factory.build(module, bits))
        elif _is_pointwise_conv1d(module):
            setattr(parent, attr, conv_factory.build(module, bits))
        else:
            continue
        wrapped.append(name)
    return wrapped


def remove_qat(model) -> list[str]:
    """Undo :func:`apply_qat`: restore plain ``nn.Linear`` / ``Conv1d`` modules."""
    torch = _torch()
    restored: list[str] = []
    for name, module in list(model.named_modules()):
        if name == "":
            continue
        if not hasattr(module, "weight"):
            continue
        if not isinstance(module, torch.nn.Module):
            continue
        parent_path, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        weight = module.weight
        bias = getattr(module, "bias", None)
        if isinstance(module, torch.nn.Linear):
            plain = torch.nn.Linear(module.in_features, module.out_features, bias=bias is not None)
        elif _is_pointwise_conv1d(module):
            plain = torch.nn.Conv1d(
                module.in_channels,
                module.out_channels,
                kernel_size=module.kernel_size,
                bias=bias is not None,
            )
        else:
            continue
        plain.weight = weight
        if bias is not None:
            plain.bias = bias
        setattr(parent, attr, plain)
        restored.append(name)
    return restored


def qat_start_epoch(max_epochs: int, fraction: float, min_epochs: int = 1) -> int:
    """First epoch index at which the QAT phase starts.

    With ``fraction`` = 0.25 and ``max_epochs`` = 4, QAT starts at epoch 3
    (the last quarter of the schedule). ``min_epochs`` keeps at least
    ``min_epochs`` full-precision epochs at the front.
    """
    if fraction <= 0:
        return max_epochs
    if fraction >= 1:
        return 0
    start = int(round(max_epochs * (1.0 - fraction)))
    if min_epochs:
        start = min(start, max_epochs - min_epochs)
    return max(start, 0)


def qat_active(epoch: int, start_epoch: int) -> bool:
    """True when the QAT phase is active for ``epoch``."""
    return epoch >= start_epoch
