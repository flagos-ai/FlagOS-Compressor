"""Shared symmetric per-channel weights and dynamic per-token activations."""

from collections.abc import Iterable
from contextlib import ExitStack, contextmanager

import torch
from torch import nn


class NonFiniteError(ValueError):
    """A weight or quantization code is non-finite before integer conversion."""


def valid_channel_scales(scales: torch.Tensor) -> bool:
    return scales.is_floating_point() and bool((torch.isfinite(scales) & (scales > 0)).all())


def channel_int8_scales_from_maximum(maximum: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    # Only a genuinely zero channel may substitute a unit scale.
    scales = torch.where(maximum == 0, 1.0, maximum / 127).to(dtype)
    return scales.clamp_min(torch.finfo(dtype).tiny)


def channel_int8_scales(weight: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    maximum = weight.float().abs().amax(dim=1, keepdim=True)
    if not torch.isfinite(maximum).all():
        raise NonFiniteError("non-finite weights")
    return channel_int8_scales_from_maximum(maximum, dtype)


def quantize_channel_int8(
    weight: torch.Tensor, scale_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    scales = channel_int8_scales(weight, scale_dtype)
    codes = (weight.float() / scales.float()).round().clamp(-128, 127)
    return codes.to(torch.int8), scales


def fake_quantize_channel_int8(weight: torch.Tensor, scale_dtype: torch.dtype) -> torch.Tensor:
    """Score AWQ trials in floating point without a device sync or INT8 cast per trial."""
    values = weight.float()
    step = channel_int8_scales_from_maximum(values.abs().amax(dim=1, keepdim=True), scale_dtype).float()
    return ((values / step).round().clamp(-128, 127) * step).to(weight.dtype)


def round_ste(value: torch.Tensor) -> torch.Tensor:
    """Round in the forward pass and use an identity backward pass."""
    return (torch.round(value) - value).detach() + value


def fake_quantize_input(inputs: torch.Tensor) -> torch.Tensor:
    """Dynamic symmetric INT8 QDQ along each token's feature dimension."""
    values = inputs.float()
    maximum = values.detach().abs().amax(dim=-1, keepdim=True)
    scale = torch.where(maximum > 0, maximum / 127, 1.0)
    codes = round_ste(values / scale).clamp(-128, 127)
    return (codes * scale).to(inputs.dtype)


@contextmanager
def quantized_linear_inputs(
    linears: Iterable[nn.Linear], scales: torch.Tensor | None = None
):
    """Simulate A8 on selected consumers, including inverse AWQ scaling before fusion."""
    def quantize(module, args, kwargs):
        inputs = args[0] if args else kwargs["input"]
        if scales is not None:
            inputs = (inputs / scales.to(inputs.device)).to(inputs.dtype)
        rounded = fake_quantize_input(inputs)
        if args:
            return (rounded, *args[1:]), kwargs
        return args, {**kwargs, "input": rounded}

    with ExitStack() as stack:
        for linear in linears:
            stack.enter_context(linear.register_forward_pre_hook(quantize, with_kwargs=True))
        yield
