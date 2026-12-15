"""Shared symmetric per-channel weights and dynamic per-token activations."""

from collections.abc import Iterable
from contextlib import ExitStack, contextmanager

import torch
from torch import nn


def channel_int8_scales(weight: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    maximum = weight.float().abs().amax(dim=1, keepdim=True)
    scales = torch.where(maximum > 0, maximum / 127, 1.0).to(dtype)
    return scales.clamp_min(torch.finfo(dtype).tiny)


def quantize_channel_int8(
    weight: torch.Tensor, scale_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    scales = channel_int8_scales(weight, scale_dtype)
    codes = (weight.float() / scales.float()).round().clamp(-128, 127)
    return codes.to(torch.int8), scales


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
            inputs = (inputs / scales).to(inputs.dtype)
        rounded = fake_quantize_input(inputs)
        if args:
            return (rounded, *args[1:]), kwargs
        return args, {**kwargs, "input": rounded}

    with ExitStack() as stack:
        for linear in linears:
            stack.enter_context(linear.register_forward_pre_hook(quantize, with_kwargs=True))
        yield
