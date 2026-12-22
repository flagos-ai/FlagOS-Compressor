"""AutoRound with groupwise INT4 weights and dynamic per-token INT8 inputs."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from ..packing.autogptq import AutoGPTQPacked, pack_autogptq
from .autoround import AutoRoundLinear, SignSGD, round_ste


def fake_quantize_int8(inputs: torch.Tensor, partitions: int = 1) -> torch.Tensor:
    """Simulate symmetric A8 independently for each token and input shard."""
    if type(partitions) is not int or partitions < 1 or inputs.shape[-1] % partitions:
        raise ValueError("partitions must divide the input dimension")
    rows = inputs.float().unflatten(-1, (partitions, -1))
    scale = (rows.detach().abs().amax(-1, keepdim=True) / 127).clamp_min(1e-12)
    codes = round_ste(rows / scale).clamp(-127, 127)
    return (codes * scale).flatten(-2).to(inputs.dtype)


class DynamicInt8Input(nn.Module):
    """Apply A8 around a training wrapper or its materialized linear during replay."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.inner(fake_quantize_int8(input))


@torch.enable_grad()
def autoround_w4a8(
    weight: torch.Tensor,
    inputs: torch.Tensor,
    *,
    group_size: int = 128,
    iters: int = 200,
    batch_rows: int = 256,
    input_partitions: Sequence[int] = (1,),
    seed: int = 20261210,
) -> AutoGPTQPacked:
    """Calibrate one BF16 projection on the weight device and return CPU GPTQ tensors.

    Supply weights [out, in] and at least 16 calibration rows [tokens, in].
    Each partition count models a deployment with independent A8 scales per
    input shard. The default uses one scale per token across the whole input.
    The inference backend must separately enable dynamic symmetric INT8 inputs.
    """
    if weight.ndim != 2 or inputs.ndim != 2 or inputs.shape[1] != weight.shape[1]:
        raise ValueError("Expected weight [out, in] and inputs [tokens, in]")
    if weight.dtype != torch.bfloat16 or inputs.dtype != torch.bfloat16:
        raise ValueError("AutoRound W4A8 requires BF16 weights and calibration rows")
    if len(inputs) < 16:
        raise ValueError("AutoRound W4A8 requires at least 16 calibration rows")
    if any(type(v) is not int or v < 1 for v in (group_size, iters, batch_rows)):
        raise ValueError("group_size, iters and batch_rows must be positive integers")
    n, k = weight.shape
    if not n or not k or n % 8 or k % 8:
        raise ValueError(
            "INT4 GPTQ packing requires positive dimensions divisible by 8"
        )
    if not input_partitions or any(
        type(p) is not int or p < 1 or k % (p * group_size) for p in input_partitions
    ):
        raise ValueError("Input partitions must preserve complete INT4 groups")
    if not torch.isfinite(weight).all() or not torch.isfinite(inputs).all():
        raise ValueError("Weights and calibration rows must be finite")

    partitions = sorted(set(input_partitions))
    weight, inputs = weight.detach(), inputs.detach()
    linear = nn.Linear(k, n, bias=False, device="meta", dtype=weight.dtype)
    linear.weight = nn.Parameter(weight, requires_grad=False)
    wrapper = AutoRoundLinear(
        linear, bits=4, group_size=group_size, enable_minmax_tuning=True
    )
    params = [wrapper.value, wrapper.min_scale, wrapper.max_scale]
    optimizer = SignSGD(params, lr=1 / iters)
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def sample(count):
        indices = torch.randperm(len(inputs), generator=generator)[:count]
        rows = inputs[indices].to(weight.device)
        return rows, F.linear(rows, weight).float()

    def loss(rows, target):
        quantized = wrapper.quantized().weight
        errors = [
            F.mse_loss(F.linear(fake_quantize_int8(rows, p), quantized).float(), target)
            for p in partitions
        ]
        return torch.stack(errors).mean()

    # Compare the initial, intermediate and final states on the same training rows.
    check = sample(512)
    best_loss = math.inf
    for step in range(iters + 1):
        if step % 10 == 0 or step == iters:
            with torch.no_grad():
                value = loss(*check).item()
                if not math.isfinite(value):
                    raise ValueError("Non-finite AutoRound W4A8 reconstruction loss")
                if value < best_loss:
                    best_loss = value
                    best = [p.clone() for p in params]
        if step == iters:
            break
        optimizer.zero_grad(set_to_none=True)
        loss(*sample(batch_rows)).backward()
        optimizer.param_groups[0]["lr"] = (1 - step / iters) / iters
        optimizer.step()
        with torch.no_grad():
            wrapper.min_scale.clamp_(0, 1)
            wrapper.max_scale.clamp_(0, 1)

    with torch.no_grad():
        for param, saved in zip(params, best):
            param.copy_(saved)
        result = wrapper.quantized()
        return pack_autogptq(
            result.weight.cpu(),
            result.scales.cpu(),
            result.zeros.cpu(),
            torch.arange(k, dtype=torch.int32) // group_size,
            bits=4,
            scale_dtype=weight.dtype,
        )


__all__ = ["autoround_w4a8", "fake_quantize_int8"]
