"""Native AutoRound projection calibration and fake quantization primitives.

The implementation mirrors AutoRound's symmetric group-quantization semantics:
a learnable rounding offset and optional learnable minimum/maximum shrink factors
are optimized with straight-through rounding and sign-based updates.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..core.policy import resolve_autoround_bits
from ..packing.autogptq import AutoGPTQPacked, pack_autogptq


@dataclass(frozen=True)
class AutoRoundResult:
    weight: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor


@dataclass(frozen=True)
class AutoRoundProjectionResult(AutoRoundResult):
    """Reconstructed projection and its scheme, independent of checkpoint layout."""

    bits: int
    activation_bits: int
    group_size: int

    def pack(self) -> AutoGPTQPacked:
        """Pack on demand using the GPTQ tensor ABI and the calibrated weight width."""
        indices = torch.arange(self.weight.shape[1], dtype=torch.int32, device="cpu")
        return pack_autogptq(
            self.weight.cpu(),
            self.scales.cpu(),
            self.zeros.cpu(),
            indices // self.group_size,
            bits=self.bits,
            scale_dtype=self.weight.dtype,
        )


def round_ste(value: torch.Tensor) -> torch.Tensor:
    """Round in the forward pass and use an identity backward pass."""
    return (torch.round(value) - value).detach() + value


def _grouped(weight: torch.Tensor, group_size: int) -> torch.Tensor:
    if weight.ndim != 2:
        raise ValueError("AutoRound currently supports two-dimensional weights")
    if group_size <= 0 or weight.shape[1] % group_size:
        raise ValueError(
            f"in_features={weight.shape[1]} must be divisible by group_size={group_size}"
        )
    return weight.reshape(weight.shape[0], -1, group_size)


def fake_quantize_symmetric(
    weight: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    value: torch.Tensor,
    min_scale: torch.Tensor,
    max_scale: torch.Tensor,
    weight_min: torch.Tensor | None = None,
    weight_max: torch.Tensor | None = None,
) -> AutoRoundResult:
    """Apply AutoRound-compatible symmetric group-wise QDQ."""
    if bits not in {4, 8}:
        raise ValueError("AutoRound supports 4-bit and 8-bit weights")
    grouped = _grouped(weight.float(), group_size)
    grouped_value = _grouped(value.float(), group_size)
    if min_scale.shape != grouped.shape[:2] or max_scale.shape != grouped.shape[:2]:
        raise ValueError("AutoRound min/max scale shapes must match weight groups")

    minimum = (
        grouped.amin(dim=-1).clamp(max=0)
        if weight_min is None
        else weight_min
    )
    maximum = (
        grouped.amax(dim=-1).clamp(min=0)
        if weight_max is None
        else weight_max
    )
    if minimum.shape != grouped.shape[:2] or maximum.shape != grouped.shape[:2]:
        raise ValueError("AutoRound cached weight ranges must match weight groups")
    minimum_abs = -(minimum * min_scale.clamp(0, 1))
    maximum_abs = maximum * max_scale.clamp(0, 1)
    choose_minimum = maximum_abs < minimum_abs
    signed_maximum = torch.where(choose_minimum, -minimum_abs, maximum_abs)
    maxq = 1 << (bits - 1)
    # AutoRound defaults to FP16 scales and uses this floor to avoid unstable
    # reciprocal values during optimization.
    epsilon = 1e-5
    signed_maximum = torch.where(
        signed_maximum.abs() < epsilon,
        torch.full_like(signed_maximum, epsilon),
        signed_maximum,
    )
    scales = signed_maximum / maxq
    quantized = round_ste(grouped / scales.unsqueeze(-1) + grouped_value)
    quantized = quantized.clamp(-maxq, maxq - 1)
    dequantized = quantized * scales.unsqueeze(-1)
    zeros = torch.full_like(scales, maxq)
    return AutoRoundResult(
        weight=dequantized.reshape_as(weight).to(weight.dtype),
        scales=scales,
        zeros=zeros,
    )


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


class AutoRoundLinear(nn.Module):
    """Temporary linear wrapper exposing AutoRound's trainable parameters."""

    def __init__(
        self,
        linear: nn.Linear,
        *,
        bits: int,
        group_size: int,
        enable_minmax_tuning: bool,
        low_memory: bool = False,
    ) -> None:
        super().__init__()
        self.linear = linear
        self.bits = bits
        self.group_size = group_size
        self.low_memory = low_memory
        self.num_forwards = 0
        self.num_optimization_rows = 0
        groups = linear.in_features // group_size
        self.value = nn.Parameter(torch.zeros_like(linear.weight, dtype=torch.float32))
        self.min_scale = nn.Parameter(
            torch.ones(
                linear.out_features,
                groups,
                device=linear.weight.device,
                dtype=torch.float32,
            ),
            requires_grad=enable_minmax_tuning,
        )
        self.max_scale = nn.Parameter(
            torch.ones(
                linear.out_features,
                groups,
                device=linear.weight.device,
                dtype=torch.float32,
            ),
            requires_grad=enable_minmax_tuning,
        )
        grouped = _grouped(linear.weight.detach().float(), group_size)
        self.register_buffer(
            "weight_min",
            grouped.amin(dim=-1).clamp(max=0),
        )
        self.register_buffer(
            "weight_max",
            grouped.amax(dim=-1).clamp(min=0),
        )

    def quantized(self) -> AutoRoundResult:
        return fake_quantize_symmetric(
            self.linear.weight,
            bits=self.bits,
            group_size=self.group_size,
            value=self.value,
            min_scale=self.min_scale,
            max_scale=self.max_scale,
            weight_min=self.weight_min,
            weight_max=self.weight_max,
        )

    @torch.no_grad()
    def materialize(self, *, activation_bits: int) -> AutoRoundProjectionResult:
        """Finalize the selected rounding and range parameters without packing."""
        q = self.quantized()
        return AutoRoundProjectionResult(
            q.weight, q.scales, q.zeros, self.bits, activation_bits, self.group_size
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        self.num_forwards += 1
        if torch.is_grad_enabled():
            self.num_optimization_rows += inputs.numel() // inputs.shape[-1]
            if self.low_memory:
                return checkpoint(
                    self._forward, inputs, use_reentrant=False, preserve_rng_state=False
                )
        return self._forward(inputs)

    def _forward(self, inputs: torch.Tensor) -> torch.Tensor:
        quantized = self.quantized()
        return F.linear(inputs, quantized.weight, self.linear.bias)


class SignSGD(torch.optim.Optimizer):
    """SignSGD update used by the AutoRound reference implementation."""

    def __init__(
        self,
        params,
        lr: float,
        momentum: float = 0.0,
        offload_gradients: bool = False,
    ) -> None:
        if lr <= 0:
            raise ValueError("learning rate must be positive")
        if momentum < 0:
            raise ValueError("momentum must be non-negative")
        super().__init__(params, {"lr": lr, "momentum": momentum})
        self._cpu_gradients: dict[torch.Tensor, torch.Tensor] = {}
        self._gradient_hooks = []
        if offload_gradients:
            for group in self.param_groups:
                for parameter in group["params"]:
                    if parameter.requires_grad:
                        self._gradient_hooks.append(
                            parameter.register_post_accumulate_grad_hook(
                                self._offload_gradient
                            )
                        )

    @torch.no_grad()
    def _offload_gradient(self, parameter: torch.Tensor) -> None:
        if parameter.grad is None:
            return
        gradient = parameter.grad.detach().to(device="cpu", copy=True)
        accumulated = self._cpu_gradients.get(parameter)
        if accumulated is None:
            self._cpu_gradients[parameter] = gradient
        else:
            accumulated.add_(gradient)
        parameter.grad = None

    def zero_grad(self, set_to_none: bool = True) -> None:
        self._cpu_gradients.clear()
        super().zero_grad(set_to_none=set_to_none)

    def close(self) -> None:
        """Release parameter hooks and host buffers after block optimization."""
        for handle in self._gradient_hooks:
            handle.remove()
        self._gradient_hooks.clear()
        self._cpu_gradients.clear()

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            momentum = float(group["momentum"])
            for parameter in group["params"]:
                direction = self._cpu_gradients.get(parameter, parameter.grad)
                if direction is None:
                    continue
                if momentum:
                    state = self.state[parameter]
                    buffer = state.get("momentum_buffer")
                    if buffer is None:
                        buffer = state["momentum_buffer"] = direction.clone()
                    else:
                        buffer.mul_(momentum).add_(direction)
                    direction = buffer
                parameter.add_(
                    direction.sign().to(parameter.device), alpha=-float(group["lr"])
                )
        return loss


@torch.enable_grad()
def quantize_autoround(
    weight: torch.Tensor,
    inputs: torch.Tensor,
    *,
    scheme: str | None = None,
    bits: int | None = None,
    activation_bits: int | None = None,
    group_size: int = 128,
    iters: int = 200,
    batch_rows: int = 256,
    input_partitions: Sequence[int] = (1,),
    seed: int = 20261210,
) -> AutoRoundProjectionResult:
    """Calibrate a single projection on the weight device. Call result.pack() for GPTQ.

    Supply a weight [out, in] and calibration inputs [tokens, in]. Set scheme
    (e.g. "W8A8") or specify bits and activation_bits independently. Defaults to
    groupwise W4A16. A16 passes the original inputs through unchanged. A8 uses
    dynamic symmetric INT8 per token, optionally across multiple K-shard layouts.
    """
    bits, activation_bits = resolve_autoround_bits(
        scheme, bits=bits, activation_bits=activation_bits
    )
    if weight.ndim != 2 or inputs.ndim != 2 or inputs.shape[1] != weight.shape[1]:
        raise ValueError("Expected weight [out, in] and inputs [tokens, in]")
    if (
        weight.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or inputs.dtype != weight.dtype
    ):
        raise ValueError(
            "Weights and inputs must have the same BF16, FP16 or FP32 dtype"
        )
    if len(inputs) < 16:
        raise ValueError("AutoRound requires at least 16 calibration rows")
    if any(type(v) is not int or v < 1 for v in (group_size, iters, batch_rows)):
        raise ValueError("group_size, iters and batch_rows must be positive integers")
    n, k = weight.shape
    if not n or not k or k % group_size:
        raise ValueError("Expected positive dimensions and complete weight groups")
    if not input_partitions or any(
        type(p) is not int or p < 1 or k % (p * group_size) for p in input_partitions
    ):
        raise ValueError("Input partitions must preserve complete weight groups")
    if activation_bits == 16 and any(p != 1 for p in input_partitions):
        raise ValueError("Multiple input shards require dynamic INT8 activations")
    if not torch.isfinite(weight).all() or not torch.isfinite(inputs).all():
        raise ValueError("Weights and calibration rows must be finite")

    partitions = sorted(set(input_partitions))
    weight, inputs = weight.detach(), inputs.detach()
    linear = nn.Linear(k, n, bias=False, device="meta", dtype=weight.dtype)
    linear.weight = nn.Parameter(weight, requires_grad=False)
    wrapper = AutoRoundLinear(
        linear, bits=bits, group_size=group_size, enable_minmax_tuning=True
    )
    params = [wrapper.value, wrapper.min_scale, wrapper.max_scale]
    optimizer = SignSGD(params, lr=1 / iters)
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def sample(count):
        indices = torch.randperm(len(inputs), generator=generator, device="cpu")[:count]
        rows = inputs[indices].to(weight.device)
        return rows, F.linear(rows, weight).float()

    def loss(rows, target):
        quantized = wrapper.quantized().weight
        if activation_bits == 16:
            return F.mse_loss(F.linear(rows, quantized).float(), target)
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
                    raise ValueError("Non-finite AutoRound reconstruction loss")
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
        return wrapper.materialize(activation_bits=activation_bits)


__all__ = [
    "AutoRoundLinear",
    "AutoRoundProjectionResult",
    "AutoRoundResult",
    "DynamicInt8Input",
    "SignSGD",
    "fake_quantize_int8",
    "fake_quantize_symmetric",
    "quantize_autoround",
    "round_ste",
]
