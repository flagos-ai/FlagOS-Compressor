"""AutoAWQ-compatible scale search, clipping, and pseudo quantization."""

from __future__ import annotations

import copy

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from flagos_compressor.quantizers.w8a8 import (
    fake_quantize_input,
    quantize_channel_int8,
    quantized_linear_inputs,
)


@dataclass(frozen=True)
class AWQTensorResult:
    weight: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor | None


@torch.no_grad()
def pseudo_quantize_awq(
    weight: torch.Tensor,
    *,
    bits: int = 4,
    group_size: int = 128,
    zero_point: bool = True,
) -> AWQTensorResult:
    """AWQ group-wise asymmetric fake quantization for a 2D weight."""
    if weight.dim() != 2:
        raise ValueError("AWQ requires a 2D weight")
    if bits not in (4, 8):
        raise ValueError("AWQ calibration supports 4-bit and 8-bit weights")
    original_shape = weight.shape
    if group_size <= 0:
        group_size = int(original_shape[-1])
    if original_shape[-1] % group_size:
        raise ValueError(
            f"in_features={original_shape[-1]} must be divisible by group_size={group_size}"
        )
    groups = weight.reshape(-1, group_size)
    if not torch.isfinite(groups).all().item():
        raise ValueError("Cannot AWQ-quantize NaN or infinity")

    if zero_point:
        maximum = groups.amax(dim=1, keepdim=True)
        minimum = groups.amin(dim=1, keepdim=True)
        max_int = (1 << bits) - 1
        scales = (maximum - minimum).clamp(min=1e-5) / max_int
        zeros = (-torch.round(minimum / scales)).clamp_(0, max_int)
        fake = (
            torch.clamp(torch.round(groups / scales) + zeros, 0, max_int) - zeros
        ) * scales
        zeros_out = zeros.view(original_shape[0], -1)
    else:
        maximum = groups.abs().amax(dim=1, keepdim=True).clamp(min=1e-5)
        max_int = (1 << (bits - 1)) - 1
        min_int = -(1 << (bits - 1))
        scales = maximum / max_int
        fake = torch.clamp(torch.round(groups / scales), min_int, max_int) * scales
        zeros_out = None

    return AWQTensorResult(
        weight=fake.reshape(original_shape),
        scales=scales.view(original_shape[0], -1),
        zeros=zeros_out,
    )


def _first_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output:
        return output[0]
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    raise TypeError(f"Cannot extract a tensor from {type(output).__name__}")


def _mse_chunked(left: torch.Tensor, right: torch.Tensor, max_bytes: int) -> float:
    left = left.reshape(-1)
    right = right.reshape(-1)
    chunk_size = max(1, min(left.numel(), max_bytes // (left.element_size() * 2)))
    loss = 0.0
    for lchunk, rchunk in zip(
        torch.split(left, chunk_size), torch.split(right, chunk_size)
    ):
        loss += (lchunk.float() - rchunk.float()).pow(2).sum().item()
    return loss / max(1, left.numel())


@torch.no_grad()
def search_awq_scale(
    module: nn.Module,
    linears: Iterable[nn.Linear],
    inputs: torch.Tensor,
    *,
    kwargs: dict[str, Any] | None = None,
    group_size: int = 128,
    bits: int = 4,
    zero_point: bool = True,
    duo_scaling: bool = True,
    n_grid: int = 20,
    max_chunk_memory: int = 1024 * 1024 * 1024,
    channel_scale_dtype: torch.dtype | None = None,
    linear_schemes: list[tuple[int, int, bool]] | None = None,
) -> torch.Tensor:
    """Run AutoAWQ's output-MSE grid search for one scaling relationship."""
    linears = list(linears)
    if not linears:
        raise ValueError("AWQ scale search requires at least one Linear")
    schemes = (
        linear_schemes
        if linear_schemes is not None
        else [(bits, group_size, zero_point)] * len(linears)
    )
    if len(schemes) != len(linears) or any(
        bits not in (4, 8) or group <= 0 or linear.in_features % group
        for linear, (bits, group, _) in zip(linears, schemes)
    ):
        raise ValueError("AWQ scale search requires one valid scheme per Linear")
    if channel_scale_dtype is not None and any(
        bits != 8 or zero or group != linear.in_features
        for linear, (bits, group, zero) in zip(linears, schemes)
    ):
        raise ValueError("AWQ W8A8 requires symmetric per-output-channel INT8 weights")
    kwargs = dict(kwargs or {})
    device = next(module.parameters()).device
    inputs = inputs.to(device)

    # A shared scale search can include projections with different group sizes.
    weight_sum = torch.zeros(linears[0].in_features, device=device, dtype=torch.float32)
    weight_rows = 0
    for linear, (_, local_group, _) in zip(linears, schemes):
        normalized = linear.weight.reshape(-1, local_group).abs()
        normalized = normalized / (normalized.amax(dim=1, keepdim=True) + 1e-6)
        weight_sum.add_(normalized.reshape_as(linear.weight).float().sum(dim=0))
        weight_rows += linear.out_features
    weight_mean = weight_sum / weight_rows
    del normalized, weight_sum
    input_mean = inputs.detach().abs().reshape(-1, inputs.shape[-1]).float().mean(dim=0)

    def forward():
        # Each candidate starts from the captured state, including caches that
        # the model creates even when use_cache=False.
        prepared = dict(kwargs)
        for name in ("past_key_values", "past_key_value", "shared"):
            if prepared.get(name) is not None:
                prepared[name] = copy.deepcopy(prepared[name])
        return _first_tensor(module(inputs, **prepared))

    reference = forward().detach()
    original_weights = [linear.weight.detach().clone() for linear in linears]
    best_error = float("inf")
    best_scales: torch.Tensor | None = None

    # Score the identity transform first so ties preserve the original weights.
    first_index = -1 if channel_scale_dtype is not None else 0
    for grid_index in range(first_index, n_grid):
        ratio = grid_index / n_grid
        if grid_index == -1:
            scales = torch.ones_like(input_mean)
        elif duo_scaling:
            scales = (
                input_mean.pow(ratio) / (weight_mean.pow(1 - ratio) + 1e-4)
            ).clamp(min=1e-4)
        else:
            scales = input_mean.pow(ratio).clamp(min=1e-4)
        scales = scales / torch.sqrt(scales.max() * scales.min())
        scales[~torch.isfinite(scales)] = 1
        scale_view = scales.to(device).view(1, -1)

        try:
            for linear, (local_bits, local_group, local_zero_point) in zip(
                linears, schemes
            ):
                # Match apply_awq_scale's in-place storage rounding before
                # fake quantization, while retaining FP32 scale statistics.
                scaled = (linear.weight.data * scale_view).to(linear.weight.dtype)
                if channel_scale_dtype is not None:
                    codes, step = quantize_channel_int8(scaled, channel_scale_dtype)
                    linear.weight.copy_(codes.float() * step.float())
                else:
                    rounded = pseudo_quantize_awq(
                        scaled,
                        bits=local_bits,
                        group_size=local_group,
                        zero_point=local_zero_point,
                    )
                    linear.weight.copy_(rounded.weight / scale_view)
            if channel_scale_dtype is not None:
                # Replay the original module. Only mapped consumers see Q_a(X/S).
                with quantized_linear_inputs(linears, scales):
                    candidate = forward()
            else:
                candidate = forward()
            error = _mse_chunked(reference, candidate, max_chunk_memory)
            if error < best_error:
                best_error = error
                best_scales = scales.detach().clone()
        finally:
            for linear, original in zip(linears, original_weights):
                linear.weight.copy_(original)

    if best_scales is None:
        raise RuntimeError("AWQ scale search found no finite candidate")
    return best_scales.cpu()


@torch.no_grad()
def search_w8a8_clip(
    weight: torch.Tensor,
    inputs: torch.Tensor,
    *,
    scale_dtype: torch.dtype,
    n_grid: int,
    sample_tokens: int = 512,
    output_chunk_size: int = 256,
) -> torch.Tensor:
    """Score per-channel clipping against the floating output, including A8 error."""
    features = inputs.reshape(-1, weight.shape[1])
    stride = max(1, (len(features) + sample_tokens - 1) // sample_tokens)
    features = features[::stride].to(weight.device)
    rounded_inputs = fake_quantize_input(features)
    results = []
    for current in weight.split(output_chunk_size):
        reference = features.matmul(current.T).float()
        maximum = current.abs().amax(dim=1, keepdim=True)
        best = maximum
        minimum_error = torch.full_like(maximum, torch.inf, dtype=torch.float32)
        for index in range(max(1, n_grid // 2)):
            limit = maximum * (1 - index / n_grid)
            codes, step = quantize_channel_int8(current.clamp(-limit, limit), scale_dtype)
            rounded = (codes.float() * step.float()).to(weight.dtype)
            output = rounded_inputs.matmul(rounded.T)
            error = (output.float() - reference).square().mean(dim=0).view(-1, 1)
            better = error < minimum_error
            best = torch.where(better, limit, best)
            minimum_error = torch.where(better, error, minimum_error)
        results.append(best)
    return torch.cat(results).unsqueeze(-1).cpu()


@torch.no_grad()
def search_awq_clip(
    weight: torch.Tensor,
    inputs: torch.Tensor,
    *,
    group_size: int = 128,
    bits: int = 4,
    zero_point: bool = True,
    n_grid: int = 20,
    max_shrink: float = 0.5,
    sample_tokens: int = 512,
    output_chunk_size: int = 256,
) -> torch.Tensor:
    """Return AutoAWQ per-output/per-group symmetric clipping maxima."""
    if weight.dim() != 2 or inputs.shape[-1] != weight.shape[1]:
        raise ValueError("AWQ clipping inputs do not match the weight")
    out_features, in_features = weight.shape
    if in_features % group_size:
        raise ValueError("AWQ clipping group_size must divide in_features")
    features = inputs.reshape(-1, in_features)
    step = max(1, features.shape[0] // sample_tokens)
    features = features[::step].reshape(1, -1, in_features // group_size, group_size)
    grouped_weight = weight.reshape(out_features, 1, -1, group_size)
    results: list[torch.Tensor] = []

    for start in range(0, out_features, output_chunk_size):
        current = grouped_weight[start : start + output_chunk_size]
        maximum = current.abs().amax(dim=-1, keepdim=True)
        best_maximum = maximum.clone()
        minimum_error = torch.full_like(maximum, float("inf"))
        current_features = features.to(current.device)
        reference = (current_features * current).sum(dim=-1)
        for shrink_index in range(int(max_shrink * n_grid)):
            candidate_maximum = maximum * (1 - shrink_index / n_grid)
            clipped = torch.clamp(current, -candidate_maximum, candidate_maximum)
            fake = pseudo_quantize_awq(
                clipped.reshape(-1, group_size),
                bits=bits,
                group_size=group_size,
                zero_point=zero_point,
            ).weight.reshape_as(clipped)
            candidate = (current_features * fake).sum(dim=-1)
            error = (candidate - reference).pow(2).mean(dim=1).reshape_as(minimum_error)
            better = error < minimum_error
            minimum_error[better] = error[better]
            best_maximum[better] = candidate_maximum[better]
        results.append(best_maximum)
    return torch.cat(results, dim=0).squeeze(1).detach().cpu()


@torch.no_grad()
def apply_awq_clip(weight: torch.Tensor, maximum: torch.Tensor) -> None:
    original_shape = weight.shape
    grouped = weight.reshape(*maximum.shape[:2], -1)
    grouped.clamp_(-maximum.to(weight.device), maximum.to(weight.device))
    weight.copy_(grouped.reshape(original_shape))


@torch.no_grad()
def apply_awq_scale(
    previous: nn.Module,
    linears: Iterable[nn.Module],
    scales: torch.Tensor,
    *,
    power_of_two: bool = False,
) -> torch.Tensor | None:
    """Apply AWQ equalization and return retry scales when requested."""
    linears = list(linears)
    if not linears:
        raise ValueError("AWQ scaling requires at least one balance Linear")
    input_device = scales.device
    scales = scales.to(linears[0].weight.device)
    if power_of_two:
        scales = scales.log2().round().exp2()
    if isinstance(previous, nn.Linear):
        previous.weight[-scales.numel() :].div_(scales.view(-1, 1))
        if previous.bias is not None:
            previous.bias[-scales.numel() :].div_(scales)
    elif hasattr(previous, "weight") and previous.weight is not None:
        # Some RMSNorm implementations store a zero-centered parameter and use
        # ``1 + weight`` in forward.  Equalizing the raw parameter would break
        # the algebraic identity; transform its effective weight instead.
        class_name = previous.__class__.__name__.lower().replace("_", "")
        zero_centered_families = (
            "gemma",
            "minimaxm3",
            "qwen35",
            "qwen3next",
        )
        if any(token in class_name for token in zero_centered_families):
            if power_of_two:
                weight = previous.weight
                target = (1 + weight.float()) / scales
                stored = (target - 1).to(weight.dtype)
                exact = 1 + stored.float() == target
                scales = torch.where(exact, scales, 1)
                weight.copy_(torch.where(exact & (scales != 1), stored, weight))
            else:
                previous.weight.add_(1).div_(scales).sub_(1)
        else:
            previous.weight.div_(scales)
        if getattr(previous, "bias", None) is not None:
            previous.bias.div_(scales)
    else:
        raise NotImplementedError(
            f"AWQ scaling does not support previous module {type(previous).__name__}"
        )
    for linear in linears:
        if linear.weight.dim() != 2 or linear.weight.shape[1] != scales.numel():
            raise ValueError(
                "AWQ balance weight must be 2D with input features matching scales"
            )
        linear.weight.mul_(scales.view(1, -1))
    if power_of_two:
        return scales.to(input_device)
    return None


def should_skip_awq_clip(module_name: str) -> bool:
    return any(token in module_name for token in ("q_", "k_", "query", "key", "Wqkv"))


__all__ = [
    "AWQTensorResult",
    "apply_awq_clip",
    "apply_awq_scale",
    "pseudo_quantize_awq",
    "search_awq_clip",
    "search_w8a8_clip",
    "search_awq_scale",
    "should_skip_awq_clip",
]
