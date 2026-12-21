"""QQQ-style W4A8 calibration for BF16 projections with a shared input scale.

The caller owns the model graph. Search one scale for all consumers of the
same activation, then apply the reciprocal scale exactly once on their input.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..packing.autogptq import AutoGPTQPacked, pack_autogptq
from .gptq import GPTQQuantizer, HessianNotPositiveDefiniteError


@dataclass(frozen=True)
class QQQProjection:
    """One projection and its natural calibration rows, before folding.

    Members of a bank (e.g. routed experts) share a relative error objective.
    The optional output callback can apply a gate and routing weights before
    measuring reconstruction error. Its rows must match the supplied inputs.
    """

    weight: torch.Tensor
    inputs: torch.Tensor
    input_partitions: tuple[int, ...] = (1,)
    bank: str = "default"
    output: Callable[[torch.Tensor], torch.Tensor] | None = None


@dataclass(frozen=True)
class QQQResult:
    packed: AutoGPTQPacked
    smooth: torch.Tensor
    input_partitions: tuple[int, ...]
    hessian_dtype: torch.dtype


def _validate(projection: QQQProjection, group_size: int) -> tuple[int, ...]:
    w, x = projection.weight, projection.inputs
    if w.ndim != 2 or x.ndim != 2 or w.shape[1] != x.shape[1] or len(x) < 16:
        raise ValueError("Expected [N,K] weights and at least 16 [K] calibration rows")
    if w.dtype != torch.bfloat16 or x.dtype != torch.bfloat16 or w.device != x.device:
        raise ValueError("QQQ expects BF16 weights and inputs on the same device")
    if not w.numel() or w.shape[0] % 8 or w.shape[1] % 8:
        raise ValueError("Both INT4 packing dimensions must be positive multiples of 8")
    if type(group_size) is not int or group_size <= 0:
        raise ValueError("group_size must be a positive integer")
    if not projection.input_partitions or any(
        type(p) is not int or p < 1 or w.shape[1] % (p * group_size)
        for p in projection.input_partitions
    ):
        raise ValueError("Each input partition must contain complete INT4 groups")
    if not torch.isfinite(x).all() or not torch.isfinite(w).all():
        raise ValueError("Non-finite calibration inputs or weights")
    return tuple(sorted(set(projection.input_partitions)))


def _qdq(x: torch.Tensor, partitions: int) -> torch.Tensor:
    # The BF16 rounding boundary precedes per-token absmax on each K shard.
    rows = x.to(torch.bfloat16).float().reshape(len(x), partitions, -1)
    step = (rows.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-12)
    return ((rows / step).round().clamp(-127, 127) * step).reshape_as(x)


def _search_weight(w: torch.Tensor, group_size: int) -> torch.Tensor:
    # Inexpensive rounding proxy only for ranking OS+ scales. Export uses GPTQ.
    groups = w.to(torch.bfloat16).float().reshape(w.shape[0], -1, group_size)
    step = groups.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 7.5
    return ((groups / step).round().clamp(-8, 7) * step).reshape_as(w)


def _output(p: QQQProjection, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    y = F.linear(x.float(), w.float()).to(torch.bfloat16)
    if p.output is not None:
        y = p.output(y)
    return y.float()


@torch.no_grad()
def search_qqq_scale(
    projections: Sequence[QQQProjection],
    *,
    group_size: int = 128,
    search_rows: int = 128,
    steps: int | None = None,
) -> torch.Tensor:
    """Choose a common OS+ scale using the mean of worst-shard bank errors.

    All rows contribute extrema. Only the fixed prefix of each training
    reservoir is used for reconstruction. Do not include held-out rows.
    """
    if not projections or type(search_rows) is not int or search_rows < 16:
        raise ValueError("Provide at least one projection and search_rows >= 16")
    if steps is not None and (type(steps) is not int or steps < 1):
        raise ValueError("steps must be a positive integer")
    layouts = {}
    maxima = None
    for p in projections:
        parts = _validate(p, group_size)
        if layouts.setdefault(p.bank, parts) != parts:
            raise ValueError("All members of a bank need the same input partitions")
        peak = p.inputs.abs().amax(0).float()
        if maxima is not None and (
            peak.shape != maxima.shape or peak.device != maxima.device
        ):
            raise ValueError("A shared scale requires a common input width and device")
        maxima = peak if maxima is None else torch.maximum(maxima, peak)

    bound = float(maxima.max())
    identity = torch.ones_like(maxima)
    if bound <= 0.1:
        return identity
    # Bound the automatic grid for extreme BF16 outliers. Stream candidates
    # rather than retaining one full reconstruction per threshold.
    count = steps if steps is not None else min(4096, max(100, int(bound / 0.5)))

    def candidate(index: int) -> torch.Tensor:
        if index == 0:
            return identity
        threshold = max(0.1, bound - (bound - 0.1) * index / count)
        return (maxima / threshold).clamp_min(1)

    # Accumulate scalar losses on the weight device. Each reference forward
    # runs once and a large expert bank never retains all its output tensors.
    energies = {}
    errors = {
        (name, n): maxima.new_zeros(count + 1)
        for name, layout in layouts.items()
        for n in layout
    }
    for p in projections:
        x = p.inputs[:search_rows].float()
        weight = p.weight.float()
        ref = _output(p, x, weight)
        energy = ref.square().sum().clamp_min(1e-20)
        energies[p.bank] = energies.get(p.bank, 0.0) + energy
        for index in range(count + 1):
            scale = candidate(index)
            proxy = _search_weight(weight * scale, group_size)
            for n in layouts[p.bank]:
                pred = _output(p, _qdq(x / scale, n), proxy)
                errors[p.bank, n][index] += (pred - ref).square().sum()
    losses = torch.stack(
        [
            torch.stack([errors[name, n] for n in layout]).amax(0) / energies[name]
            for name, layout in layouts.items()
        ]
    ).mean(0)
    if not torch.isfinite(losses).all():
        raise ValueError("Non-finite OS+ objective")
    return candidate(int(losses.argmin()))


@torch.no_grad()
def quantize_qqq(
    projection: QQQProjection,
    *,
    smooth: torch.Tensor | None = None,
    group_size: int = 128,
    damp_percent: float = 0.01,
) -> QQQResult:
    """Quantize one projection with A8-aware GPTQ and native AutoGPTQ packing.

    Supply a shared scale for a fan-out, or ones for an already folded
    projection. Omitting it searches an independent scale for this projection.
    """
    parts = _validate(projection, group_size)
    w, x = projection.weight, projection.inputs
    if smooth is None:
        smooth = search_qqq_scale([projection], group_size=group_size)
    if smooth.shape != (w.shape[1],) or smooth.device != w.device:
        raise ValueError(
            "Expected one smooth scale per input channel on the weight device"
        )
    smooth = smooth.detach().float().clone()
    if not torch.isfinite(smooth).all() or not (smooth > 0).all():
        raise ValueError("Expected finite, positive smooth scales")
    folded = (w.float() * smooth).to(torch.bfloat16).float()
    inputs = (x.float() / smooth).to(torch.bfloat16)
    if not torch.isfinite(folded).all() or not torch.isfinite(inputs).all():
        raise ValueError("Non-finite projection after folding")

    def reconstruct(dtype):
        quantizer = GPTQQuantizer(folded, bits=4, symmetric=True, hessian_dtype=dtype)
        for n in parts:
            quantizer.add_batch(_qdq(inputs, n))
        if not torch.isfinite(quantizer.hessian).all():
            raise ValueError("Non-finite A8 Hessian")
        return quantizer.quantize(
            group_size=group_size,
            block_size=128,
            damp_percent=damp_percent,
            desc_act=False,
        )

    precision = torch.float32
    try:
        result = reconstruct(precision)
    except HessianNotPositiveDefiniteError:
        # Leave the exception scope before allocating a second K x K matrix.
        precision = torch.float64
    if precision == torch.float64:
        result = reconstruct(precision)
    packed = pack_autogptq(
        result.weight,
        result.scales,
        result.zeros,
        result.g_idx,
        bits=4,
        scale_dtype=torch.bfloat16,
    )
    if not torch.isfinite(packed.scales).all() or not (packed.scales > 0).all():
        raise ValueError("Invalid packed QQQ scales")
    return QQQResult(packed, smooth.cpu(), parts, precision)
