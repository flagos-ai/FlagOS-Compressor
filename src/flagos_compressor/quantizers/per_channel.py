"""Per-output-channel signed INT4 with optional dynamic INT8 input calibration."""

from __future__ import annotations

import math

import torch


def _check_float(name: str, value: torch.Tensor, device: torch.device) -> None:
    if value.device != device or not value.is_floating_point():
        raise ValueError(f"{name} must be a floating-point tensor on {device}")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} contains NaN or infinity")


def _round(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (weight / scale).round_().clamp_(-8, 7)


def _fit_scale(weight: torch.Tensor, importance: torch.Tensor) -> torch.Tensor:
    # Consider both signed endpoints. A separate RMS candidate handles isolated
    # outliers beyond the clipping grid. Evaluate scales at their stored precision.
    extent = torch.maximum(
        weight.amax(-1, keepdim=True) / 7, -weight.amin(-1, keepdim=True) / 8
    ).clamp_min_(1e-10)
    rms = weight.square().mean(-1, keepdim=True).sqrt()
    scale = (rms * 0.34).clamp_min_(1e-10).bfloat16().float()
    best = torch.full_like(scale, torch.inf)
    for percent in (None, *range(100, 39, -3)):
        candidate = (
            scale if percent is None else (extent * (percent * 0.01)).bfloat16().float()
        )
        error = _round(weight, candidate).mul_(candidate).sub_(weight)
        loss = error.square_().mul_(importance).sum(-1, keepdim=True)
        scale = torch.where(loss < best, candidate, scale)
        best = torch.minimum(best, loss)

    for _ in range(2):
        codes = _round(weight, scale)
        weighted = codes * importance
        numerator = (weighted * weight).sum(-1, keepdim=True)
        denominator = (weighted * codes).sum(-1, keepdim=True).clamp_min_(1e-24)
        scale = (numerator / denominator).clamp_min_(1e-10).bfloat16().float()
    return scale


def _input_gram(
    inputs: torch.Tensor,
    shared_gram: torch.Tensor | None,
    local_weight: float,
    damping: float,
) -> torch.Tensor:
    # The local second moment sees the same dynamic A8 quantization as inference.
    x = inputs.float()
    peak = x.abs().amax(-1, keepdim=True)
    step = (peak / 127).clamp_min_(1e-12)
    xq = (x / step).round_().clamp_(-127, 127).mul_(step)
    count = peak.ne(0).sum(1, keepdim=True).float()
    gram = (xq.transpose(1, 2) / count.clamp_min(1)) @ xq

    # Shrink noisy sample estimates toward a shared prior. With no prior,
    # regularize sparse experts toward an isotropic second moment.
    reliability = count / (count + 96)
    if shared_gram is not None:
        alpha = local_weight * reliability
        gram = gram * alpha + shared_gram.float() * (1 - alpha)
    diagonal = gram.diagonal(dim1=-2, dim2=-1)
    mean = diagonal.mean(-1, keepdim=True)
    if shared_gram is None:
        mean = torch.where(mean > 1e-20, mean, torch.ones_like(mean))
        diagonal.add_(mean * (1 - reliability.flatten(1)) * 1.4)
    diagonal.add_(mean * damping).clamp_min_(1e-12)
    if not torch.isfinite(gram).all():
        raise ValueError("Non-finite input Gram matrix")
    return gram


def _refine_codes(
    weight: torch.Tensor,
    scale: torch.Tensor,
    gram: torch.Tensor,
    sweeps: int,
    block_size: int,
) -> torch.Tensor:
    codes = _round(weight, scale)
    if sweeps == 0:
        return codes
    # Keep the diagonal in FP32 for division, round GEMM operands to BF16.
    diagonal = gram.diagonal(dim1=-2, dim2=-1).unsqueeze(1)
    h = gram.bfloat16()

    def objective(error: torch.Tensor) -> torch.Tensor:
        return ((error.bfloat16() @ h).float() * error).sum(-1, keepdim=True)

    best_loss = objective(codes * scale - weight)
    best_codes = codes.clone()
    starts = range(0, weight.shape[-1], block_size)
    for sweep in range(sweeps):
        # All columns in one block use the same residual. Cast only the
        # changed columns after each update.
        residual = (codes * scale - weight).bfloat16()
        for start in starts if sweep % 2 == 0 else reversed(starts):
            part = slice(start, start + block_size)
            gradient = (residual @ h[..., part]).float()
            update = codes[..., part] - gradient / (diagonal[..., part] * scale)
            codes[..., part] = update.round_().clamp_(-8, 7)
            residual[..., part] = codes[..., part] * scale - weight[..., part]

        # Parallel coordinate updates can overshoot. Accept each row independently.
        loss = objective(codes * scale - weight)
        best_codes = torch.where(loss < best_loss, codes, best_codes)
        best_loss = torch.minimum(loss, best_loss)
        codes.copy_(best_codes)
    return best_codes


@torch.no_grad()
def quantize_per_channel_int4(
    weight: torch.Tensor,
    inputs: torch.Tensor | None = None,
    *,
    shared_gram: torch.Tensor | None = None,
    local_weight: float = 0.01,
    damping: float = 0.01,
    sweeps: int = 6,
    block_size: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return signed INT4 codes in int8 storage and one BF16 scale per output.

    Weight is [out, in] or [experts, out, in]. Calibration inputs have the
    same leading dimensions with tokens in place of outputs. Zero rows act
    as padding. Pass no inputs for weight-only clipping and least squares.

    A shared second moment X.T @ X / N can be [in, in] or one per expert.
    For n active tokens, the local estimate gets local_weight * n / (n + 96)
    and the shared estimate gets the remaining weight. With inputs, refine
    rounding against the regularized second moment of dynamically quantized
    inputs. block_size controls simultaneous updates. The scale remains
    per output channel. sweeps=0 stops after fitting the scales.
    """
    if weight.ndim not in (2, 3) or not weight.numel():
        raise ValueError("Expected nonempty [out, in] or [experts, out, in] weight")
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if type(sweeps) is not int or sweeps < 0:
        raise ValueError("sweeps must be a nonnegative integer")
    if not math.isfinite(damping) or damping < 0 or not 0 <= local_weight <= 1:
        raise ValueError("Expected finite damping >= 0 and local_weight in [0, 1]")
    _check_float("weight", weight, weight.device)
    w = weight.float().reshape(-1, *weight.shape[-2:])
    width = w.shape[-1]
    if inputs is None:
        if shared_gram is not None:
            raise ValueError("shared_gram requires calibration inputs")
        scale = _fit_scale(w, w.new_ones(1, 1, width))
        codes = _round(w, scale)
    else:
        if (
            inputs.shape[:-2] != weight.shape[:-2]
            or inputs.ndim != weight.ndim
            or inputs.shape[-1] != width
            or not inputs.numel()
        ):
            raise ValueError("inputs must match the weight batch and input width")
        _check_float("inputs", inputs, weight.device)
        if shared_gram is not None:
            shape = (width, width)
            if shared_gram.shape not in (shape, (*weight.shape[:-2], *shape)):
                raise ValueError(
                    "shared_gram must be square and match the input width and batch"
                )
            _check_float("shared_gram", shared_gram, weight.device)
        gram = _input_gram(
            inputs.reshape(len(w), -1, width), shared_gram, local_weight, damping
        )
        scale = _fit_scale(w, gram.diagonal(dim1=-2, dim2=-1).unsqueeze(1))
        codes = _refine_codes(w, scale, gram, sweeps, block_size)
    if (
        not (torch.isfinite(scale) & (scale > 0)).all()
        or not torch.isfinite(codes).all()
    ):
        raise ValueError("Invalid per-channel quantization result")
    return codes.to(torch.int8).view_as(weight), scale.bfloat16().reshape(
        *weight.shape[:-1], 1
    )
