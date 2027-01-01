"""AutoGPTQ-compatible second-order weight quantization.

The numerical flow intentionally follows AutoGPTQ's ``GPTQ.fasterquant``:
running-normalized Hessian accumulation, optional descending activation order,
static or dynamic groups, Cholesky-based error feedback, and ``g_idx`` recovery.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import math
import os

import torch

from flagos_compressor.quantizers.w8a8 import NonFiniteError, channel_int8_scales_from_maximum


@dataclass(frozen=True)
class GPTQResult:
    weight: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor
    g_idx: torch.Tensor


def _find_params(
    weight: torch.Tensor,
    *,
    bits: int,
    symmetric: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Match AutoGPTQ ``Quantizer.find_params(..., weight=True)``."""
    if weight.dim() != 2:
        raise ValueError("GPTQ parameter search requires a 2D weight")
    maxq = (1 << bits) - 1
    zeros = torch.zeros(weight.shape[0], device=weight.device, dtype=weight.dtype)
    xmin = torch.minimum(weight.min(dim=1).values, zeros)
    xmax = torch.maximum(weight.max(dim=1).values, zeros)
    if symmetric:
        xmax = torch.maximum(xmin.abs(), xmax)
        negative = xmin < 0
        xmin = torch.where(negative, -xmax, xmin)
    constant = (xmin == 0) & (xmax == 0)
    xmin = torch.where(constant, torch.full_like(xmin, -1), xmin)
    xmax = torch.where(constant, torch.ones_like(xmax), xmax)
    scale = (xmax - xmin) / maxq
    if symmetric:
        zero = torch.full_like(scale, (maxq + 1) / 2)
    else:
        zero = torch.round(-xmin / scale)
    return scale.unsqueeze(1), zero.unsqueeze(1)


def _fake_quantize(
    weight: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    *,
    bits: int,
) -> torch.Tensor:
    maxq = (1 << bits) - 1
    codes = torch.clamp(torch.round(weight / scale) + zero, 0, maxq)
    return scale * (codes - zero)


def _diagonal(work, factor, order, start, WIDTH: tl.constexpr):
    lanes = tl.arange(0, WIDTH)
    indices = start + lanes
    offsets = indices[:, None] * order + indices[None, :]
    valid = indices < order
    tile = tl.load(work + offsets, valid[:, None] & valid[None, :], other=0.)
    for column in range(WIDTH):
        pivot_column = tl.sum(tl.where(lanes[None, :] == column, tile, 0.), 1)
        pivot = tl.sum(tl.where(lanes == column, pivot_column, 0.), 0)
        divisor = tl.sqrt(tl.where(start + column < order, pivot, 1.))
        solved = tl.where(lanes >= column, pivot_column / divisor, 0.)
        tl.store(factor + indices * order + start + column, solved,
                 valid & (start + column < order))
        tile -= solved[:, None] * solved[None, :]


def _panel(work, factor, order, start, WIDTH: tl.constexpr):
    lanes = tl.arange(0, WIDTH)
    rows = start + (tl.program_id(0) + 1) * WIDTH + lanes
    cols = start + lanes
    offsets = rows[:, None] * order + cols[None, :]
    tile = tl.load(work + offsets, rows[:, None] < order, other=0.)
    for column in range(WIDTH):
        current = tl.sum(tl.where(lanes[None, :] == column, tile, 0.), 1)
        diagonal = tl.load(factor + cols * order + start + column)
        pivot = tl.sum(tl.where(lanes == column, diagonal, 0.), 0)
        solved = current / pivot
        tl.store(factor + rows * order + start + column, solved, rows < order)
        tile -= solved[:, None] * diagonal[None, :]


def _update(work, factor, order, start, WIDTH: tl.constexpr):
    row_block = tl.program_id(0)
    col_block = tl.program_id(1)
    if row_block >= col_block:
        lanes = tl.arange(0, WIDTH)
        rows = start + (row_block + 1) * WIDTH + lanes
        cols = start + (col_block + 1) * WIDTH + lanes
        panel_cols = start + lanes
        left = tl.load(factor + rows[:, None] * order + panel_cols[None, :],
                       rows[:, None] < order, other=0.)
        right = tl.load(factor + cols[:, None] * order + panel_cols[None, :],
                        cols[:, None] < order, other=0.)
        offsets = rows[:, None] * order + cols[None, :]
        valid = (rows[:, None] < order) & (cols[None, :] < order)
        tile = tl.load(work + offsets, valid, other=0.)
        tile -= tl.dot(left, tl.trans(right), input_precision="ieee")
        tl.store(work + offsets, tile, valid)


@lru_cache(maxsize=1)
def _cholesky_kernels():
    global tl
    import triton
    import triton.language as tl

    panel = triton.autotune(
        configs=[triton.Config({}, num_warps=4), triton.Config({}, num_warps=8)],
        key=["order", "WIDTH"],
    )(triton.jit(_panel))
    return triton.jit(_diagonal), panel, triton.jit(_update)


def triton_cholesky(matrix):
    diagonal, panel, update = _cholesky_kernels()
    if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]
            or matrix.dtype != torch.float32 or not matrix.is_cuda):
        raise ValueError("Expected a square FP32 matrix on a supported accelerator")
    width = 32
    order = matrix.size(0)
    if order * order > 2**31 - 1:
        raise ValueError("Matrix exceeds the 32-bit offset range")
    with torch.cuda.device(matrix.device):
        work = matrix.clone(memory_format=torch.contiguous_format)
        factor = torch.zeros_like(work)
        for start in range(0, order, width):
            diagonal[(1,)](work, factor, order, start, width)
            remaining = (order - start - 1) // width
            if remaining > 0:
                panel[(remaining,)](work, factor, order, start, width)
                update[(remaining, remaining)](work, factor, order, start, width)
        if not torch.isfinite(factor.diagonal()).all() or (factor.diagonal() <= 0).any():
            raise torch.linalg.LinAlgError("Cholesky requires a positive-definite matrix")
    return factor


def cholesky_lower(matrix: torch.Tensor) -> torch.Tensor:
    implementation = os.environ.get("FLAGOS_COMPRESSOR_CHOLESKY_IMPL", "auto")
    if implementation not in {"auto", "default", "blocked", "triton"}:
        raise ValueError(f"Unknown Cholesky implementation {implementation!r}")
    if (
        implementation != "default"
        and matrix.is_cuda
        and matrix.dtype == torch.float32
        and torch.version.hip
    ):
        return triton_cholesky(matrix)
    return torch.linalg.cholesky(matrix)


@contextmanager
def _hessian_fault_context(hessian: torch.Tensor, stage: str):
    try:
        yield
    except RuntimeError as exc:
        message = str(exc).casefold()
        if "invalid address access" not in message and "kernel vmfault" not in message:
            raise
        implementation = os.environ.get("FLAGOS_COMPRESSOR_CHOLESKY_IMPL", "auto")
        raise RuntimeError(
            f"Device memory fault observed during GPTQ Hessian factorization ({stage}): "
            f"device={hessian.device}, shape={tuple(hessian.shape)}, dtype={hessian.dtype}, "
            f"implementation={implementation}: {exc}"
        ) from exc
def _blocked_cholesky(matrix: torch.Tensor, block_size: int = 256) -> torch.Tensor:
    """Factor an SPD matrix with device-local diagonal solves and Schur updates.

    CANN 9.0's monolithic Cholesky can overflow vector-core local memory at
    Qwen3.6 Hessian widths (including 2048). Small diagonal factorizations
    avoid that kernel limit without moving the Hessian to CPU or changing
    GPTQ's damping, column order, or error-feedback algorithm.
    """
    work = matrix.clone()
    factor = torch.zeros_like(work)
    size = matrix.shape[-1]
    for start in range(0, size, block_size):
        end = min(start + block_size, size)
        diagonal = torch.linalg.cholesky(work[start:end, start:end].contiguous())
        factor[start:end, start:end] = diagonal
        if end < size:
            panel = torch.linalg.solve_triangular(
                diagonal, work[end:, start:end].mT.contiguous(), upper=False
            ).mT
            factor[end:, start:end] = panel
            work[end:, end:] -= panel @ panel.mT
    return factor


def _blocked_triangular_inverse(upper: torch.Tensor, block_size: int = 256) -> torch.Tensor:
    """Invert an upper factor using small solves and device GEMMs.

    For T = [[A, B], [0, D]], the upper-right inverse block is
    -inverse(A) @ B @ inverse(D). Recursion avoids the very slow large-RHS
    CANN triangular solve while retaining the same inverse factor.
    """
    result = torch.zeros_like(upper)

    def invert(start: int, end: int) -> None:
        size = end - start
        if size <= block_size:
            identity = torch.eye(size, dtype=upper.dtype, device=upper.device)
            result[start:end, start:end] = torch.linalg.solve_triangular(
                upper[start:end, start:end].contiguous(), identity, upper=True
            )
            return
        middle = start + size // 2
        invert(start, middle)
        invert(middle, end)
        result[start:middle, middle:end] = -(
            result[start:middle, start:middle] @ upper[start:middle, middle:end]
        ) @ result[middle:end, middle:end]

    invert(0, upper.shape[-1])
    return result


def _inverse_hessian_factor(hessian: torch.Tensor) -> torch.Tensor:
    """Return the upper factor U satisfying U.T @ U = inverse(hessian).

    With reversal matrix J, chol(J H J) = L gives H = T T.T for
    T = J L J. Thus U = inverse(T) is the desired upper factor.
    All backends use this factorization: it avoids forming inverse(H) and
    decomposing it again, as well as cholesky_inverse's torch_npu CPU fallback.
    Reversing both axes preserves GPTQ's original column order. Floating-point
    results need not be bitwise identical across devices or to the old method.
    """
    try:
        reversed_hessian = hessian.flip((-2, -1))
        with _hessian_fault_context(hessian, "Cholesky"):
            factor = (
                _blocked_cholesky(reversed_hessian)
                if hessian.device.type == "npu" and hessian.shape[-1] > 256
                else cholesky_lower(reversed_hessian)
            )
    except torch.linalg.LinAlgError as exc:
        raise RuntimeError(
            "GPTQ Hessian is not positive definite; increase damp_percent or "
            "use more calibration samples"
        ) from exc
    with _hessian_fault_context(hessian, "triangular solve"):
        upper = factor.flip((-2, -1))
        if hessian.device.type == "npu" and hessian.shape[-1] > 256:
            result = _blocked_triangular_inverse(upper)
        else:
            identity = torch.eye(hessian.shape[-1], dtype=hessian.dtype, device=hessian.device)
            result = torch.linalg.solve_triangular(upper, identity, upper=True)
    with _hessian_fault_context(hessian, "finite check"):
        if not torch.isfinite(result).all():
            raise RuntimeError(
                "GPTQ Hessian factor contains NaN or infinity; increase damp_percent "
                "or use more calibration samples"
            )
    return result


class GPTQQuantizer:
    """Collect a Linear input Hessian and quantize one 2D weight matrix."""

    def __init__(self, weight: torch.Tensor, *, bits: int = 4, symmetric: bool = True):
        if weight.dim() != 2:
            raise ValueError(f"GPTQ requires a 2D weight, got {weight.dim()}D")
        if bits not in {4, 8}:
            raise ValueError("GPTQ currently supports 4-bit and 8-bit weights")
        self.weight = weight
        self.bits = bits
        self.symmetric = symmetric
        self.columns = int(weight.shape[1])
        self.hessian = torch.zeros(
            (self.columns, self.columns),
            dtype=torch.float32,
            device=weight.device,
        )
        self.num_samples = 0

    @torch.no_grad()
    def add_batch(self, inputs: torch.Tensor) -> None:
        """Accumulate the exact running-normalized Hessian used by AutoGPTQ."""
        if inputs.dim() == 2:
            inputs = inputs.unsqueeze(0)
        if inputs.dim() < 2 or inputs.shape[-1] != self.columns:
            raise ValueError(
                f"Expected GPTQ inputs ending in {self.columns}, got {tuple(inputs.shape)}"
            )
        if inputs.numel() == 0:
            return
        batch_samples = int(inputs.shape[0])
        if inputs.dim() == 3:
            inputs = inputs.reshape(-1, inputs.shape[-1])
        else:
            inputs = inputs.reshape(-1, inputs.shape[-1])
        inputs = inputs.t()
        new_total = self.num_samples + batch_samples
        self.hessian.mul_(self.num_samples / new_total)
        self.num_samples = new_total
        normalized = math.sqrt(2 / self.num_samples) * inputs.float()
        self.hessian.add_(normalized.matmul(normalized.t()))

    @torch.no_grad()
    def quantize(
        self,
        *,
        block_size: int = 128,
        damp_percent: float = 0.01,
        group_size: int | None = -1,
        desc_act: bool = False,
        static_groups: bool = False,
        scale_dtype: torch.dtype = torch.float32,
    ) -> GPTQResult:
        """Use None for channel INT8 codes and -1 for one full-width native group."""
        if self.num_samples == 0:
            raise RuntimeError("GPTQ requires at least one calibration batch")
        if block_size <= 0 or not 0 < damp_percent < 1:
            raise ValueError("Invalid GPTQ block_size or damp_percent")
        channelwise = group_size is None
        if channelwise or group_size == -1:
            group_size = self.columns
        if group_size <= 0 or self.columns % group_size:
            raise ValueError(
                f"in_features={self.columns} must be divisible by group_size={group_size}"
            )

        weight = self.weight.detach().float().clone()
        # Check before zeroing dead columns, including when called without the runner.
        if channelwise and not torch.isfinite(weight).all():
            raise NonFiniteError("non-finite weights")
        hessian = self.hessian.clone()
        dead = torch.diag(hessian) == 0
        hessian[dead, dead] = 1
        weight[:, dead] = 0

        static_params: list[tuple[torch.Tensor, torch.Tensor]] = []
        scale_parts: list[torch.Tensor] = []
        zero_parts: list[torch.Tensor] = []
        channel_scale = None
        if channelwise:
            if self.bits != 8 or not self.symmetric:
                raise ValueError("Channel INT8 export requires symmetric 8-bit full-row scales")
            maximum = weight.abs().amax(dim=1, keepdim=True)
            channel_scale = channel_int8_scales_from_maximum(maximum, scale_dtype)
            scale_parts.append(channel_scale)
            zero_parts.append(torch.zeros_like(channel_scale))
            channel_scale = channel_scale.float().flatten()
        elif static_groups:
            for start in range(0, self.columns, group_size):
                params = _find_params(
                    weight[:, start : start + group_size],
                    bits=self.bits,
                    symmetric=self.symmetric,
                )
                static_params.append(params)
                scale_parts.append(params[0])
                zero_parts.append(params[1])

        permutation = torch.arange(self.columns, device=weight.device)
        if desc_act:
            permutation = torch.argsort(torch.diag(hessian), descending=True)
            weight = weight[:, permutation]
            hessian = hessian[permutation][:, permutation]
        inverse_permutation = torch.argsort(permutation)

        damp = damp_percent * torch.mean(torch.diag(hessian))
        diagonal = torch.arange(self.columns, device=weight.device)
        hessian[diagonal, diagonal] += damp
        hessian_inverse = _inverse_hessian_factor(hessian)

        # Each block is cloned before processing. Reuse its input storage for
        # floating codes so feedback can be checked once, before the INT8 cast.
        quantized = weight if channel_scale is not None else torch.empty_like(weight)
        current_params: tuple[torch.Tensor, torch.Tensor] | None = None
        for block_start in range(0, self.columns, block_size):
            block_end = min(block_start + block_size, self.columns)
            block_weight = weight[:, block_start:block_end].clone()
            block_error = torch.zeros_like(block_weight)
            block_inverse = hessian_inverse[
                block_start:block_end, block_start:block_end
            ]

            for offset in range(block_end - block_start):
                column_index = block_start + offset
                column = block_weight[:, offset]
                divisor = block_inverse[offset, offset]

                if channel_scale is not None:
                    code = torch.round(column / channel_scale)
                    quantized[:, column_index] = code
                    qcolumn = code.clamp(-128, 127) * channel_scale
                else:
                    if static_groups:
                        original_index = int(permutation[column_index]) if desc_act else column_index
                        current_params = static_params[original_index // group_size]
                    elif column_index % group_size == 0:
                        current_params = _find_params(
                            weight[:, column_index : column_index + group_size],
                            bits=self.bits,
                            symmetric=self.symmetric,
                        )
                        scale_parts.append(current_params[0])
                        zero_parts.append(current_params[1])
                    assert current_params is not None
                    scale, zero = current_params
                    qcolumn = _fake_quantize(
                        column.unsqueeze(1), scale, zero, bits=self.bits
                    ).flatten()
                    quantized[:, column_index] = qcolumn
                error = (column - qcolumn) / divisor
                block_weight[:, offset:] -= error.unsqueeze(1).matmul(
                    block_inverse[offset, offset:].unsqueeze(0)
                )
                block_error[:, offset] = error

            weight[:, block_end:] -= block_error.matmul(
                hessian_inverse[block_start:block_end, block_end:]
            )

        if channel_scale is not None:
            if not torch.isfinite(quantized).all():
                raise NonFiniteError("non-finite GPTQ codes")
            quantized = quantized.clamp_(-128, 127).to(torch.int8)

        if static_groups and desc_act:
            g_idx = permutation.to(torch.int32) // group_size
        else:
            g_idx = torch.arange(
                self.columns, device=quantized.device, dtype=torch.int32
            ) // group_size
        if desc_act:
            quantized = quantized[:, inverse_permutation]
            g_idx = g_idx[inverse_permutation]

        scales = torch.cat(scale_parts, dim=1)
        zeros = torch.cat(zero_parts, dim=1)
        result_weight = quantized.reshape(self.weight.shape)
        if channel_scale is None:
            result_weight = result_weight.to(self.weight.dtype)
        return GPTQResult(
            weight=result_weight,
            scales=scales,
            zeros=zeros,
            g_idx=g_idx,
        )


__all__ = ["GPTQQuantizer", "GPTQResult"]
