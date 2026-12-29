"""Opt-in FP32 triangular solve for the locked Transformers GDN reference.

Only its two unit-lower solves are replaced. Normalization, decay, intra-chunk
attention and the recurrent scan remain in the original FP32 implementation.
The mode is local to this call; it does not replace torch.linalg globally.
"""

import hashlib
from importlib.metadata import version
import inspect

import torch
from torch.overrides import TorchFunctionMode
import triton
import triton.language as tl


REFERENCE_SHA256 = "e4116a769851c6a455d1a277f0b5ad777090d73c9da491a84e4e9773e17c45d6"


@triton.jit
def _unit_lower_inverse(matrix, output, N: tl.constexpr):
    batch = tl.program_id(0)
    rows = tl.arange(0, N)
    cols = tl.arange(0, N)
    inverse = tl.zeros((N, N), tl.float32)
    for row in range(N):
        coefficients = tl.load(
            matrix + batch * N * N + row * N + rows, mask=rows < row, other=0.0
        )
        correction = tl.sum(coefficients[:, None] * inverse, axis=0)
        result = (cols == row).to(tl.float32) - correction
        inverse = tl.where(rows[:, None] == row, result[None, :], inverse)
    tl.store(output + batch * N * N + rows[:, None] * N + cols[None, :], inverse)


def unit_lower_inverse(matrix):
    if (
        matrix.device.type != "npu"
        or matrix.dtype != torch.float32
        or matrix.ndim < 2
        or matrix.shape[-2:] != (64, 64)
        or matrix.numel() == 0
    ):
        raise ValueError("Require native FP32 64x64 unit-lower systems")
    matrix = matrix.contiguous()
    output = torch.empty_like(matrix)
    _unit_lower_inverse[(matrix.numel() // (64 * 64),)](matrix, output, 64)
    return output


class _FP32Solve(TorchFunctionMode):
    def __init__(self):
        self.matrix = None
        self.inverse = None
        self.calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is not torch.linalg.solve_triangular:
            return func(*args, **kwargs)
        if len(args) != 2 or kwargs != {"upper": False, "unitriangular": True}:
            raise ValueError("Unexpected GDN triangular solve signature")
        matrix, rhs = args
        if (
            rhs.device != matrix.device
            or rhs.dtype != torch.float32
            or rhs.shape[:-2] != matrix.shape[:-2]
            or rhs.shape[-2:] != (64, 128)
        ):
            raise ValueError("Unexpected GDN right-hand side")
        # The pinned reference calls twice with the same unmodified system.
        # Cache only within this invocation, retaining the tensor itself.
        if matrix is not self.matrix:
            self.inverse = unit_lower_inverse(matrix)
            self.matrix = matrix
        self.calls += 1
        return self.inverse @ rhs


def reference_fp32_solve(q, k, v, g, beta, **kwargs):
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        torch_chunk_gated_delta_rule,
    )

    if (
        q.device.type != "npu"
        or q.dtype != torch.bfloat16
        or q.ndim != 4
        or q.shape[0] != 1
        or not 1 <= q.shape[1] <= 4096
        or q.shape[-1] != 128
        or k.shape != q.shape
        or v.shape != q.shape
        or k.device != q.device
        or v.device != q.device
        or k.dtype != q.dtype
        or v.dtype != q.dtype
        or kwargs.get("chunk_size", 64) != 64
    ):
        raise ValueError(
            "FP32 GDN solve requires one native BF16 Qwen sequence and 64-token chunks"
        )
    with _FP32Solve() as mode:
        result = torch_chunk_gated_delta_rule(q, k, v, g, beta, **kwargs)
    if mode.calls != 2:
        raise RuntimeError("Reference GDN did not execute exactly two guarded solves")
    return result


def enable_fp32_prefill_solve():
    if version("vllm-plugin-fl") != "0.5.0.dev0+g4856534":
        raise RuntimeError("FP32 GDN solve requires the locked official FL wheel")
    from vllm_fl.dispatch.backends.vendor.ascend.impl import gdn_reference
    from .audit import emit

    original = gdn_reference.torch_chunk_gated_delta_rule
    if original is reference_fp32_solve:
        return
    if (
        original.__module__ != "transformers.models.qwen3_5.modeling_qwen3_5"
        or hashlib.sha256(inspect.getsource(original).encode()).hexdigest()
        != REFERENCE_SHA256
    ):
        raise RuntimeError("Unexpected GDN reference source or existing override")
    gdn_reference.torch_chunk_gated_delta_rule = reference_fp32_solve
    emit(
        "runtime_override",
        operation="gdn_prefill",
        implementation="reference_fp32_unit_lower_solve",
        reference_sha256=REFERENCE_SHA256,
    )
