"""Experimental host Eigen solver for the pinned reference GDN, opt-in only.

FP32 triangular systems cross the host/device boundary. Packed model weights
and their GEMMs stay on NPU. This diagnostic path is not a release default.
"""

import ctypes
import hashlib
from importlib.metadata import version
import inspect
import os
from pathlib import Path

import torch
from torch.overrides import TorchFunctionMode

REFERENCE_SHA256 = "e4116a769851c6a455d1a277f0b5ad777090d73c9da491a84e4e9773e17c45d6"
LIBRARY_SHA256 = "ac62051fb815485be2181eb94e3d9b8d9d4194b695fce52219f373ef49b08027"
_LIBRARY = None
_LIBRARY_PATH = None
_RECORDED = False


def library():
    global _LIBRARY, _LIBRARY_PATH
    if _LIBRARY is None:
        path = Path(
            os.getenv("FLAGOS_COMPRESSOR_NPU_GDN_HOST_LIBRARY")
            or Path(__file__).with_name("_gdn_host_solver.so")
        ).resolve()
        if not path.is_file():
            raise RuntimeError(
                "Build the pinned host GDN solver and set "
                "FLAGOS_COMPRESSOR_NPU_GDN_HOST_LIBRARY to its library path"
            )
        if hashlib.sha256(path.read_bytes()).hexdigest() != LIBRARY_SHA256:
            raise RuntimeError(
                "Host GDN solver library differs from the validated build"
            )
        _LIBRARY = ctypes.CDLL(str(path))
        _LIBRARY.lower_solve.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        _LIBRARY.lower_solve.restype = ctypes.c_int
        _LIBRARY_PATH = str(path)
    return _LIBRARY


class _HostSolve(TorchFunctionMode):
    def __init__(self):
        self.calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        global _RECORDED
        kwargs = kwargs or {}
        if func is not torch.linalg.solve_triangular:
            return func(*args, **kwargs)
        if len(args) != 2 or kwargs != dict(upper=False, unitriangular=True):
            raise ValueError("Unexpected GDN triangular solve signature")
        a, b = args
        if (
            a.device.type != "npu"
            or b.device != a.device
            or a.dtype != torch.float32
            or b.dtype != torch.float32
            or a.ndim < 2
            or a.shape[:-2] != b.shape[:-2]
            or a.shape[-2:] != (64, 64)
            or b.shape[-2:] != (64, 128)
            or a.numel() == 0
        ):
            raise ValueError("Host GDN solve requires native FP32 64x64/64x128 systems")
        cpu_a = a.cpu().contiguous()
        cpu_b = b.cpu().contiguous()
        cpu_a.diagonal(dim1=-2, dim2=-1).fill_(1.0)
        cpu_out = torch.empty_like(cpu_b)
        code = library().lower_solve(
            cpu_a.data_ptr(),
            cpu_b.data_ptr(),
            cpu_out.data_ptr(),
            a.numel() // 4096,
            64,
            128,
            4,
        )
        if code:
            raise RuntimeError("Host GDN solver rejected its input")
        result = cpu_out.to(b.device)
        self.calls += 1
        if not _RECORDED:
            from .audit import emit

            emit(
                "gdn_host_solve_executed",
                implementation="reference_host_eigen_solve",
                library_sha256=LIBRARY_SHA256,
                library_path=_LIBRARY_PATH,
                eigen_version="3.4.0",
                host_threads=4,
                triangular_shape=list(a.shape),
                rhs_shape=list(b.shape),
                model_weights_offloaded=False,
            )
            _RECORDED = True
        return result


def reference_host_solve(q, k, v, g, beta, **kwargs):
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
            "Host GDN solve requires one native BF16 Qwen sequence and 64-token chunks"
        )
    with _HostSolve() as mode:
        result = torch_chunk_gated_delta_rule(q, k, v, g, beta, **kwargs)
    if mode.calls != 2:
        raise RuntimeError("Reference GDN did not execute exactly two guarded solves")
    return result


def enable_host_prefill_solve():
    if version("vllm-plugin-fl") != "0.5.0.dev0+g4856534":
        raise RuntimeError("Host GDN solve requires the locked official FL wheel")
    from vllm_fl.dispatch.backends.vendor.ascend.impl import gdn_reference
    from .audit import emit

    original = gdn_reference.torch_chunk_gated_delta_rule
    if original is reference_host_solve:
        return
    if (
        original.__module__ != "transformers.models.qwen3_5.modeling_qwen3_5"
        or hashlib.sha256(inspect.getsource(original).encode()).hexdigest()
        != REFERENCE_SHA256
    ):
        raise RuntimeError("Unexpected GDN reference source or existing override")
    library()
    gdn_reference.torch_chunk_gated_delta_rule = reference_host_solve
    emit(
        "runtime_override",
        operation="gdn_prefill",
        implementation="reference_host_eigen_solve",
        reference_sha256=REFERENCE_SHA256,
        library_sha256=LIBRARY_SHA256,
        library_path=_LIBRARY_PATH,
        host_threads=4,
        model_weights_offloaded=False,
    )
