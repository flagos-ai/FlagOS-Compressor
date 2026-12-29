"""Opt-in use of the locked FL/FlagGems GDN kernel for single-sequence prefill.

FL's prefill wrapper already handles convolution, normalization, gating and
[H,V,K] cache conversion. Replace only its [B,T,H,D] recurrence call. Explicit
sequence boundaries select the working variable-length kernel branch in the
official image; the equal-length branch has an undefined chunk index.
"""

from importlib.metadata import version
import os


def single_sequence_chunk(
    q, k, v, g, beta, *, initial_state=None, output_final_state=False,
    use_qk_l2norm_in_kernel=False,
):
    import torch
    from vllm_fl.dispatch.backends.vendor.ascend.impl.fla.chunk import (
        chunk_gated_delta_rule,
    )

    if (
        q.device.type != "npu" or q.dtype != torch.bfloat16
        or q.ndim != 4 or q.shape[0] != 1 or not 1 <= q.shape[1] <= 4096
        or q.shape != k.shape or q.shape != v.shape or q.shape[-1] != 128
        or k.dtype != q.dtype or v.dtype != q.dtype
    ):
        raise ValueError("Fast GDN requires one BF16 Qwen sequence, head dimension 128, length 1..4096")
    intermediate_dtype = os.getenv("FLAGOS_COMPRESSOR_NPU_GDN_INTERMEDIATE_DTYPE", "bf16")
    if intermediate_dtype not in {"bf16", "fp16"}:
        raise ValueError("GDN intermediate dtype must be bf16 or fp16")
    kernel_inputs = (q, k, v)
    if intermediate_dtype == "fp16":
        kernel_inputs = tuple(value.to(torch.float16) for value in kernel_inputs)
        if not all(torch.isfinite(value).all() for value in kernel_inputs):
            raise ValueError("GDN input cannot be represented as finite FP16")
    result, final_state = chunk_gated_delta_rule(
        *kernel_inputs, g, beta,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        cu_seqlens=torch.tensor([0, q.shape[1]], device=q.device, dtype=torch.int32),
    )
    return result.to(q.dtype), final_state


def enable_fast_prefill():
    if version("vllm-plugin-fl") != "0.5.0.dev0+g4856534":
        raise RuntimeError("Fast GDN is qualified only with the locked official FL wheel")
    from vllm_fl.dispatch.backends.vendor.ascend.impl import gdn_reference
    from .audit import emit

    if gdn_reference.torch_chunk_gated_delta_rule is single_sequence_chunk:
        return
    original = gdn_reference.torch_chunk_gated_delta_rule
    if original.__module__ != "transformers.models.qwen3_5.modeling_qwen3_5":
        raise RuntimeError("Unexpected GDN override already installed")
    gdn_reference.torch_chunk_gated_delta_rule = single_sequence_chunk
    emit("runtime_override", operation="gdn_prefill", implementation="stock_fl_flaggems_varlen",
         intermediate_dtype=os.getenv("FLAGOS_COMPRESSOR_NPU_GDN_INTERMEDIATE_DTYPE", "bf16"))
