"""Numerical checks for the optional stock-kernel prefill adapter on real NPU."""

import pytest
import torch

pytest.importorskip("torch_npu")
if not torch.npu.is_available():
    pytest.skip("No available NPU", allow_module_level=True)

from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
from flagos_compressor_runtime.gdn import single_sequence_chunk


@pytest.mark.parametrize("length,heads,decay,has_state", [
    (1, 24, 0.2, False), (8, 24, 0.2, False), (128, 24, 0.2, True),
    (257, 24, 0.2, True), (512, 16, 0.2, False), (2048, 24, 0.2, True),
    (4096, 24, 10.0, True), (4096, 16, 0.001, True),
])
@pytest.mark.parametrize("intermediate_dtype", ["bf16", "fp16"])
def test_output_and_final_cache_match_reference(length, heads, decay, has_state, intermediate_dtype, monkeypatch):
    monkeypatch.setenv("FLAGOS_COMPRESSOR_NPU_GDN_INTERMEDIATE_DTYPE", intermediate_dtype)
    torch.manual_seed(42 + length)
    q = torch.nn.functional.normalize(torch.randn(1, length, heads, 128, device="npu"), dim=-1).bfloat16()
    k = torch.nn.functional.normalize(torch.randn_like(q.float()), dim=-1).bfloat16()
    v = torch.randn_like(q)
    g = -torch.rand(1, length, heads, device="npu") * decay
    beta = torch.randn_like(g).sigmoid()
    state = torch.randn(1, heads, 128, 128, device="npu") * 0.01 if has_state else None
    kwargs = dict(initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=False)
    expected = torch_chunk_gated_delta_rule(q, k, v, g, beta, **kwargs)
    actual = single_sequence_chunk(q, k, v, g, beta, **kwargs)
    for observed, reference in zip(actual, expected):
        assert observed.dtype == reference.dtype
        assert torch.isfinite(observed).all()
        relative_rms = (observed.float() - reference.float()).norm() / reference.float().norm().clamp_min(1e-8)
        assert relative_rms < 0.02


def test_cpu_inputs_cannot_silently_fall_back():
    q = torch.zeros(1, 8, 24, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="one BF16 Qwen"):
        single_sequence_chunk(q, q, q, q[..., 0], q[..., 0])


def test_fp16_intermediates_reject_overflow(monkeypatch):
    monkeypatch.setenv("FLAGOS_COMPRESSOR_NPU_GDN_INTERMEDIATE_DTYPE", "fp16")
    q = torch.ones(1, 8, 24, 128, dtype=torch.bfloat16, device="npu")
    with pytest.raises(ValueError, match="finite FP16"):
        single_sequence_chunk(q, q, q * 100000, q[..., 0], q[..., 0])
