"""FP32 solve candidate must preserve the locked reference on actual NPU."""

import pytest
import torch

pytest.importorskip("torch_npu")
if not torch.npu.is_available():
    pytest.skip("No available NPU", allow_module_level=True)

from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
from flagos_compressor_runtime.gdn_fp32 import reference_fp32_solve, unit_lower_inverse


@pytest.mark.parametrize(
    "length,heads,decay,initial",
    [
        (1, 24, 0.2, False),
        (8, 24, 0.2, False),
        (128, 24, 0.2, True),
        (257, 24, 0.2, True),
        (512, 16, 0.2, False),
        (2048, 24, 0.2, True),
        (4096, 24, 10.0, True),
        (4096, 16, 0.001, True),
    ],
)
def test_reference_output_and_final_state(length, heads, decay, initial):
    torch.manual_seed(42 + length)
    q = torch.nn.functional.normalize(
        torch.randn(1, length, heads, 128, device="npu"), dim=-1
    ).bfloat16()
    k = torch.nn.functional.normalize(torch.randn_like(q.float()), dim=-1).bfloat16()
    v = torch.randn_like(q)
    g = -torch.rand(1, length, heads, device=q.device) * decay
    beta = torch.randn_like(g).sigmoid()
    state = torch.randn(1, heads, 128, 128, device=q.device) * 0.01 if initial else None
    kwargs = dict(
        initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=False
    )
    expected = torch_chunk_gated_delta_rule(q, k, v, g, beta, **kwargs)
    actual = reference_fp32_solve(q, k, v, g, beta, **kwargs)
    for observed, reference in zip(actual, expected):
        assert observed.dtype == reference.dtype
        assert torch.isfinite(observed).all()
        relative = (
            observed.float() - reference.float()
        ).norm() / reference.float().norm().clamp_min(1e-8)
        assert relative < 1e-4


def test_ignored_upper_triangle_and_diagonal_do_not_poison_inverse():
    torch.manual_seed(47)
    matrix = torch.randn(3, 64, 64, device="npu") * 0.02
    indices = torch.arange(64, device="npu")
    matrix.masked_fill_(indices[:, None] <= indices[None, :], float("nan"))
    matrix = matrix.transpose(0, 1).contiguous().transpose(0, 1)
    assert not matrix.is_contiguous()
    identity = torch.eye(64, device="npu").expand(3, 64, 64)
    # The locked CANN solve returns NaNs for this ignored-triangle boundary.
    # Use an independent FP64 CPU oracle without altering the native input.
    expected = torch.linalg.solve_triangular(
        matrix.cpu().double(), identity.cpu().double(), upper=False, unitriangular=True
    )
    observed = unit_lower_inverse(matrix)
    torch.testing.assert_close(observed.cpu().double(), expected, rtol=1e-5, atol=1e-7)


def test_cpu_cannot_silently_execute_a_native_candidate():
    with pytest.raises(ValueError, match="native FP32"):
        unit_lower_inverse(torch.eye(64))
    q = torch.zeros(1, 8, 24, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="native BF16"):
        reference_fp32_solve(q, q, q, q[..., 0], q[..., 0])


def test_unsupported_chunk_size_is_rejected():
    q = torch.zeros(1, 8, 24, 128, dtype=torch.bfloat16, device="npu")
    with pytest.raises(ValueError, match="64-token chunks"):
        reference_fp32_solve(q, q, q, q[..., 0], q[..., 0], chunk_size=32)
