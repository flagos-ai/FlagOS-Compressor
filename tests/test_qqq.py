"""Numerical contracts for the model-independent QQQ projection API."""

from dataclasses import replace

import pytest
import torch

from flagos_compressor.packing.autogptq import pack_autogptq
from flagos_compressor.quantizers import gptq, qqq
from flagos_compressor.quantizers.qqq import (
    QQQProjection,
    quantize_qqq,
    search_qqq_scale,
)


def projection(width=256, parts=(1,)):
    gen = torch.Generator().manual_seed(14)
    w = torch.randn(16, width, generator=gen).bfloat16()
    x = torch.randn(32, width, generator=gen).bfloat16()
    x[:, 0] *= 24
    return QQQProjection(w, x, parts)


def test_activation_quantizes_independently_per_token_and_k_partition():
    x = torch.tensor([[127, -1, 0, 0], [-254, 3, 127, 1.0]])
    local = qqq._qdq(x, 2)
    torch.testing.assert_close(
        local, torch.tensor([[127.0, -1.0, 0.0, 0.0], [-254.0, 4.0, 127.0, 1.0]])
    )
    assert qqq._qdq(x, 1)[1, 3] == 0


@pytest.mark.parametrize("group_size", [32, 128])
def test_packing_matches_a8_reference(group_size):
    p = projection(parts=(2, 1, 2))
    scale = torch.ones(256)
    scale[0] = 8
    result = quantize_qqq(p, smooth=scale, group_size=group_size)
    assert result.hessian_dtype == torch.float32 and result.input_partitions == (1, 2)
    ref = gptq.GPTQQuantizer((p.weight * scale).bfloat16().float())
    for n in [1, 2]:
        cal = (p.inputs / scale).bfloat16().float().reshape(32, n, -1)
        step = cal.abs().amax(-1, keepdim=True) / 127
        ref.add_batch(((cal / step).round() * step).flatten(1))
    expected = ref.quantize(
        group_size=group_size, block_size=128, damp_percent=0.01, desc_act=False
    )
    packed = pack_autogptq(
        expected.weight,
        expected.scales,
        expected.zeros,
        expected.g_idx,
        bits=4,
        scale_dtype=torch.bfloat16,
    )
    for name in ("qweight", "qzeros", "scales", "g_idx"):
        assert torch.equal(getattr(result.packed, name), getattr(packed, name))
    assert result.packed.scales.shape == (256 // group_size, 16)
    assert torch.equal(result.packed.g_idx, torch.arange(256) // group_size)


def test_shared_scale_preserves_prequantized_projections_and_inputs():
    p = projection()
    w, x = p.weight.clone(), p.inputs.clone()
    gate = replace(
        p, bank="shared", weight=p.weight.flip(0), output=lambda y: y[:, :8] * y[:, 8:]
    )
    smooth = search_qqq_scale([p, gate], steps=10)
    assert smooth.shape == (256,) and torch.all(smooth >= 1)
    assert smooth[0] > 1
    for member in [p, gate]:
        torch.testing.assert_close(
            (member.inputs / smooth) @ (member.weight * smooth).T,
            member.inputs.float() @ member.weight.float().T,
            rtol=1e-4,
            atol=2e-5,
        )
        result = quantize_qqq(member, smooth=smooth)
        assert torch.equal(result.smooth, smooth)
    assert torch.equal(w, p.weight) and torch.equal(x, p.inputs)


def test_identity_candidate_and_zero_channels():
    p = projection()
    p.inputs.zero_()
    result = quantize_qqq(p)
    assert torch.equal(result.smooth, torch.ones(256))
    assert (result.packed.scales > 0).all()


def test_retry_rebuilds_gram_in_fp64_with_identical_damping(monkeypatch):
    p = projection(parts=(1, 2))
    matrices = []
    original = gptq._inverse_hessian_factor

    def fail_once(h):
        matrices.append(h.clone())
        if h.dtype == torch.float32:
            raise gptq.HessianNotPositiveDefiniteError("synthetic failure")
        return original(h)

    monkeypatch.setattr(gptq, "_inverse_hessian_factor", fail_once)
    result = quantize_qqq(p, smooth=torch.ones(256), damp_percent=0.02)
    assert result.hessian_dtype == torch.float64
    assert [h.dtype for h in matrices] == [torch.float32, torch.float64]
    x = [qqq._qdq(p.inputs, n).double() for n in (1, 2)]
    expected = sum(row.T @ row for row in x)
    expected.diagonal().add_(0.02 * expected.diagonal().mean())
    torch.testing.assert_close(matrices[1], expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(matrices[0], expected.float(), rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize(
    "error,attempts", [(RuntimeError, 1), (gptq.HessianNotPositiveDefiniteError, 2)]
)
def test_no_rounding_fallback(monkeypatch, error, attempts):
    calls = []

    def fail(h):
        calls.append(h.dtype)
        raise error("synthetic failure")

    monkeypatch.setattr(gptq, "_inverse_hessian_factor", fail)
    with pytest.raises(error, match="synthetic failure"):
        quantize_qqq(projection(), smooth=torch.ones(256))
    assert len(calls) == attempts


@pytest.mark.parametrize("parts", [(), (0,), (True,), (4,), (1, 3)])
def test_invalid_activation_topology(parts):
    with pytest.raises(ValueError, match="complete INT4 groups"):
        quantize_qqq(projection(parts=parts), group_size=128)


def test_incompatible_shared_scale():
    p = projection()
    with pytest.raises(ValueError, match="width"):
        search_qqq_scale([p, projection(128)])
    with pytest.raises(ValueError, match="same input partitions"):
        search_qqq_scale([p, projection(parts=(2,))])
    with pytest.raises(ValueError, match="positive smooth"):
        quantize_qqq(p, smooth=torch.zeros(256))
    with pytest.raises(ValueError, match="16"):
        quantize_qqq(replace(p, inputs=p.inputs[:15]))
    p.inputs[0, 0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        quantize_qqq(p)
