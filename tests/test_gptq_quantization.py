import math

import pytest
import torch

from flagos_compressor.packing.autogptq import pack_autogptq
from flagos_compressor.quantizers.gptq import GPTQQuantizer


def _unpack_rows(packed: torch.Tensor, bits: int) -> torch.Tensor:
    factor = 32 // bits
    words = packed.to(torch.int64) & 0xFFFFFFFF
    return torch.stack(
        [(words >> (index * bits)) & ((1 << bits) - 1) for index in range(factor)],
        dim=1,
    ).reshape(packed.shape[0] * factor, packed.shape[1])


def _unpack_columns(packed: torch.Tensor, bits: int) -> torch.Tensor:
    factor = 32 // bits
    words = packed.to(torch.int64) & 0xFFFFFFFF
    return torch.stack(
        [(words >> (index * bits)) & ((1 << bits) - 1) for index in range(factor)],
        dim=2,
    ).reshape(packed.shape[0], packed.shape[1] * factor)


def test_gptq_hessian_matches_autogptq_running_normalization():
    weight = torch.zeros(8, 8)
    inputs = torch.arange(16, dtype=torch.float32).reshape(1, 2, 8)
    quantizer = GPTQQuantizer(weight)
    quantizer.add_batch(inputs)

    flattened = inputs.reshape(-1, 8).t()
    expected = (math.sqrt(2) * flattened).matmul(
        (math.sqrt(2) * flattened).t()
    )
    torch.testing.assert_close(quantizer.hessian, expected)


@pytest.mark.parametrize("desc_act", [False, True])
@pytest.mark.parametrize("scale_dtype", [torch.float32, torch.bfloat16])
def test_channel_w8a8_exports_feedback_codes(desc_act, scale_dtype):
    torch.manual_seed(7)
    weight = torch.randn(5, 13).bfloat16()
    weight[0].zero_()
    weight[1].abs_()
    quantizer = GPTQQuantizer(weight, bits=8)
    quantizer.add_batch(torch.randn(3, 12, 13))
    result = quantizer.quantize(block_size=4, desc_act=desc_act, group_size=None, scale_dtype=scale_dtype)
    assert result.weight.dtype == torch.int8
    assert result.scales.dtype == scale_dtype
    assert result.scales.shape == (5, 1)
    assert result.scales[0].item() == 1
    assert torch.count_nonzero(result.weight[0]) == 0
    assert torch.all(result.scales > 0)
    assert torch.count_nonzero(result.zeros) == 0
    reconstructed = (result.weight.float() * result.scales.float()).to(weight.dtype)
    torch.testing.assert_close(reconstructed.float(), weight.float(), atol=0.04, rtol=0.01)


def test_channel_gptq_excludes_finite_dead_columns_from_scale():
    quantizer = GPTQQuantizer(torch.tensor([[0.2, 100.]]), bits=8)
    quantizer.add_batch(torch.tensor([[1., 0.]]))
    result = quantizer.quantize(group_size=None)
    assert result.weight.tolist() == [[127, 0]]
    assert result.scales.item() == pytest.approx(0.2 / 127)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_channel_gptq_rejects_nonfinite_weight_in_dead_column(bad_value):
    quantizer = GPTQQuantizer(torch.tensor([[0.2, bad_value]]), bits=8)
    quantizer.add_batch(torch.tensor([[1., 0.]]))
    with pytest.raises(ValueError, match="non-finite"):
        quantizer.quantize(group_size=None)


def test_channel_gptq_rejects_overflow_during_feedback(monkeypatch):
    from flagos_compressor.quantizers import gptq

    # A finite but ill-conditioned factor overflows the next column's code.
    factor = torch.tensor([[torch.finfo(torch.float32).tiny, 1024.], [0., 1.]])
    monkeypatch.setattr(gptq, "_inverse_hessian_factor", lambda hessian: factor)
    quantizer = GPTQQuantizer(torch.tensor([[0.2, 1.]]), bits=8)
    quantizer.add_batch(torch.eye(2))
    with pytest.raises(ValueError, match="non-finite GPTQ codes"):
        quantizer.quantize(group_size=None)


@pytest.mark.parametrize("group_size", [-1, 13])
def test_full_width_native_int8_group_keeps_native_weights(group_size):
    weight = torch.randn(5, 13)
    quantizer = GPTQQuantizer(weight, bits=8)
    quantizer.add_batch(torch.randn(2, 12, 13))
    result = quantizer.quantize(group_size=group_size, scale_dtype=torch.bfloat16)
    assert result.weight.dtype == weight.dtype
    assert torch.all(result.zeros == 128)


def test_gptq_quantize_and_native_pack_round_trip():
    torch.manual_seed(7)
    weight = torch.randn(8, 16, dtype=torch.float32)
    quantizer = GPTQQuantizer(weight, bits=4, symmetric=True)
    quantizer.add_batch(torch.randn(2, 6, 16))
    result = quantizer.quantize(
        group_size=8,
        block_size=8,
        damp_percent=0.01,
        desc_act=True,
        static_groups=True,
    )

    assert result.scales.shape == (8, 2)
    assert result.zeros.shape == (8, 2)
    assert result.g_idx.shape == (16,)
    packed = pack_autogptq(
        result.weight,
        result.scales,
        result.zeros,
        result.g_idx,
        bits=4,
    )
    assert packed.qweight.shape == (2, 8)
    assert packed.qzeros.shape == (2, 1)
    assert packed.scales.shape == (2, 8)

    codes = _unpack_rows(packed.qweight, 4)
    zero_codes = (_unpack_columns(packed.qzeros, 4) + 1) & 0xF
    scales = packed.scales.float()
    reconstructed = (
        scales[packed.g_idx.long()] * (codes - zero_codes[packed.g_idx.long()])
    ).t()
    torch.testing.assert_close(reconstructed, result.weight, atol=2e-3, rtol=2e-3)
