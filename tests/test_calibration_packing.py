import pytest
import torch

from flagos_compressor.calibration import runner
from flagos_compressor.core.policy import (
    AutoRoundPolicy,
    CalibrationPolicy,
    QuantizationPolicy,
)


@pytest.mark.parametrize("device_name", ["cpu", "cuda:0"])
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("path", ["autoround", "awq", "rtn"])
def test_pack_before_offload(monkeypatch, device_name, bits, path):
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = torch.device(device_name)
    torch.manual_seed(42)
    linear = torch.nn.Linear(32, 16, bias=False, dtype=torch.bfloat16).to(device)
    policy = QuantizationPolicy(
        include_names=(r"\.proj\.weight$",),
        method="gptq" if path == "rtn" else path,
        format="gptq",
        num_bits=bits,
        group_size=8,
        autoround=AutoRoundPolicy(iters=1, batch_size=1),
        calibration=CalibrationPolicy(unobserved_policy="rtn"),
    )
    original = runner.pack_autogptq
    calls = []

    def check_pack(weight, scales, zeros, g_idx, **kwargs):
        inputs = (weight, scales, zeros, g_idx)
        assert all(tensor.device == device for tensor in inputs)
        assert kwargs == {"bits": bits, "scale_dtype": linear.weight.dtype}
        expected_idx = torch.arange(32, dtype=torch.int32) // 8
        assert torch.equal(g_idx.cpu(), expected_idx)
        if path == "awq" and bits == 8:
            assert torch.all(zeros == 128)
        reference = original(*(tensor.cpu() for tensor in inputs), **kwargs)
        packed = original(*inputs, **kwargs)
        for field in ("qweight", "qzeros", "scales", "g_idx"):
            actual = getattr(packed, field)
            assert actual.device.type == "cpu"
            torch.testing.assert_close(actual, getattr(reference, field), rtol=0, atol=0)
        calls.append(packed)
        return packed

    monkeypatch.setattr(runner, "pack_autogptq", check_pack)
    if path == "autoround":
        sample = ((torch.randn(1, 4, 32, dtype=linear.weight.dtype),), {})
        block = torch.nn.Sequential()
        block.add_module("proj", linear)
        results, _, _ = runner.quantize_layer_autoround(
            "layer", block, [sample], [sample], policy, device=device
        )
        packed = results["layer.proj"].packed
    elif path == "awq":
        result = runner.pseudo_quantize_awq(
            linear.weight, bits=bits, group_size=8, zero_point=bits == 4
        )
        packed, packing = runner._pack_awq_result(linear, result, policy)
        assert packing == "gptq"
    else:
        fallback = runner._rtn_fallback(
            linear, policy, "proj", {}, reason="no_calibration_input"
        )
        assert fallback.algorithm == "rtn"
        assert fallback.fallback_from == "gptq"
        assert fallback.fallback_reason == "no_calibration_input"
        packed = fallback.packed
    assert len(calls) == 1 and calls[0] is packed
