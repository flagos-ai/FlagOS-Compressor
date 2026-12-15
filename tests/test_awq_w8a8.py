from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn

from flagos_compressor.calibration.runner import quantize_model_sequential
from flagos_compressor.cli.helpers import build_quantization_policy
from flagos_compressor.cli.main import build_parser
from flagos_compressor.quantizers.awq import search_awq_scale, search_w8a8_clip


def policy():
    recipe = Path(__file__).parents[1] / "examples/recipes/awq-w8a8.yaml"
    args = build_parser().parse_args([
        "quantize", "--input", "source", "--output", "destination", "--recipe", str(recipe),
    ])
    return build_quantization_policy(args)


def test_awq_w8a8_contract():
    selected = policy()
    assert selected.is_w8a8 and selected.format == "compressed-tensors"
    assert selected.group_size is None and selected.strategy == "channel"
    with pytest.raises(ValueError, match="zero_point"):
        replace(selected, awq=replace(selected.awq, zero_point=True))
    for invalid in ({"format": "gptq"}, {"format": "awq"}, {"group_size": 128}):
        with pytest.raises(ValueError):
            replace(selected, **invalid)


def qdq(values, dtype=torch.float32):
    maximum = values.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(maximum > 0, maximum / 127, 1.0).to(dtype).float()
    return (values / scale).round().clamp(-128, 127) * scale


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_scale_search_scores_both_operands_and_restores_linear(dtype):
    torch.manual_seed(42)
    linear = nn.Linear(8, 5, bias=False)
    weight = linear.weight.detach().clone()
    inputs = torch.randn(16, 8)
    inputs[:, 0] *= 64
    reference = linear(inputs).detach()
    actual = search_awq_scale(
        linear, [linear], inputs, bits=8, group_size=8, zero_point=False,
        n_grid=8, duo_scaling=False, channel_scale_dtype=dtype,
    )
    losses = []
    scales = []
    for index in range(8):
        scale = inputs.abs().mean(0).pow(index / 8)
        scale /= (scale.max() * scale.min()).sqrt()
        candidate = qdq(inputs / scale) @ qdq(weight * scale, dtype).T
        losses.append((candidate - reference).square().mean())
        scales.append(scale)
    best = torch.stack(losses).argmin()
    assert best > 0
    torch.testing.assert_close(actual, scales[best])
    assert torch.equal(linear.weight, weight)
    assert torch.equal(linear(inputs), reference)


def test_clip_uses_float_reference_and_token_quantized_candidate():
    # Rounding the second feature up doubles its contribution to this channel.
    inputs = torch.tensor([[127.0, 0.51]])
    weight = torch.tensor([[0.0, 1.0]])
    limit = search_w8a8_clip(weight, inputs, scale_dtype=torch.float32, n_grid=10)
    torch.testing.assert_close(limit, torch.tensor([[[0.6]]]))


def test_awq_propagates_rounded_inputs_and_exported_weights():
    torch.manual_seed(17)
    first = nn.Sequential(OrderedDict(up_proj=nn.Linear(7, 9, bias=False)))
    second = nn.Sequential(OrderedDict(down_proj=nn.Linear(9, 3, bias=False)))
    inputs = torch.randn(1, 6, 7)
    captured = []
    with second.register_forward_pre_hook(lambda module, args: captured.append(args[0].clone())):
        result = quantize_model_sequential(
            [("model.layers.0.mlp", first), ("model.layers.1.mlp", second)], [((inputs,), {})],
            replace(policy(), scale_dtype="bf16"), device=torch.device("cpu"),
        )
    packed = result["model.layers.0.mlp.up_proj"].packed
    assert packed.weight.dtype == torch.int8
    assert packed.weight_scale.dtype == torch.bfloat16
    restored = packed.weight.float() * packed.weight_scale.float()
    torch.testing.assert_close(captured[0], qdq(inputs) @ restored.T)
    assert torch.equal(first[0].weight, restored)
    assert not first[0]._forward_pre_hooks


def test_identity_is_available_even_with_duo_scaling():
    linear = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[1.0, 0.0]]))
    inputs = torch.tensor([[127.0, 0.0]])
    scales = search_awq_scale(
        linear, [linear], inputs, bits=8, group_size=2, zero_point=False,
        n_grid=1, channel_scale_dtype=torch.float32,
    )
    torch.testing.assert_close(scales, torch.ones(2))


def test_unobserved_expert_preserves_w8a8_packing():
    from test_calibration_reporting import RoutedBlock

    selected = policy()
    selected = replace(
        selected,
        calibration=replace(selected.calibration, unobserved_policy="rtn"),
        awq=replace(selected.awq, n_grid=2, mapping_scope="expert_local"),
    )
    layer = RoutedBlock(only_first=True)
    results = quantize_model_sequential(
        [("layers.0", layer)], [((torch.randn(1, 6, 8),), {})],
        selected, device=torch.device("cpu"),
    )
    assert sum(item.algorithm == "rtn" for item in results.values()) == 3
    for item in results.values():
        assert item.packing == "compressed-tensors"
        assert item.packed.weight.dtype == torch.int8
        assert item.packed.weight_scale.shape == (8, 1)
