"""BF16-safe, activation-aware scale candidates for routing-sensitive models."""

import pytest
import torch
from torch import nn

from flagos_compressor.quantizers.awq import (
    _power_of_two_scales, apply_awq_scale, search_awq_scale,
)
from flagos_compressor.cli.helpers import build_quantization_policy
from flagos_compressor.cli.main import build_parser
from flagos_compressor.core.policy import AWQPolicy


class Qwen3_5RMSNorm(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = nn.Parameter(weight.clone())

    def forward(self, inputs):
        value = inputs.float()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)
        return (value * (1 + self.weight.float())).to(inputs.dtype)


def test_power_of_two_candidates_remain_exact_with_approximate_pow_backend(monkeypatch):
    original_pow = torch.pow

    def approximate_pow(base, exponent):
        result = original_pow(base, exponent)
        # Reproduce the observed NPU error for negative integral exponents.
        return torch.where(exponent < 0, torch.nextafter(result, torch.zeros_like(result)), result)

    monkeypatch.setattr(torch, "pow", approximate_pow)
    exponents = torch.arange(-16, 17, dtype=torch.int32)
    expected = torch.ldexp(torch.ones(33), exponents)
    actual = _power_of_two_scales(expected, previous=None)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_identity_scale_does_not_round_zero_centered_weights(dtype):
    weight = torch.tensor([.013, -.029, .1, -.2, 1e-8, -1e-7, 0., .3], dtype=dtype)
    norm = Qwen3_5RMSNorm(weight)
    linear = nn.Linear(8, 8, bias=False, dtype=dtype)
    original = linear.weight.detach().clone()
    apply_awq_scale(norm, [linear], torch.ones(8))
    assert torch.equal(norm.weight, weight)
    assert torch.equal(linear.weight, original)


def test_bf16_zero_centered_identity_channel_preserves_small_parameter():
    weight = torch.tensor([0.001, -0.002], dtype=torch.bfloat16)
    norm = Qwen3_5RMSNorm(weight)
    linear = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    original_norm = norm.weight.detach().clone()
    original_linear = linear.weight.detach().clone()

    apply_awq_scale(norm, [linear], torch.ones(2))

    assert torch.equal(norm.weight, original_norm)
    assert torch.equal(linear.weight, original_linear)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_representable_power_of_two_scales_preserve_routing_logits_exactly(dtype):
    torch.manual_seed(41)
    norm = Qwen3_5RMSNorm(torch.tensor([.125, .25, .5, -0.5, .013, -.029, .1, -.2], dtype=dtype))
    router = nn.Linear(8, 16, bias=False, dtype=dtype)
    inputs = torch.randn(1, 128, 8, dtype=dtype)
    expected = router(norm(inputs))
    scales = _power_of_two_scales(torch.tensor([2., .5, 4., .25, 2., 4., .5, 2.]), norm)
    assert torch.any(scales != 1)  # This must exercise actual equalization.
    apply_awq_scale(norm, [router], scales)
    actual = router(norm(inputs))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(actual.topk(4).indices, expected.topk(4).indices)


def test_power_of_two_search_evaluates_the_constrained_candidates_and_restores_weights():
    torch.manual_seed(42)
    norm = Qwen3_5RMSNorm(torch.tensor([.125, .25, .5, -.5, .013, -.029, .1, -.2],
                                    dtype=torch.bfloat16))
    linear = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
    inputs = norm(torch.randn(2, 16, 8, dtype=torch.bfloat16))
    original = linear.weight.detach().clone()
    scales = search_awq_scale(linear, [linear], inputs, group_size=4, n_grid=4,
                              scale_mode="power_of_two", previous=norm)
    assert torch.equal(scales.log2(), scales.log2().round())
    assert torch.equal(scales, _power_of_two_scales(scales, norm))
    assert torch.equal(linear.weight, original)


def test_awq_scale_mode_is_explicit_in_cli_and_yaml(tmp_path):
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("version: 2\nmethod: awq\nselect: [linear]\ngroup_size: 128\nawq:\n  scale_mode: power_of_two\n")
    args = ["quantize", "--input", "source", "--output", "candidate", "--recipe", str(recipe)]
    assert build_quantization_policy(build_parser().parse_args(args)).awq.scale_mode == "power_of_two"
    assert build_quantization_policy(build_parser().parse_args(
        [*args, "--awq-scale-mode", "continuous"])).awq.scale_mode == "continuous"
    with pytest.raises(ValueError, match="scale_mode"):
        AWQPolicy(scale_mode="ignore_safety")
