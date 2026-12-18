import pytest
import torch
from torch import nn

from flagos_compressor.calibration.moe import LinearExperts2D, expert_calibration
from flagos_compressor.cli.helpers import build_quantization_policy
from flagos_compressor.cli.main import build_parser


def _experts(gated=True):
    source = nn.Module()
    source.hidden_dim = 8
    source.down_proj = nn.Parameter(torch.randn(4, 8, 4))
    if gated:
        source.gate_up_proj = nn.Parameter(torch.randn(4, 8, 8))
    else:
        source.up_proj = nn.Parameter(torch.randn(4, 4, 8))
        source.act_fn = nn.SiLU()
    return LinearExperts2D(source)


@pytest.mark.parametrize("gated", [True, False])
def test_all_experts_preserves_weighted_top_k_and_zero_cold_gradient(gated):
    torch.manual_seed(13)
    bank = _experts(gated).requires_grad_(True)
    hidden = torch.randn(3, 8, requires_grad=True)
    indices = torch.tensor([[2, 0], [0, 0], [1, 2]], dtype=torch.int32)
    weights = torch.rand(3, 2, requires_grad=True)
    # Independent dense reference, including repeated assignments to expert 0.
    outputs = torch.stack([expert(hidden) for expert in bank], dim=1)
    selected = outputs[torch.arange(len(hidden))[:, None], indices]
    expected = (selected * weights.unsqueeze(-1)).sum(dim=1)
    params = (hidden, weights, *bank.parameters())
    reference_grads = torch.autograd.grad(expected.sum(), params)
    seen = [[] for _ in bank]
    handles = [
        expert.up_proj.register_forward_pre_hook(
            lambda _m, args, i=i: seen[i].append(args[0])
        )
        for i, expert in enumerate(bank)
    ]
    names = [f"{i}.up_proj" for i in range(len(bank))]
    routes = {}
    try:
        with expert_calibration(bank, names, enabled=True, routed_rows=routes):
            actual = bank(hidden, indices, weights)
    finally:
        for handle in handles:
            handle.remove()

    assert routes == dict(zip(names, [3, 1, 2, 0]))
    for calls in seen:
        assert len(calls) == 1
        torch.testing.assert_close(calls[0], hidden)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    torch.testing.assert_close(tuple(p.grad for p in params), reference_grads)
    assert all(p.grad.count_nonzero() == 0 for p in bank[3].parameters())


def test_failed_calibration_restores_routing_and_leaves_other_banks_alone():
    layer = nn.Module()
    layer.selected = _experts()
    layer.other = _experts()
    inputs = (torch.randn(2, 8), torch.zeros(2, 1, dtype=torch.long), torch.ones(2, 1))
    calls = []
    for name, bank in layer.named_children():
        bank[3].register_forward_hook(lambda *_, name=name: calls.append(name))
    with pytest.raises(RuntimeError, match="observer failed"):
        with expert_calibration(layer, ["selected.0.up_proj"], enabled=True):
            layer.selected(*inputs)
            layer.other(*inputs)
            raise RuntimeError("observer failed")
    layer.selected(*inputs)
    assert calls == ["selected"]


def test_all_experts_recipe_and_cli_overrides(tmp_path):
    recipe = tmp_path / "calibration.yaml"
    parser = build_parser()

    def policy(*extra):
        args = parser.parse_args(
            [
                "quantize",
                "--input",
                "model",
                "--output",
                "out",
                "--method",
                "gptq",
                "--select",
                "moe.routed",
                *extra,
            ]
        )
        return build_quantization_policy(args).calibration

    assert policy().calibrate_all_experts is False
    assert policy("--calibrate-all-experts").calibrate_all_experts is True
    recipe.write_text("version: 2\ncalibration:\n  calibrate_all_experts: true\n")
    assert policy("--recipe", str(recipe)).calibrate_all_experts is True
    disabled = policy("--recipe", str(recipe), "--no-calibrate-all-experts")
    assert disabled.calibrate_all_experts is False
    recipe.write_text('version: 2\ncalibration:\n  calibrate_all_experts: "false"\n')
    with pytest.raises(ValueError, match="calibrate_all_experts must be a boolean"):
        policy("--recipe", str(recipe))
