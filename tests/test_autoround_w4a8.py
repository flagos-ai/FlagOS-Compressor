import json
from pathlib import Path

import pytest
import torch
from torch import nn

from flagos_compressor.calibration.runner import quantize_layer_autoround
from flagos_compressor.cli.helpers import build_quantization_policy
from flagos_compressor.cli.main import build_parser
from flagos_compressor.core.policy import AutoRoundPolicy, QuantizationPolicy
from flagos_compressor.formats.native_quantized import save_native_quantized_model
from flagos_compressor.integrations.autoround import (
    load_official_autoround_config,
    official_autoround_export_config,
    official_autoround_kwargs,
)
from flagos_compressor.quantizers.autoround import AutoRoundLinear
from flagos_compressor.quantizers.autoround_w4a8 import (
    autoround_w4a8,
    fake_quantize_int8,
)


def test_dynamic_int8_is_per_token_per_shard_with_straight_through_gradients():
    x = torch.tensor(
        [[[0.0, 0.0, 0.0, 0.0], [127.0, -1.7, -12.7, 0.28]]], requires_grad=True
    )
    y = fake_quantize_int8(x, 2)
    torch.testing.assert_close(y[0, 0], torch.zeros(4))
    torch.testing.assert_close(y[0, 1], torch.tensor([127.0, -2, -12.7, 0.3]))
    torch.testing.assert_close(
        fake_quantize_int8(x)[0, 1], torch.tensor([127.0, -2, -13, 0])
    )
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))


def test_projection_packs_reproducibly_without_mutating_source_or_rng():
    rng = torch.Generator().manual_seed(37)
    w = torch.randn(16, 256, generator=rng).bfloat16()
    x = torch.randn(32, 256, generator=rng).bfloat16()
    w[0, :128] = 0
    original = w.clone(), x.clone(), torch.get_rng_state()
    with torch.no_grad():
        a = autoround_w4a8(w, x, iters=12, input_partitions=(2, 1))
        b = autoround_w4a8(w, x, iters=12, input_partitions=(1, 2, 1))
    for tensor, expected in zip((w, x, torch.get_rng_state()), original):
        assert torch.equal(tensor, expected)
    assert a.qweight.shape == (32, 16)
    assert a.qzeros.shape == (2, 2) and torch.all(a.qzeros == 0x77777777)
    assert a.scales.shape == (2, 16) and a.scales.dtype == torch.bfloat16
    assert torch.isfinite(a.scales).all() and torch.all(a.scales != 0)
    assert torch.equal(a.g_idx, torch.arange(256) // 128)
    for field in ("qweight", "qzeros", "scales", "g_idx"):
        assert torch.equal(getattr(a, field), getattr(b, field))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"iters": 0},
        {"batch_rows": -1},
        {"group_size": 0},
        {"input_partitions": ()},
        {"input_partitions": (1, 3)},
        {"input_partitions": (True,)},
    ],
)
def test_projection_rejects_invalid_calibration_settings(kwargs):
    x = torch.ones(16, 256, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        autoround_w4a8(x, x, **kwargs)


@pytest.mark.parametrize("propagate", [True, False])
@pytest.mark.parametrize("low_memory", [True, False])
def test_selected_inputs_use_a8_during_optimization_and_replay(
    propagate, low_memory, monkeypatch
):
    observed = []
    forward = AutoRoundLinear.forward

    def capture(wrapper, rows):
        if torch.is_grad_enabled():
            observed.append(rows.detach().clone())
        return forward(wrapper, rows)

    monkeypatch.setattr(AutoRoundLinear, "forward", capture)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(16, 8)
            self.retained = nn.Linear(16, 8)

        def forward(self, x):
            return self.proj(x) + self.retained(x)

    torch.manual_seed(17)
    block = Block().eval()
    proj = block.proj
    x, previous = torch.randn(1, 5, 16), torch.randn(1, 5, 16)
    inputs = previous if propagate else x
    with torch.no_grad():
        reference = block(x)
    policy = QuantizationPolicy(
        method="autoround",
        include_names=(r"\.proj\.weight$",),
        group_size=8,
        activation_num_bits=8,
        autoround=AutoRoundPolicy(
            iters=2,
            batch_size=1,
            low_memory=low_memory,
            enable_quantized_input=propagate,
        ),
    )
    results, fp, replay = quantize_layer_autoround(
        "layer",
        block,
        [((x,), {})],
        [((previous,), {})],
        policy,
        device=torch.device("cpu"),
    )
    assert set(results) == {"layer.proj"}
    assert results["layer.proj"].activation_bits == 8
    assert block.proj is proj and proj.weight.requires_grad
    torch.testing.assert_close(fp[0][0][0], reference)
    assert len(observed) == policy.autoround.iters
    for rows in observed:
        torch.testing.assert_close(rows, fake_quantize_int8(inputs))
    expected = proj(fake_quantize_int8(inputs)) + block.retained(inputs)
    torch.testing.assert_close(replay[0][0][0], expected)
    assert not torch.allclose(replay[0][0][0], block(inputs))
    with pytest.raises(ValueError, match="activation bits"):
        save_native_quantized_model(
            "unused",
            "unused",
            block,
            results,
            method="autoround",
            bits=4,
            group_size=8,
            autoround_config={"act_bits": 16},
        )


def test_w4a8_recipe_cli_and_config_roundtrip(tmp_path):
    recipe = (
        Path(__file__).resolve().parents[1] / "examples/recipes/autoround-w4a8.yaml"
    )

    def parse(*opts):
        args = build_parser().parse_args(
            ["quantize", "--input", "in", "--output", "out", *opts]
        )
        return build_quantization_policy(args)

    policy = parse("--recipe", str(recipe))
    assert policy.is_w4a8 and policy.group_size == 128
    assert policy.method == "autoround" and policy.format == "gptq"
    assert parse(
        "--method",
        "autoround",
        "--select",
        "linear",
        "--bits",
        "4",
        "--activation-bits",
        "8",
    ).is_w4a8
    assert not parse("--recipe", str(recipe), "--activation-bits", "16").is_w4a8
    assert load_official_autoround_config({"scheme": "W4A8"})["act_bits"] == 8
    assert (
        load_official_autoround_config(official_autoround_kwargs(policy))["act_bits"]
        == 8
    )
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"quantization_config": official_autoround_export_config(policy)})
    )
    restored = parse("--autoround-config", str(config), "--select", "linear")
    assert restored.is_w4a8 and restored.group_size == 128


@pytest.mark.parametrize(
    "invalid",
    [
        {"act_dynamic": False},
        {"act_sym": False},
        {"sym": False},
        {"act_group_size": 128},
        {"act_data_type": "fp"},
        {"act_bits": 16},
        {"bits": 8},
    ],
)
def test_w4a8_config_rejects_conflicting_schemes(invalid):
    with pytest.raises(ValueError):
        load_official_autoround_config({"scheme": "W4A8", **invalid})


@pytest.mark.parametrize("method,bits", [("gptq", 4), ("awq", 4), ("autoround", 8)])
def test_a8_does_not_enable_unrelated_calibrated_methods(method, bits):
    with pytest.raises(ValueError):
        QuantizationPolicy(method=method, num_bits=bits, activation_num_bits=8)


def test_failed_calibration_restores_original_linear():
    model = nn.Sequential(nn.Linear(8, 8))
    linear = model[0]
    samples = [((torch.full((1, 3, 8), float("nan")),), {})]
    policy = QuantizationPolicy(
        method="autoround",
        include_names=(r"\.0\.weight$",),
        group_size=8,
        activation_num_bits=8,
        autoround=AutoRoundPolicy(iters=1),
    )
    with pytest.raises(ValueError, match="finite AutoRound"):
        quantize_layer_autoround(
            "block", model, samples, samples, policy, device=torch.device("cpu")
        )
    assert model[0] is linear and linear.weight.requires_grad
