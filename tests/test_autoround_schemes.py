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
from flagos_compressor.quantizers.autoround import (
    AutoRoundLinear,
    fake_quantize_int8,
    quantize_autoround,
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


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("activation_bits", [8, 16])
def test_projection_scheme_matches_widths_and_preserves_source(
    bits, activation_bits, monkeypatch
):
    calls = []

    def capture(rows, partitions=1):
        calls.append(partitions)
        return fake_quantize_int8(rows, partitions)

    monkeypatch.setattr(
        "flagos_compressor.quantizers.autoround.fake_quantize_int8", capture
    )
    rng = torch.Generator().manual_seed(37)
    w = torch.randn(16, 256, generator=rng).bfloat16()
    x = torch.randn(32, 256, generator=rng).bfloat16()
    w[0, :128] = 0
    original = w.clone(), x.clone(), torch.get_rng_state()
    shards = (2, 1) if activation_bits == 8 else (1,)
    with torch.no_grad():
        result = quantize_autoround(
            w,
            x,
            bits=bits,
            activation_bits=activation_bits,
            iters=12,
            input_partitions=shards,
        )
        other = quantize_autoround(
            w,
            x,
            scheme=f"W{bits}A{activation_bits}",
            iters=12,
            input_partitions=(1, *shards),
        )
    assert (result.bits, result.activation_bits, result.group_size) == (
        bits,
        activation_bits,
        128,
    )
    assert set(calls) == ({1, 2} if activation_bits == 8 else set())
    assert result.weight.shape == w.shape and not result.weight.requires_grad
    a, b = result.pack(), other.pack()
    for tensor, expected in zip((w, x, torch.get_rng_state()), original):
        assert torch.equal(tensor, expected)
    factor = 32 // bits
    assert a.qweight.shape == (256 // factor, 16)
    assert a.qzeros.shape == (2, 16 // factor)
    assert torch.all(a.qzeros == (0x77777777 if bits == 4 else 0x7F7F7F7F))
    assert a.scales.shape == (2, 16) and a.scales.dtype == torch.bfloat16
    assert torch.isfinite(a.scales).all() and torch.all(a.scales != 0)
    assert torch.equal(a.g_idx, torch.arange(256) // 128)
    for field in ("qweight", "qzeros", "scales", "g_idx"):
        assert torch.equal(getattr(a, field), getattr(b, field))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bits": 3},
        {"activation_bits": 4},
        {"scheme": "W4A8", "bits": 8},
        {"scheme": "W8A8", "activation_bits": 16},
        {"scheme": "FP8"},
        {"scheme": "W8A16", "input_partitions": (2,)},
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
        quantize_autoround(x, x, **kwargs)


def test_pack_alignment_is_independent_of_calibration():
    x, w = torch.randn(16, 32), torch.randn(12, 32)
    result = quantize_autoround(w, x, group_size=32, iters=2)
    assert (result.bits, result.activation_bits) == (4, 16)
    with pytest.raises(ValueError, match="divisible by 8"):
        result.pack()
    w8 = quantize_autoround(w, x, scheme="W8A8", group_size=32, iters=2)
    assert w8.pack().qweight.shape == (8, 12)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("propagate", [True, False])
@pytest.mark.parametrize("low_memory", [True, False])
def test_selected_inputs_use_a8_during_optimization_and_replay(
    bits, propagate, low_memory, monkeypatch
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
        num_bits=bits,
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
            bits=bits,
            group_size=8,
            autoround_config={"act_bits": 16},
        )


def _parse_policy(*opts):
    args = build_parser().parse_args(
        ["quantize", "--input", "in", "--output", "out", *opts]
    )
    return build_quantization_policy(args)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("activation_bits", [8, 16])
def test_recipe_cli_and_config_roundtrip(tmp_path, bits, activation_bits):
    recipe = (
        Path(__file__).resolve().parents[1] / "examples/recipes/autoround-w4a8.yaml"
    )
    scheme = f"W{bits}A{activation_bits}"
    policy = _parse_policy(
        "--recipe", str(recipe), "--scheme", scheme, "--group-size", "64"
    )
    assert (policy.num_bits, policy.activation_num_bits, policy.group_size) == (
        bits,
        activation_bits,
        64,
    )
    assert policy.method == "autoround" and policy.format == "gptq"
    explicit = _parse_policy(
        "--recipe",
        str(recipe),
        "--bits",
        str(bits),
        "--activation-bits",
        str(activation_bits),
        "--group-size",
        "64",
    )
    assert explicit == policy
    official = load_official_autoround_config(official_autoround_kwargs(policy))
    assert (official["bits"], official["act_bits"], official["group_size"]) == (
        bits,
        activation_bits,
        64,
    )
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"quantization_config": official_autoround_export_config(policy)})
    )
    restored = _parse_policy("--autoround-config", str(config), "--select", "linear")
    assert (restored.num_bits, restored.activation_num_bits, restored.group_size) == (
        bits,
        activation_bits,
        64,
    )


def test_cli_validates_scheme_and_conflicts():
    with pytest.raises(ValueError, match="Conflicting"):
        _parse_policy(
            "--method",
            "autoround",
            "--select",
            "linear",
            "--bits",
            "8",
            "--scheme",
            "W4A8",
        )
    with pytest.raises(ValueError, match="method=autoround"):
        _parse_policy("--method", "gptq", "--select", "linear", "--scheme", "W4A8")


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


@pytest.mark.parametrize("method,bits", [("gptq", 4), ("awq", 4)])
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
