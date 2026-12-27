import copy

import pytest
import torch

import flagos_compressor.calibration.runner as calibration_runner
from flagos_compressor.core.policy import AutoRoundPolicy, QuantizationPolicy
from flagos_compressor.quantizers.autoround import (
    AutoRoundLinear,
    SignSGD,
    fake_quantize_symmetric,
)


def test_autoround_symmetric_qdq_matches_reference_semantics():
    weight = torch.tensor([[-1.0, 0.25, 0.5, 0.75]])
    value = torch.zeros_like(weight, requires_grad=True)
    minimum = torch.ones(1, 1)
    maximum = torch.ones(1, 1)

    result = fake_quantize_symmetric(
        weight,
        bits=4,
        group_size=4,
        value=value,
        min_scale=minimum,
        max_scale=maximum,
    )

    torch.testing.assert_close(
        result.weight,
        torch.tensor([[-0.875, 0.25, 0.5, 0.75]]),
    )
    torch.testing.assert_close(result.scales, torch.tensor([[-0.125]]))
    torch.testing.assert_close(result.zeros, torch.tensor([[8.0]]))
    result.weight.sum().backward()
    assert value.grad is not None
    assert torch.count_nonzero(value.grad) > 0


def test_sign_sgd_uses_gradient_direction_and_momentum():
    parameter = torch.nn.Parameter(torch.tensor([1.0, -1.0]))
    optimizer = SignSGD([parameter], lr=0.1, momentum=0.9)
    parameter.grad = torch.tensor([2.0, -3.0])

    optimizer.step()

    torch.testing.assert_close(parameter, torch.tensor([0.9, -0.9]))


def test_autoround_linear_keeps_native_dtype_and_shapes():
    linear = torch.nn.Linear(8, 8, bias=False)
    wrapper = AutoRoundLinear(
        linear,
        bits=8,
        group_size=4,
        enable_minmax_tuning=True,
    )

    output = wrapper(torch.randn(2, 8))
    result = wrapper.quantized()

    assert output.shape == (2, 8)
    assert result.weight.dtype == linear.weight.dtype
    assert result.scales.shape == (8, 2)
    assert result.zeros.shape == (8, 2)


def test_autoround_evaluates_state_after_final_optimizer_step(monkeypatch):
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8, bias=False)

        def forward(self, hidden_states):
            return self.proj(hidden_states)

    block = Block().eval()
    sample = ((torch.randn(1, 4, 8),), {})
    calls: list[bool] = []
    original_loss = calibration_runner._autoround_loss

    def counting_loss(*args, **kwargs):
        calls.append(kwargs["backward"])
        return original_loss(*args, **kwargs)

    monkeypatch.setattr(calibration_runner, "_autoround_loss", counting_loss)
    policy = QuantizationPolicy(
        include_names=(r"\.proj\.weight$",),
        method="autoround",
        group_size=8,
        autoround=AutoRoundPolicy(iters=2, batch_size=1),
    )

    calibration_runner.quantize_layer_autoround(
        "layer",
        block,
        [sample],
        [sample],
        policy,
        device=torch.device("cpu"),
    )

    assert calls == [True, True, False]


def test_w8a8_replay_matches_exported_weight_and_token_scales():
    torch.manual_seed(23)
    block = torch.nn.Sequential(torch.nn.Linear(7, 5, bias=False))
    x = torch.randn(2, 3, 7)
    x[0, 0].zero_()
    x[1].mul_(37)
    reference = block(x).detach()
    policy = QuantizationPolicy(
        method="autoround", num_bits=8, activation_num_bits=8, strategy="channel",
        scale_dtype="bf16", include_names=(r"\.0\.weight$",),
        autoround=AutoRoundPolicy(iters=2, batch_size=1),
    )
    samples = [((x,), {})]
    results, fp, replay = calibration_runner.quantize_layer_autoround(
        "block", block, samples, samples, policy, device=torch.device("cpu")
    )
    packed = results["block.0"].packed
    assert packed.weight.dtype == torch.int8
    assert packed.weight_scale.dtype == torch.bfloat16
    assert packed.weight_scale.shape == (5, 1)
    assert (packed.weight_scale > 0).all()
    scale = x.abs().amax(dim=-1, keepdim=True) / 127
    scale[scale == 0] = 1
    weight = packed.weight.float() * packed.weight_scale.float()
    expected = torch.nn.functional.linear((x / scale).round() * scale, weight)
    torch.testing.assert_close(fp[0][0][0], reference)
    torch.testing.assert_close(replay[0][0][0], expected)
    torch.testing.assert_close(block[0].weight, weight)


@pytest.mark.parametrize("momentum", [0.0, 0.9])
def test_sign_sgd_offload_preserves_accumulation_and_updates(momentum):
    ordinary = torch.nn.Parameter(torch.tensor([1.0, -1.0, 0.5]))
    offloaded = torch.nn.Parameter(ordinary.detach().clone())
    reference = SignSGD([ordinary], lr=0.1, momentum=momentum)
    optimizer = SignSGD([offloaded], lr=0.1, momentum=momentum, offload_gradients=True)
    for step in range(3):
        reference.zero_grad()
        optimizer.zero_grad()
        for gradient in [
            torch.tensor([2.0, -3.0, 1.0]),
            torch.tensor([-3.0, 2.0, -1.0]),
        ]:
            (ordinary * gradient * (-1) ** step).sum().backward()
            (offloaded * gradient * (-1) ** step).sum().backward()
            assert offloaded.grad is None
        torch.testing.assert_close(
            optimizer._cpu_gradients[offloaded], ordinary.grad, rtol=0, atol=0
        )
        reference.step()
        optimizer.step()
        torch.testing.assert_close(offloaded, ordinary, rtol=0, atol=0)
    optimizer.close()
    assert not optimizer._cpu_gradients
    offloaded.sum().backward()
    assert offloaded.grad is not None


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("input_grad", [False, True])
def test_checkpointed_autoround_preserves_gradients_and_coverage(bits, input_grad):
    torch.manual_seed(47)
    linear = torch.nn.Linear(16, 8, bias=False).requires_grad_(False)
    reference = AutoRoundLinear(
        copy.deepcopy(linear), bits=bits, group_size=8, enable_minmax_tuning=True
    )
    checkpointed = AutoRoundLinear(
        copy.deepcopy(linear),
        bits=bits,
        group_size=8,
        enable_minmax_tuning=True,
        low_memory=True,
    )
    x = torch.randn(2, 3, 16, requires_grad=input_grad)
    y = x.detach().clone().requires_grad_(input_grad)
    output = reference(x)
    actual = checkpointed(y)
    torch.testing.assert_close(actual, output, rtol=0, atol=0)
    output.square().sum().backward()
    actual.square().sum().backward()
    for name in ["value", "min_scale", "max_scale"]:
        torch.testing.assert_close(
            getattr(checkpointed, name).grad,
            getattr(reference, name).grad,
            rtol=0,
            atol=0,
        )
    if input_grad:
        torch.testing.assert_close(y.grad, x.grad, rtol=0, atol=0)
    assert checkpointed.num_forwards == 1
    assert checkpointed.num_optimization_rows == 6


def test_low_memory_block_preserves_optimized_weights_and_outputs():
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.up = torch.nn.Linear(16, 32, bias=False)
            self.down = torch.nn.Linear(32, 16, bias=False)

        def forward(self, hidden_states):
            return self.down(torch.nn.functional.silu(self.up(hidden_states)))

    torch.manual_seed(42)
    reference = Block().eval()
    low_memory = copy.deepcopy(reference)
    samples = [((torch.randn(1, 4, 16),), {}) for _ in range(4)]
    results = []
    for block, enabled in [(reference, False), (low_memory, True)]:
        policy = QuantizationPolicy(
            include_names=(r"\.(up|down)\.weight$",),
            method="autoround",
            group_size=8,
            autoround=AutoRoundPolicy(iters=4, batch_size=3, low_memory=enabled),
        )
        results.append(
            calibration_runner.quantize_layer_autoround(
                "layer",
                block,
                samples,
                samples,
                policy,
                device=torch.device("cpu"),
            )
        )
        assert not any(isinstance(m, AutoRoundLinear) for m in block.modules())
    for actual, expected in zip(
        low_memory.parameters(), reference.parameters(), strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual, expected in zip(results[1][2], results[0][2], strict=True):
        torch.testing.assert_close(actual[0][0], expected[0][0], rtol=0, atol=0)
