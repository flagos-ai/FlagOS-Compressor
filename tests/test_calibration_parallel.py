import copy
import json

import pytest
import torch
from torch import nn

from flagos_compressor.calibration.moe import LinearExperts2D
from flagos_compressor.calibration.parallel import CalibrationExecution, merge_samples
from flagos_compressor.calibration.checkpoint import LayerCheckpoints
from flagos_compressor.calibration.runner import (
    _autoround_loss,
    quantize_model_sequential,
)
from flagos_compressor.core.policy import QuantizationPolicy, AutoRoundPolicy, AWQPolicy
from flagos_compressor.formats.native_quantized import _state_for_export
from flagos_compressor.quantizers.autoround import AutoRoundLinear


def experts():
    original = nn.Module()
    original.hidden_dim = 16
    original.gate_up_proj = nn.Parameter(torch.randn(4, 16, 16) * 0.1)
    original.down_proj = nn.Parameter(torch.randn(4, 16, 8) * 0.1)
    return LinearExperts2D(original)


def test_merge_preserves_independent_sequences_and_sequence_only_positions():
    samples = [
        (
            (torch.randn(1, 5, 8),),
            {
                "position_ids": torch.arange(5)[None],
                "cache_position": torch.arange(5),
                "attention_mask": torch.zeros(1, 1, 5, 5),
                "past_key_values": None,
                "position_embeddings": {
                    "main": (torch.randn(1, 5, 4), torch.randn(1, 5, 4))
                },
            },
        )
        for _ in range(3)
    ]
    args, kwargs, sizes = merge_samples(samples)
    assert args[0].shape == (3, 5, 8) and sizes == [1, 1, 1]
    assert kwargs["position_ids"].shape == (3, 5)
    assert kwargs["cache_position"].shape == (5,)
    assert kwargs["position_embeddings"]["main"][0].shape == (3, 5, 4)
    samples[1][1]["past_key_values"] = object()
    with pytest.raises((TypeError, ValueError)):
        merge_samples(samples)


@pytest.mark.parametrize("scheme", [None, "w4a16", "w8a8"])
@pytest.mark.parametrize("devices", [("cpu",), ("cpu:0", "cpu:1")])
def test_grouped_experts_preserve_outputs_gradients_hooks_and_coverage(
    scheme, devices
):
    torch.manual_seed(9)
    original = experts()
    if scheme:
        w8a8 = scheme == "w8a8"
        for expert in original:
            for name in ["gate_proj", "up_proj", "down_proj"]:
                linear = getattr(expert, name)
                setattr(
                    expert,
                    name,
                    AutoRoundLinear(
                        linear,
                        bits=8 if w8a8 else 4,
                        group_size=linear.in_features if w8a8 else 8,
                        channel_scale_dtype=torch.bfloat16 if w8a8 else None,
                        low_memory=w8a8 and len(devices) > 1,
                        enable_minmax_tuning=True,
                    ),
                )
    grouped = copy.deepcopy(original)
    execution = CalibrationExecution(devices, expert_chunk_size=2)
    execution.place(grouped, torch.device("cpu"))
    x = torch.randn(9, 16, requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    routing = torch.tensor(
        [[0, 1], [2, 0], [1, 2], [2, 1], [0, 2], [1, 0], [0, 1], [1, 2], [2, 0]]
    )
    weights = torch.rand(9, 2)
    observed = [[], []]
    for n, model in enumerate([original, grouped]):
        model[0].gate_proj.register_forward_pre_hook(
            lambda m, a, n=n: observed[n].append(a[0].detach().clone())
        )
    try:
        expected = original(x, routing, weights)
        actual = grouped(y, routing, weights)
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-5)
        torch.testing.assert_close(observed[0][0], observed[1][0])
        expected.square().sum().backward()
        actual.square().sum().backward()
        torch.testing.assert_close(y.grad, x.grad, atol=1e-7, rtol=1e-4)
        for (name, a), (_, b) in zip(
            original.named_parameters(), grouped.named_parameters()
        ):
            if a.requires_grad:
                assert (a.grad is None) == (b.grad is None), name
                if a.grad is not None:
                    torch.testing.assert_close(b.grad, a.grad, atol=1e-7, rtol=1e-4)
        if scheme:
            assert grouped[3].gate_proj.num_optimization_rows == 0
            assert (
                grouped[0].gate_proj.num_optimization_rows
                == original[0].gate_proj.num_optimization_rows
            )
    finally:
        execution.close()


def test_grouped_w8a8_replay_quantizes_only_selected_inputs():
    from flagos_compressor.quantizers.w8a8 import quantized_linear_inputs

    torch.manual_seed(17)
    original = experts()
    grouped = copy.deepcopy(original)
    execution = CalibrationExecution(("cpu:0", "cpu:1"), expert_chunk_size=2)
    execution.place(grouped, torch.device("cpu"))
    x = torch.randn(5, 16)
    routing = torch.tensor([[0, 1], [2, 0], [1, 2], [2, 1], [0, 2]])
    weights = torch.rand(5, 2)
    scales = torch.linspace(0.5, 2.0, 16)

    def replay(model):
        selected = [model[0].gate_proj, model[2].up_proj]
        with quantized_linear_inputs(selected, scales):
            return model(x, routing, weights)

    try:
        expected = replay(original)
        assert not torch.allclose(expected, original(x, routing, weights))
        torch.testing.assert_close(replay(grouped), expected, atol=1e-7, rtol=1e-5)
    finally:
        execution.close()


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 8, bias=True)
        self.norm = nn.LayerNorm(8)

    def forward(self, hidden_states, **kwargs):
        return self.proj(self.norm(hidden_states))


def test_true_batch_loss_matches_serial_mean_and_parameter_gradients():
    torch.manual_seed(14)
    serial = Block()
    batched = copy.deepcopy(serial)
    execution = CalibrationExecution(("cpu",), batch_size=8)
    execution.place(batched, torch.device("cpu"))
    samples = [((torch.randn(1, 5, 8),), {}) for _ in range(8)]
    targets = [((torch.randn(1, 5, 8),), {}) for _ in range(8)]
    counts = [0, 0]

    def observe(which):
        def hook(*_):
            counts[which] += 1

        return hook

    serial.register_forward_hook(observe(0))
    batched.register_forward_hook(observe(1))
    loss_a = _autoround_loss(
        serial,
        samples,
        targets,
        list(range(8)),
        device=torch.device("cpu"),
        backward=True,
    )
    loss_b = _autoround_loss(
        batched,
        samples,
        targets,
        list(range(8)),
        device=torch.device("cpu"),
        backward=True,
    )
    assert loss_a == pytest.approx(loss_b, rel=1e-6)
    assert counts == [8, 1]
    for a, b in zip(serial.parameters(), batched.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=1e-7)
    execution.close()


def test_parallel_awq_preserves_full_coverage_scales_and_packed_results():
    from flagos_compressor.calibration.runner import quantize_layer_awq

    class MoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = nn.Linear(16, 4, bias=False)
            self.experts = experts()

        def forward(self, hidden_states):
            flat = hidden_states.reshape(-1, 16)
            weights, indices = self.gate(flat).softmax(-1).topk(2, dim=-1)
            return self.experts(flat, indices, weights).reshape_as(hidden_states)

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.post_attention_layernorm = nn.LayerNorm(16)
            self.mlp = MoE()

        def forward(self, x):
            return self.mlp(self.post_attention_layernorm(x))

    torch.manual_seed(291)
    a = Layer().eval()
    b = copy.deepcopy(a)
    samples = [((torch.randn(1, 12, 16),), {}) for _ in range(4)]
    policy = QuantizationPolicy(
        include_names=(r"\.experts\..*\.weight$",),
        method="awq",
        format="gptq",
        group_size=8,
        awq=AWQPolicy(n_grid=2, zero_point=False, scale_mode="power_of_two"),
    )
    execution = CalibrationExecution(
        ("cpu:0", "cpu:1"), batch_size=4, expert_chunk_size=2
    )
    execution.place(b, torch.device("cpu"))
    records = []
    outputs = []
    try:
        for layer in [a, b]:
            record = {}
            coverage = {}
            result = quantize_layer_awq(
                "layer",
                layer,
                samples,
                policy,
                device=torch.device("cpu"),
                scaling_report=record,
                coverage=coverage,
            )
            records.append((record, coverage))
            outputs.append(result)
        assert records[0] == records[1]
        for name in outputs[0]:
            for field in ["qweight", "qzeros", "scales", "g_idx"]:
                torch.testing.assert_close(
                    getattr(outputs[0][name].packed, field),
                    getattr(outputs[1][name].packed, field),
                    rtol=0,
                    atol=0,
                )
    finally:
        execution.close()


def test_forward_oom_retries_same_samples_without_double_counting_coverage():
    from flagos_compressor.calibration.modeling import forward_layer_samples

    layer = Block()
    execution = CalibrationExecution(("cpu",), batch_size=4)
    execution.place(layer, torch.device("cpu"))
    coverage = {"proj": 0}
    calls = []

    def observe(module, args):
        coverage["proj"] += args[0].shape[0] * args[0].shape[1]

    def fail_once(module, args, output):
        calls.append(args[0].shape[0])
        if len(calls) == 1:
            raise torch.OutOfMemoryError("simulated after forward")

    layer.proj.register_forward_pre_hook(observe)
    layer.register_forward_hook(fail_once)
    samples = [((torch.randn(1, 5, 8),), {}) for _ in range(4)]
    expected = [layer.proj(layer.norm(args[0])).detach() for args, _ in samples]
    coverage["proj"] = 0
    try:
        actual = forward_layer_samples(
            layer, samples, device=torch.device("cpu"), coverage=coverage
        )
        assert calls == [4, 2, 2] and coverage == {"proj": 20}
        for (args, _), target in zip(actual, expected):
            torch.testing.assert_close(args[0], target)
    finally:
        execution.close()


def test_optimizer_oom_discards_partial_gradients_and_reuses_selected_samples(
    monkeypatch,
):
    from flagos_compressor.calibration import runner

    torch.manual_seed(102)
    source = Block()
    samples = [((torch.randn(1, 5, 8),), {}) for _ in range(8)]
    policy = QuantizationPolicy(
        include_names=(r"\.proj\.weight$",),
        method="autoround",
        group_size=8,
        autoround=AutoRoundPolicy(iters=2, batch_size=8),
    )
    expected = copy.deepcopy(source)
    actual = copy.deepcopy(source)
    a = CalibrationExecution(("cpu",), batch_size=4)
    b = CalibrationExecution(("cpu",), batch_size=8)
    a.place(expected, torch.device("cpu"))
    b.place(actual, torch.device("cpu"))
    original = runner._autoround_loss
    calls = []

    def fail_after_backward(layer, inputs, outputs, indices, **kwargs):
        result = original(layer, inputs, outputs, indices, **kwargs)
        calls.append(list(indices))
        if len(calls) == 1:
            raise torch.OutOfMemoryError("simulated after partial backward")
        return result

    try:
        qa = runner.quantize_layer_autoround(
            "layer", expected, samples, samples, policy, device=torch.device("cpu")
        )[0]
        monkeypatch.setattr(runner, "_autoround_loss", fail_after_backward)
        qb = runner.quantize_layer_autoround(
            "layer", actual, samples, samples, policy, device=torch.device("cpu")
        )[0]
        assert calls[0] == calls[1] and b.batch_size == 4
        for name in qa:
            for field in ["qweight", "qzeros", "scales", "g_idx"]:
                torch.testing.assert_close(
                    getattr(qa[name].packed, field),
                    getattr(qb[name].packed, field),
                    rtol=0,
                    atol=0,
                )
    finally:
        a.close()
        b.close()


def test_interrupted_checkpoint_write_keeps_previous_complete_stream(
    tmp_path, monkeypatch
):
    import flagos_compressor.calibration.checkpoint as checkpoint

    layer = Block()
    store = LayerCheckpoints(tmp_path, {"source": "fixed"})
    streams = [((torch.ones(1, 2, 8),), {})]
    store.save("layers.0", layer, {}, streams, streams, {"layers": []}, [])
    original = checkpoint._save

    def fail_stream(path, value):
        if path.name == "streams.pt":
            raise OSError("simulated disk interruption")
        return original(path, value)

    monkeypatch.setattr(checkpoint, "_save", fail_stream)
    with pytest.raises(OSError, match="disk interruption"):
        store.save("layers.1", layer, {}, streams, streams, {"layers": []}, [])
    assert len(json.loads((tmp_path / "latest.json").read_text())["layers"]) == 1
    assert (tmp_path / "layer-0000/streams.pt").exists()


def test_layer_checkpoint_resumes_after_failure_without_requantizing_completed_layer(
    tmp_path, monkeypatch
):
    import flagos_compressor.calibration.runner as runner

    torch.manual_seed(41)
    source = nn.Module()
    source.layers = nn.ModuleList([Block(), Block()])
    samples = [((torch.randn(1, 4, 8),), {}) for _ in range(3)]
    policy = QuantizationPolicy(
        include_names=(r"\.proj\.weight$",),
        method="autoround",
        group_size=8,
        autoround=AutoRoundPolicy(iters=2, batch_size=2),
    )
    expected = copy.deepcopy(source)
    q_expected = quantize_model_sequential(
        [(f"layers.{i}", l) for i, l in enumerate(expected.layers)],
        samples,
        policy,
        device=torch.device("cpu"),
    )
    interrupted = copy.deepcopy(source)
    store = LayerCheckpoints(
        tmp_path / "checkpoints", {"source": "test-weights", "policy": "fixed"}
    )
    original = runner.quantize_layer_autoround

    def failing(name, *args, **kwargs):
        if name == "layers.1":
            raise RuntimeError("simulated interruption")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(runner, "quantize_layer_autoround", failing)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        quantize_model_sequential(
            [(f"layers.{i}", l) for i, l in enumerate(interrupted.layers)],
            samples,
            policy,
            device=torch.device("cpu"),
            checkpoints=store,
            report_path=tmp_path / "report.json",
            release_finished=True,
        )
    assert (
        len(json.loads((tmp_path / "checkpoints/latest.json").read_text())["layers"])
        == 1
    )
    resumed = copy.deepcopy(source)
    called = []

    def tracking(name, *args, **kwargs):
        called.append(name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(runner, "quantize_layer_autoround", tracking)
    q_actual = quantize_model_sequential(
        [(f"layers.{i}", l) for i, l in enumerate(resumed.layers)],
        samples,
        policy,
        device=torch.device("cpu"),
        report_path=tmp_path / "report.json",
        checkpoints=LayerCheckpoints(
            tmp_path / "checkpoints", {"source": "test-weights", "policy": "fixed"}
        ),
        release_finished=True,
    )
    assert called == ["layers.1"]
    a, b = _state_for_export(expected, q_expected), _state_for_export(resumed, q_actual)
    assert a.keys() == b.keys()
    for name in a:
        torch.testing.assert_close(a[name], b[name], rtol=0, atol=0)
    report = json.loads((tmp_path / "report.json").read_text())
    assert [l["name"] for l in report["layers"]] == ["layers.0", "layers.1"]
    with pytest.raises(ValueError, match="identity"):
        LayerCheckpoints(tmp_path / "checkpoints", {"source": "other-weights"})
    with (tmp_path / "checkpoints/layer-0000/weights.pt").open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        LayerCheckpoints(
            tmp_path / "checkpoints", {"source": "test-weights", "policy": "fixed"}
        ).restore(
            [(f"layers.{i}", l) for i, l in enumerate(copy.deepcopy(source).layers)]
        )
