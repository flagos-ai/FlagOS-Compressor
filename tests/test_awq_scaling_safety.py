import copy
import json

import pytest
import torch
from torch import nn

from flagos_compressor.calibration.awq_safety import (
    AWQConsumerDiscovery, AWQScalingCheck, AWQScaleTransaction,
    AWQScalingToleranceError,
)
from flagos_compressor.calibration.mappings import infer_awq_mappings
from flagos_compressor.calibration.runner import quantize_model_sequential
from flagos_compressor.core.policy import AWQPolicy, QuantizationPolicy
from flagos_compressor.quantizers.awq import apply_awq_scale


class AttentionWithExtraBranch(nn.Module):
    def __init__(self, mode="direct"):
        super().__init__()
        self.q_proj = nn.Linear(8, 8, bias=False)
        self.auxiliary = nn.Linear(8, 8, bias=False)
        self.mode = mode

    def forward(self, hidden_states):
        if self.mode == "functional":
            extra = nn.functional.linear(hidden_states, self.auxiliary.weight)
        else:
            extra_input = hidden_states
            if self.mode == "view":
                extra_input = hidden_states.view(-1, 8)
            elif self.mode == "clone":
                extra_input = hidden_states.clone()
            extra = self.auxiliary(input=extra_input).reshape_as(hidden_states)
        return self.q_proj(hidden_states) + extra


class BranchedBlock(nn.Module):
    def __init__(self, mode="direct"):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(8)
        self.self_attn = AttentionWithExtraBranch(mode)

    def forward(self, hidden_states, shared=None):
        if shared is not None:
            assert shared["calls"] == 0
            shared["calls"] += 1
        return self.self_attn(self.input_layernorm(hidden_states))


def policy():
    return QuantizationPolicy(selections=(), include_names=(r"self_attn\.q_proj\.weight$",),
                              method="awq", group_size=8, awq=AWQPolicy(n_grid=2))


def force_scale(monkeypatch):
    # Isolate mapping correctness from the scale search: every test exercises
    # an actual non-identity transform and the real rounding/packing path.
    monkeypatch.setattr("flagos_compressor.calibration.runner.search_awq_scale",
                        lambda *args, **kwargs: torch.tensor([0.5, 2.0] * 4))


def test_expert_local_mappings_keep_shared_and_routed_pairs_and_dense_layers():
    block = BranchedBlock()
    mlp = block.mlp = nn.Module()
    block.post_attention_layernorm = nn.LayerNorm(8)
    expert = nn.Module()
    expert.up_proj = nn.Linear(8, 8)
    expert.down_proj = nn.Linear(8, 8)
    mlp.experts = nn.ModuleList([expert])
    mlp.shared_expert = copy.deepcopy(expert)
    selected = {name for name, child in block.named_modules() if isinstance(child, nn.Linear)}
    mappings = infer_awq_mappings(block, selected, mapping_scope="expert_local")
    assert {mapping.previous_name for mapping in mappings} == {
        "mlp.experts.0.up_proj", "mlp.shared_expert.up_proj"}
    dense = BranchedBlock()
    assert infer_awq_mappings(dense, selected, mapping_scope="expert_local") == infer_awq_mappings(dense, selected)


def test_expert_local_mappings_use_custom_container_ownership():
    class LocalExperts(nn.ModuleList):
        def forward(self, inputs, indices, weights):
            return inputs

    block = BranchedBlock()
    block.mlp = nn.Module()
    block.mlp.local_experts = LocalExperts()
    expert = nn.Module()
    expert.up_proj = nn.Linear(8, 8)
    expert.down_proj = nn.Linear(8, 8)
    block.mlp.local_experts.append(expert)
    block.post_attention_layernorm = nn.LayerNorm(8)
    block.mlp.router = nn.Linear(8, 1)
    selected = {name for name, child in block.named_modules() if isinstance(child, nn.Linear)}

    mappings = infer_awq_mappings(block, selected, mapping_scope="expert_local")

    assert [(item.previous_name, item.linear_names) for item in mappings] == [
        ("mlp.local_experts.0.up_proj", ("mlp.local_experts.0.down_proj",)),
    ]


def test_expert_local_linearized_container_excludes_norm_and_router_mappings():
    from flagos_compressor.calibration.moe import LinearExperts2D

    source = nn.Module()
    source.hidden_dim = 4
    source.gate_up_proj = nn.Parameter(torch.ones(2, 8, 4))
    source.down_proj = nn.Parameter(torch.ones(2, 4, 4))

    block = nn.Module()
    block.post_attention_layernorm = nn.LayerNorm(4)
    block.mlp = nn.Module()
    block.mlp.local_experts = LinearExperts2D(source)
    block.mlp.router = nn.Linear(4, 2)
    selected = {
        name for name, child in block.named_modules() if isinstance(child, nn.Linear)
    }

    mappings = infer_awq_mappings(block, selected, mapping_scope="expert_local")

    assert [
        (item.previous_name, item.linear_names, item.expert_root)
        for item in mappings
    ] == [
        (
            "mlp.local_experts.0.up_proj",
            ("mlp.local_experts.0.down_proj",),
            "mlp.local_experts.0",
        ),
        (
            "mlp.local_experts.1.up_proj",
            ("mlp.local_experts.1.down_proj",),
            "mlp.local_experts.1",
        ),
    ]
    assert all("router" not in name for item in mappings for name in item.linear_names)


@pytest.mark.parametrize("mode", ["direct", "view"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_new_floating_branch_is_balanced_but_not_quantized(tmp_path, monkeypatch, mode, dtype):
    torch.manual_seed(3)
    block = BranchedBlock(mode).to(dtype).eval()
    original = block.self_attn.auxiliary.weight.detach().clone()
    sample = ((torch.randn(1, 6, 8).to(dtype),), {"shared": {"calls": 0}})
    force_scale(monkeypatch)
    path = tmp_path / "report.json"
    result = quantize_model_sequential([("model.layers.0", block)], [sample], policy(),
                                      device=torch.device("cpu"), awq_report_path=path)
    assert set(result) == {"model.layers.0.self_attn.q_proj"}
    torch.testing.assert_close(block.self_attn.auxiliary.weight,
                               original * torch.tensor([0.5, 2.0] * 4).to(dtype), rtol=0, atol=0)
    report = json.loads(path.read_text())["layers"][0]["awq_scaling"]
    assert report["state"] == "passed"
    assert report["checked_samples"] == 1
    assert report["mappings"][0]["discovered"] == ["self_attn.auxiliary"]
    assert sample[1]["shared"] == {"calls": 0}


def test_route_change_with_same_expert_counts_stops_verification():
    from flagos_compressor.calibration.moe import LinearExperts2D
    from flagos_compressor.calibration.runner import _run_samples

    class RoutedBlock(nn.Module):
        def __init__(self):
            super().__init__()
            bank = nn.Module()
            bank.down_proj = nn.Parameter(torch.ones(2, 4, 4))
            bank.up_proj = nn.Parameter(torch.ones(2, 4, 4))
            self.experts = LinearExperts2D(bank)
            self.ids = torch.tensor([[0], [1]])

        def forward(self, inputs):
            return self.experts(inputs, self.ids, torch.ones_like(self.ids, dtype=inputs.dtype))

    layer = RoutedBlock()
    samples = [((torch.ones(2, 4),), {})]
    device = torch.device("cpu")
    check = AWQScalingCheck(layer, samples, check_expert_routes=True)
    with check.capture_branches(layer):
        _run_samples(layer, samples, device, before_forward=check.begin_sample, after_forward=check.observe)
    layer.ids = layer.ids.flip(0)
    with pytest.raises(RuntimeError, match="expert routing changed"):
        check.verify(layer, samples, device)
    assert "failure" not in check.report


def test_native_expert_route_indices_are_checked():
    from flagos_compressor.calibration.runner import _run_samples

    class Expert(nn.Module):
        def __init__(self):
            super().__init__()
            self.up_proj = nn.Linear(4, 4, bias=False)
            self.down_proj = nn.Linear(4, 4, bias=False)

        def forward(self, inputs):
            return self.down_proj(self.up_proj(inputs))

    class NativeExperts(nn.ModuleList):
        def forward(self, inputs, indices, weights):
            return self[0](inputs) * weights[..., :1]

    class RoutedBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = NativeExperts([Expert(), Expert()])
            self.ids = torch.tensor([[0], [1]])

        def forward(self, inputs):
            return self.experts(inputs, self.ids, torch.ones_like(self.ids, dtype=inputs.dtype))

    layer = RoutedBlock()
    samples = [((torch.ones(2, 4),), {})]
    check = AWQScalingCheck(layer, samples, check_expert_routes=True)
    with check.capture_branches(layer):
        _run_samples(layer, samples, torch.device("cpu"),
                     before_forward=check.begin_sample, after_forward=check.observe)
    check.verify(layer, samples, torch.device("cpu"))

    assert check.report["routing_verified"] is True
    assert check.report["checked_route_calls"] == 1

    changed = AWQScalingCheck(layer, samples, check_expert_routes=True)
    with changed.capture_branches(layer):
        _run_samples(layer, samples, torch.device("cpu"),
                     before_forward=changed.begin_sample, after_forward=changed.observe)
    layer.ids = layer.ids.flip(0)
    with pytest.raises(RuntimeError, match="expert routing changed"):
        changed.verify(layer, samples, torch.device("cpu"))
    assert changed.report["checked_route_calls"] == 1


def test_unobservable_native_expert_routes_are_reported():
    class UnobservableExperts(nn.ModuleList):
        def forward(self, inputs):
            return self[0](inputs)

    class Expert(nn.Module):
        def __init__(self):
            super().__init__()
            self.up_proj = nn.Linear(4, 4, bias=False)
            self.down_proj = nn.Linear(4, 4, bias=False)

        def forward(self, inputs):
            return self.down_proj(self.up_proj(inputs))

    class RoutedBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = UnobservableExperts([Expert(), Expert()])

        def forward(self, inputs):
            return self.experts(inputs)

    from flagos_compressor.calibration.runner import _run_samples

    layer = RoutedBlock()
    samples = [((torch.ones(2, 4),), {})]
    check = AWQScalingCheck(layer, samples, check_expert_routes=True)
    with check.capture_branches(layer):
        _run_samples(
            layer,
            samples,
            torch.device("cpu"),
            before_forward=check.begin_sample,
            after_forward=check.observe,
        )

    check.verify(layer, samples, torch.device("cpu"))

    assert check.report["state"] == "passed"
    assert check.report["routing_verified"] is False
    assert "route indices were not present" in check.report["routing_unverified_reason"]


@pytest.mark.parametrize("mode", ["clone"])
def test_unrecognized_branch_fails_before_packing_and_restores_weights(tmp_path, monkeypatch, mode):
    torch.manual_seed(4)
    block = BranchedBlock(mode).eval()
    original = copy.deepcopy(block.state_dict())
    force_scale(monkeypatch)
    def no_packing(*args, **kwargs):
        pytest.fail("unsafe scaling reached weight packing")
    monkeypatch.setattr("flagos_compressor.calibration.runner.pack_autoawq_gemm", no_packing)
    path = tmp_path / "report.json"
    with pytest.raises(RuntimeError, match="scaling changed the layer before quantization"):
        quantize_model_sequential([("model.layers.0", block)],
                                 [((torch.randn(1, 6, 8),), {})], policy(),
                                 device=torch.device("cpu"), awq_report_path=path)
    for name, tensor in block.state_dict().items():
        torch.testing.assert_close(tensor, original[name], rtol=0, atol=0)
    report = json.loads(path.read_text())
    assert report["state"] == "failed"
    assert report["layers"][0]["awq_scaling"]["weights_restored"]
    assert "failure" in report["layers"][0]["awq_scaling"]
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in block.modules())


def test_discovery_skips_linear_with_known_and_unobserved_inputs():
    class ReusedBlock(BranchedBlock):
        def forward(self, hidden_states):
            return super().forward(hidden_states) + self.self_attn.auxiliary(hidden_states)
    block = ReusedBlock().eval()
    discovery = AWQConsumerDiscovery(block, infer_awq_mappings(block, {"self_attn.q_proj"}))
    with discovery.capture():
        block(torch.randn(1, 3, 8))
    resolved, records = discovery.resolve()
    assert resolved == []
    assert records[0]["state"] == "skipped"
    assert "unobserved source" in records[0]["reasons"][0]


def test_discovery_observes_conditional_branch_after_first_sample():
    class ConditionalAttention(AttentionWithExtraBranch):
        def forward(self, hidden_states):
            output = self.q_proj(hidden_states)
            if hidden_states[0, 0, 0] > 0:
                output = output + self.auxiliary(hidden_states)
            return output
    block = BranchedBlock().eval()
    block.self_attn = ConditionalAttention()
    discovery = AWQConsumerDiscovery(block, infer_awq_mappings(block, {"self_attn.q_proj"}))
    values = torch.tensor([[[-7., 1, 1, 1, 1, 1, 1, 1]]])
    with discovery.capture():
        block(values)
        block(-values)
    _, records = discovery.resolve()
    assert records[0]["discovered"] == ["self_attn.auxiliary"]


def test_scaled_norm_shared_by_attention_and_mlp_discovers_both():
    class ParallelBlock(BranchedBlock):
        def __init__(self):
            super().__init__()
            self.parallel_mlp = nn.Linear(8, 8, bias=False)
        def forward(self, hidden_states):
            x = self.input_layernorm(hidden_states)
            return self.self_attn(x) + self.parallel_mlp(x)
    block = ParallelBlock().eval()
    discovery = AWQConsumerDiscovery(block, infer_awq_mappings(block, {"self_attn.q_proj"}))
    with discovery.capture():
        block(torch.randn(1, 4, 8))
    resolved, _ = discovery.resolve()
    assert set(resolved[0].linear_names) == {
        "self_attn.q_proj", "self_attn.auxiliary", "parallel_mlp"}


def test_custom_linear_forward_is_not_assumed_to_be_linear():
    class SquaredWeight(nn.Linear):
        def forward(self, input):
            return nn.functional.linear(input, self.weight.square())
    block = BranchedBlock().eval()
    block.self_attn.auxiliary = SquaredWeight(8, 8, bias=False)
    discovery = AWQConsumerDiscovery(block, infer_awq_mappings(block, {"self_attn.q_proj"}))
    with discovery.capture():
        block(torch.randn(1, 3, 8))
    _, records = discovery.resolve()
    assert records[0]["discovered"] == []


def test_transaction_rejects_tied_parameters_but_allows_disjoint_expert_slices():
    block = BranchedBlock()
    bank = torch.randn(2, 8, 8)
    block.self_attn.q_proj.weight = nn.Parameter(bank[0])
    block.self_attn.auxiliary.weight = nn.Parameter(bank[1])
    with AWQScaleTransaction(block) as transaction:
        transaction.remember(block.input_layernorm, [block.self_attn.q_proj, block.self_attn.auxiliary])
    block.self_attn.auxiliary.weight = nn.Parameter(bank[0])
    with pytest.raises(RuntimeError, match="aliased parameters"):
        with AWQScaleTransaction(block) as transaction:
            transaction.remember(block.input_layernorm, [block.self_attn.q_proj])


def test_transaction_restores_all_earlier_transforms_on_later_failure():
    block = BranchedBlock()
    original = copy.deepcopy(block.state_dict())
    with pytest.raises(RuntimeError, match="later search failed"):
        with AWQScaleTransaction(block) as transaction:
            transaction.remember(block.input_layernorm, [block.self_attn.q_proj])
            apply_awq_scale(block.input_layernorm, [block.self_attn.q_proj], torch.full((8,), 2.))
            raise RuntimeError("later search failed")
    for name, tensor in block.state_dict().items():
        torch.testing.assert_close(tensor, original[name], rtol=0, atol=0)


def test_check_covers_later_sample_and_shared_state_even_when_output_is_unchanged():
    class StateBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.ones(8))
        def forward(self, x, shared):
            assert not shared
            shared["later_layer_input"] = x * self.scale
            return torch.zeros_like(x)
    from flagos_compressor.calibration.runner import _run_samples
    block = StateBlock().eval()
    samples = [((torch.ones(1, 2, 8) * i,), {"shared": {}}) for i in range(5)]
    check = AWQScalingCheck(block, samples)
    _run_samples(block, samples, torch.device("cpu"), after_forward=check.observe)
    with torch.no_grad():
        block.scale.mul_(2)
    with pytest.raises(RuntimeError, match="scaling changed"):
        check.verify(block, samples, torch.device("cpu"))
    assert check.report["failure"]["sample_index"] > 0
    assert "later_layer_input" in check.report["failure"]["output"]
    assert all(not kwargs["shared"] for _, kwargs in samples)


def test_check_rejects_unknown_activation_clamp():
    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.up_proj = nn.Linear(8, 8, bias=False)
            self.down_proj = nn.Linear(8, 8, bias=False)
            with torch.no_grad():
                self.up_proj.weight.copy_(torch.eye(8))
                self.down_proj.weight.copy_(torch.eye(8))
        def forward(self, x):
            # No known limit/swiglu_limit attribute: name matching cannot see it.
            return self.down_proj(self.up_proj(x).clamp(-1, 1))
    from flagos_compressor.calibration.runner import _run_samples
    block = nn.Sequential(MLP()).eval()
    samples = [((torch.full((1, 2, 8), 1.5),), {})]
    check = AWQScalingCheck(block, samples)
    _run_samples(block, samples, torch.device("cpu"), after_forward=check.observe)
    apply_awq_scale(block[0].up_proj, [block[0].down_proj], torch.full((8,), 2.))
    with pytest.raises(RuntimeError, match="scaling changed"):
        check.verify(block, samples, torch.device("cpu"))


@pytest.mark.parametrize("change", ["route_count", "expert_identity", "many_calls"])
def test_branch_structure_failure_records_routing_difference_without_large_dump(change):
    class RoutedBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = nn.ModuleList([nn.Linear(4, 4) for _ in range(20)])
            self.rows = 1
            self.first = 0
            self.count = 1

        def forward(self, x):
            # Keep the public output fixed: branch structure is an independent
            # safety check and must still reject changed routing.
            for expert in self.experts[self.first:self.first + self.count]:
                expert(x[:self.rows])
            return torch.zeros_like(x)

    from flagos_compressor.calibration.runner import _run_samples
    block = RoutedBlock().eval()
    samples = [((torch.ones(3, 4),), {})]
    check = AWQScalingCheck(block, samples)
    with check.capture_branches(block):
        _run_samples(block, samples, torch.device("cpu"),
                     before_forward=check.begin_sample, after_forward=check.observe)
    if change == "route_count":
        block.rows = 2
    elif change == "expert_identity":
        block.first = 1
    else:
        block.count = 20
    with pytest.raises(RuntimeError, match="Linear branch call structure changed"):
        check.verify(block, samples, torch.device("cpu"))
    failure = check.report["failure"]
    assert failure["reason"] == "linear_branch_structure_changed"
    assert failure["sample_index"] == 0
    assert check.report["state"] == "failed" and check.report["checked_samples"] == 0
    if change == "route_count":
        assert failure["reshaped_calls"] == 1
        assert failure["differences"] == [{"output": "branch.experts.0[0]",
                                           "expected_shape": [1, 4], "actual_shape": [2, 4]}]
    elif change == "expert_identity":
        assert failure["missing_calls"] == failure["unexpected_calls"] == 1
        assert failure["differences"][0]["actual_shape"] is None
        assert failure["differences"][1]["expected_shape"] is None
    else:
        assert failure["unexpected_calls"] == 19
        assert len(failure["differences"]) == 16 and failure["omitted_differences"] == 3
    assert all(not m._forward_hooks for m in block.modules())


@pytest.mark.parametrize("family", ["Llama", "Gemma", "Qwen3"])
def test_partial_attention_selection_keeps_unselected_kv_correct(tmp_path, family):
    import transformers
    from flagos_compressor.calibration.modeling import capture_first_layer_inputs, decoder_layers
    torch.manual_seed(8)
    config_cls = getattr(transformers, family + "Config")
    model_cls = getattr(transformers, family + "ForCausalLM")
    model = model_cls(config_cls(hidden_size=16, intermediate_size=32, head_dim=8,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        vocab_size=32, max_position_embeddings=32, use_cache=False)).eval()
    layers = decoder_layers(model)
    samples = capture_first_layer_inputs(model, layers[0][1],
        [{"input_ids": torch.randint(0, 32, (1, 8))}], device=torch.device("cpu"))
    path = tmp_path / "llama.json"
    result = quantize_model_sequential(layers, samples, policy(), device=torch.device("cpu"), awq_report_path=path)
    assert len(result) == 1
    report = json.loads(path.read_text())["layers"][0]["awq_scaling"]
    assert report["state"] == "passed"
    assert set(report["mappings"][0]["discovered"]) == {"self_attn.k_proj", "self_attn.v_proj"}


def test_latent_query_branch_is_discovered_without_a_deepseek_class_name():
    class CustomLatentAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_a_proj = nn.Linear(8, 8, bias=False)
            self.q_a_norm = nn.LayerNorm(8)
            self.q_b_proj = nn.Linear(8, 8, bias=False)
            self.extra_query = nn.Linear(8, 8, bias=False)
        def forward(self, x):
            latent = self.q_a_norm(self.q_a_proj(x))
            return self.q_b_proj(latent) + self.extra_query(latent)
    from flagos_compressor.calibration.runner import _run_samples
    block = BranchedBlock().eval()
    block.self_attn = CustomLatentAttention()
    samples = [((torch.randn(1, 4, 8),), {})]
    mappings = infer_awq_mappings(block, {"self_attn.q_a_proj", "self_attn.q_b_proj"})
    discovery = AWQConsumerDiscovery(block, mappings)
    check = AWQScalingCheck(block, samples)
    with discovery.capture():
        _run_samples(block, samples, torch.device("cpu"), after_forward=check.observe)
    mappings, records = discovery.resolve()
    assert records[1]["discovered"] == ["self_attn.extra_query"]
    modules = dict(block.named_modules())
    for mapping in mappings:
        apply_awq_scale(modules[mapping.previous_name], [modules[n] for n in mapping.linear_names],
                        torch.tensor([0.5, 2.] * 4))
    check.verify(block, samples, torch.device("cpu"))
    assert check.report["state"] == "passed"


@pytest.mark.parametrize("mode", ["functional", "alternating"])
def test_uncertain_connection_skips_scaling_and_continues_quantization(tmp_path, monkeypatch, mode):
    class AlternatingAttention(AttentionWithExtraBranch):
        def __init__(self):
            super().__init__()
            self.calls = 0
        def forward(self, hidden_states):
            self.mode = "direct" if self.calls % 2 == 0 else "clone"
            self.calls += 1
            return super().forward(hidden_states)
    block = BranchedBlock("functional").eval()
    if mode == "alternating":
        block.self_attn = AlternatingAttention()
    original_norm = block.input_layernorm.weight.detach().clone()
    original_auxiliary = block.self_attn.auxiliary.weight.detach().clone()
    with torch.no_grad():
        block.self_attn.auxiliary.weight.mul_(0.03)
        original_auxiliary.mul_(0.03)
    def no_search(*args, **kwargs):
        pytest.fail("uncertain mapping must not be scaled")
    monkeypatch.setattr("flagos_compressor.calibration.runner.search_awq_scale", no_search)
    path = tmp_path / "report.json"
    result = quantize_model_sequential([("model.layers.0", block)],
        [((torch.randn(1, 4, 8),), {}) for _ in range(2)], policy(),
        device=torch.device("cpu"), awq_report_path=path)
    assert result
    torch.testing.assert_close(block.input_layernorm.weight, original_norm, rtol=0, atol=0)
    torch.testing.assert_close(block.self_attn.auxiliary.weight, original_auxiliary, rtol=0, atol=0)
    report = json.loads(path.read_text())["layers"][0]["awq_scaling"]
    assert report["state"] == "passed"
    assert report["applied_mappings"] == 0
    assert report["mappings"][0]["state"] == "skipped"
    assert report["mappings"][0]["reasons"]


def test_known_conflicting_producers_are_distinct_from_unobserved_inputs():
    from flagos_compressor.calibration.mappings import AWQMapping
    class Block(BranchedBlock):
        def __init__(self):
            super().__init__()
            self.other_norm = nn.LayerNorm(8)
        def forward(self, x):
            return super().forward(x) + self.self_attn.auxiliary(self.other_norm(x))
    block = Block()
    mappings = infer_awq_mappings(block, {"self_attn.q_proj"})
    mappings.append(AWQMapping("other_norm", ("self_attn.q_proj",),
                              ("self_attn.q_proj",), "self_attn", "self_attn"))
    discovery = AWQConsumerDiscovery(block, mappings)
    with discovery.capture():
        block(torch.randn(1, 3, 8))
    assert discovery.uses["self_attn.auxiliary"] == {"input_layernorm", "other_norm"}
    with pytest.raises(RuntimeError, match="reused Linear"):
        discovery.resolve()


def test_small_bf16_branch_error_cannot_hide_in_whole_layer_rms(tmp_path, monkeypatch):
    torch.manual_seed(14)
    block = BranchedBlock("clone").to(torch.bfloat16).eval()
    with torch.no_grad():
        block.self_attn.auxiliary.weight.mul_(0.01)
    original = copy.deepcopy(block.state_dict())
    force_scale(monkeypatch)
    path = tmp_path / "report.json"
    with pytest.raises(RuntimeError, match="branch.self_attn.auxiliary"):
        quantize_model_sequential([("model.layers.0", block)],
            [((torch.randn(1, 32, 8).bfloat16(),), {})], policy(),
            device=torch.device("cpu"), awq_report_path=path)
    report = json.loads(path.read_text())["layers"][0]["awq_scaling"]
    assert report["failure"]["output"].startswith("branch.self_attn.auxiliary")
    assert report["weights_restored"]
    for name, tensor in block.state_dict().items():
        torch.testing.assert_close(tensor, original[name], rtol=0, atol=0)


@pytest.mark.parametrize("overlap", [False, True])
def test_strided_fused_views_use_actual_storage_elements_and_restore(overlap):
    block = BranchedBlock()
    # Common fused storage: transpose first, then split output channels.
    bank = torch.randn(8, 16)
    block.self_attn.q_proj.weight = nn.Parameter(bank.T[:8])
    block.self_attn.auxiliary.weight = nn.Parameter(bank.T[7:15] if overlap else bank.T[8:])
    assert not block.self_attn.q_proj.weight.is_contiguous()
    original = bank.clone()
    if overlap:
        with pytest.raises(RuntimeError, match="aliased parameters"):
            with AWQScaleTransaction(block) as transaction:
                transaction.remember(block.input_layernorm, [block.self_attn.q_proj])
    else:
        with pytest.raises(RuntimeError, match="rollback"):
            with AWQScaleTransaction(block) as transaction:
                transaction.remember(block.input_layernorm,
                                     [block.self_attn.q_proj, block.self_attn.auxiliary])
                apply_awq_scale(block.input_layernorm,
                    [block.self_attn.q_proj, block.self_attn.auxiliary], torch.full((8,), 2.))
                raise RuntimeError("rollback")
        torch.testing.assert_close(bank, original, rtol=0, atol=0)


def test_inference_mode_fails_explicitly_and_removes_hooks():
    block = BranchedBlock()
    with torch.inference_mode(), pytest.raises(RuntimeError, match="version counters"):
        quantize_model_sequential([("model.layers.0", block)],
            [((torch.randn(1, 4, 8),), {})], policy(), device=torch.device("cpu"))
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in block.modules())


def test_cache_mutation_is_checked_even_if_output_is_unchanged():
    from types import SimpleNamespace
    from flagos_compressor.calibration.runner import _run_samples
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.ones(8))
        def forward(self, x, past_key_values):
            assert past_key_values.steps == 0
            past_key_values.steps += 1
            past_key_values.keys = x * self.scale
            return torch.zeros_like(x)
    block = Block().eval()
    cache = SimpleNamespace(steps=0, keys=None)
    samples = [((torch.ones(1, 4, 8),), {"past_key_values": cache})]
    check = AWQScalingCheck(block, samples)
    _run_samples(block, samples, torch.device("cpu"), after_forward=check.observe)
    with torch.no_grad():
        block.scale.mul_(2)
    with pytest.raises(RuntimeError, match="past_key_values.keys"):
        check.verify(block, samples, torch.device("cpu"))
    assert cache.steps == 0 and cache.keys is None


def test_bf16_outlier_one_ulp_is_not_a_scaling_failure():
    block = nn.Linear(8, 8, dtype=torch.bfloat16)
    check = AWQScalingCheck(block, [((torch.ones(1, 8, dtype=torch.bfloat16),), {})])
    reference = torch.ones(8192, dtype=torch.bfloat16)
    reference[0] = 1024
    actual = reference.clone()
    actual[0] = torch.nextafter(reference[0], torch.tensor(float('inf'), dtype=torch.bfloat16))
    passed, error = check._compare(reference, actual)
    assert error['max_error_over_rms'] > 0.2
    assert passed


@pytest.mark.parametrize('reference_at_error,delta', [(100, 4), (0, 0.5)])
def test_local_corruption_is_rejected_even_when_global_rms_passes(reference_at_error, delta):
    block = nn.Linear(8, 8, dtype=torch.bfloat16)
    check = AWQScalingCheck(block, [((torch.ones(1, 8, dtype=torch.bfloat16),), {})])
    reference = torch.ones(65536, dtype=torch.bfloat16)
    reference[0] = reference_at_error
    actual = reference.clone()
    actual[0] += delta
    passed, error = check._compare(reference, actual)
    assert error['relative_rms_error'] < 0.02
    assert error['max_error_over_elementwise_tolerance'] > 1
    assert not passed


def test_global_drift_remains_rejected_with_outlier_aware_local_bound():
    block = nn.Linear(8, 8, dtype=torch.bfloat16)
    check = AWQScalingCheck(block, [((torch.ones(1, 8, dtype=torch.bfloat16),), {})])
    reference = torch.ones(1024, dtype=torch.bfloat16)
    passed, error = check._compare(reference, reference * 1.05)
    assert error['max_error_over_elementwise_tolerance'] < 1
    assert error['relative_rms_error'] > 0.02
    assert not passed


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
def test_scaling_tolerance_error_keeps_metrics_and_dtype_limits(dtype):
    layer = nn.Identity()
    inputs = torch.ones(4, dtype=dtype)
    samples = [((inputs,), {})]
    check = AWQScalingCheck(layer, samples)
    check.observe(0, inputs, {})
    inputs.mul_(2)

    with pytest.raises(AWQScalingToleranceError, match="sample 0, output") as raised:
        check.verify(layer, samples, torch.device("cpu"))

    error = raised.value
    dtype_key = str(dtype).removeprefix("torch.")
    limits = check.report["tolerances_by_output_dtype"]
    assert error.sample_index == 0 and error.output == "output"
    assert error.metrics["output_dtype"] == dtype_key
    assert error.metrics["relative_rms_error"] == 1.0
    assert error.tolerance == limits["float32" if dtype == torch.float64 else dtype_key]
    assert check.report["failure"] == {"sample_index": 0, "output": "output", **error.metrics}
