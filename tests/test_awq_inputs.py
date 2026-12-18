"""AWQ must replay each sample's actual attention and MoE arguments."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from flagos_compressor.calibration.awq_inputs import AWQCall, AWQReplay
from flagos_compressor.calibration.modeling import capture_first_layer_inputs, decoder_layers
from flagos_compressor.calibration.moe import linearize_fused_experts
from flagos_compressor.calibration.runner import quantize_layer_awq
from flagos_compressor.core.policy import AWQPolicy, QuantizationPolicy
from flagos_compressor.quantizers.awq import search_awq_scale


@pytest.mark.parametrize("keyword_input", [False, True])
def test_replay_keeps_positional_ids_masks_and_mutable_state_per_call(keyword_input):
    class Module(nn.Module):
        def forward(self, hidden_states, input_ids, *, mask, state):
            assert state.count == 0
            state.count += 1
            return hidden_states + input_ids.unsqueeze(-1) * mask

    module = Module()
    calls, features, expected = [], [], []
    for rows in [1, 2]:
        hidden = torch.randn(rows, 3, 4)
        ids = torch.arange(rows * 3).reshape(rows, 3)
        state = SimpleNamespace(count=0)
        kwargs = {"mask": torch.full((rows, 3, 1), rows), "state": state}
        args = (hidden, ids)
        if keyword_input:
            kwargs.update(hidden_states=hidden, input_ids=ids)
            args = ()
        calls.append(AWQCall.capture(args, kwargs))
        expected.append(module(*args, **kwargs))
        features.append(hidden)
        assert state.count == 1  # The captured snapshot predates this mutation.
    replay = AWQReplay(module, calls)
    for _ in range(2):
        torch.testing.assert_close(replay(torch.cat(features)), torch.cat(expected))
    with pytest.raises(ValueError, match="feature rows"):
        replay(torch.cat(features)[:1])


def test_runner_search_replays_real_cache_and_each_samples_arguments():
    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(8, 8, bias=False)
            self.seen = []
        def forward(self, hidden_states, positions, *, past_key_values, use_cache):
            assert past_key_values is not None
            assert past_key_values.steps == 0
            assert use_cache is True
            past_key_values.steps += 1
            self.seen.append(positions[0, 0].item())
            return self.q_proj(hidden_states) + positions.unsqueeze(-1)
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.LayerNorm(8)
            self.self_attn = Attention()
        def forward(self, x, positions, past_key_values, use_cache):
            return self.self_attn(self.input_layernorm(x), positions,
                                 past_key_values=past_key_values, use_cache=use_cache)
    block = Block().eval()
    samples = [((torch.randn(1, 4, 8),), {
        "positions": torch.arange(4).unsqueeze(0) + start,
        "past_key_values": SimpleNamespace(steps=0), "use_cache": True,
    }) for start in (0, 10)]
    report = {}
    result = quantize_layer_awq("layer", block, samples,
        QuantizationPolicy(selections=("linear",), method="awq", num_bits=4,
                           group_size=8, awq=AWQPolicy(n_grid=2)),
        device=torch.device("cpu"), scaling_report=report)
    assert result and report["applied_mappings"] == 1
    assert block.self_attn.seen == [0, 10] * 5  # capture, reference, 2 candidates, verify
    assert all(kwargs["past_key_values"].steps == 0 for _, kwargs in samples)


@pytest.mark.parametrize("mlp_type", ["moe", "hash_moe"])
@pytest.mark.parametrize("attention_type", [
    "sliding_attention", "compressed_sparse_attention", "heavily_compressed_attention",
])
def test_v4_awq_multiple_samples_preserve_attention_and_router_arguments(mlp_type, attention_type):
    pytest.importorskip("transformers.models.deepseek_v4.modeling_deepseek_v4")
    from transformers import DeepseekV4Config, DeepseekV4ForCausalLM

    torch.manual_seed(31)
    config = DeepseekV4Config(
        vocab_size=32, hidden_size=32, moe_intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        head_dim=16, qk_rope_head_dim=4, q_lora_rank=16,
        num_experts_per_tok=1, n_routed_experts=2, n_shared_experts=1,
        max_position_embeddings=512, layer_types=[attention_type],
        mlp_layer_types=[mlp_type], hc_mult=2, hc_sinkhorn_iters=2,
        o_groups=2, o_lora_rank=16, index_n_heads=2, index_head_dim=16,
        index_topk=2, num_nextn_predict_layers=0, use_cache=False,
    )
    model = DeepseekV4ForCausalLM(config).eval()
    layer_name, layer = decoder_layers(model)[0]
    if mlp_type == "hash_moe":
        layer.mlp.gate.tid2eid.copy_((torch.arange(config.vocab_size) % 2).unsqueeze(-1))
    linearize_fused_experts(model)
    batches = [
        {"input_ids": (torch.arange(256) + offset).remainder(32).unsqueeze(0),
         "attention_mask": torch.ones(1, 256, dtype=torch.long)}
        for offset in [0, 7]
    ]
    samples = capture_first_layer_inputs(model, layer, batches, device=torch.device("cpu"))
    observed = []
    handle = layer.mlp.register_forward_pre_hook(
        lambda _m, args, kwargs: observed.append(
            (args[1] if len(args) > 1 else kwargs["input_ids"]).clone()
        ), with_kwargs=True,
    )
    try:
        results = quantize_layer_awq(
            layer_name, layer, samples,
            QuantizationPolicy(selections=("linear",), method="awq", num_bits=4,
                               group_size=8, awq=AWQPolicy(n_grid=2)),
            device=torch.device("cpu"),
        )
    finally:
        handle.remove()
    assert results
    assert len(observed) > len(samples)  # Includes scale-search replays.
    assert all(any(torch.equal(ids, batch["input_ids"]) for batch in batches) for ids in observed)
    for batch in batches:
        assert sum(torch.equal(ids, batch["input_ids"]) for ids in observed) > 1


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_replay_moves_cache_tensors_and_isolates_mutable_cycles(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    class Module(nn.Module):
        def forward(self, x, past_key_values):
            assert past_key_values.self is past_key_values
            assert past_key_values.alias is past_key_values.keys
            assert past_key_values.keys.device == x.device
            past_key_values.keys.add_(1)
            return x + past_key_values.keys
    cache = SimpleNamespace(keys=torch.zeros(1, 2, 4, device=device))
    cache.self, cache.alias = cache, cache.keys
    x = torch.ones(1, 2, 4, device=device)
    call = AWQCall.capture((x,), {"past_key_values": cache})
    assert call.kwargs["past_key_values"].keys.device.type == "cpu"
    replay = AWQReplay(Module(), [call])
    for _ in range(2):
        torch.testing.assert_close(replay(x), torch.full_like(x, 2))
    assert not cache.keys.any()
    assert not call.kwargs["past_key_values"].keys.any()


@pytest.mark.parametrize("scale_mode", ["continuous", "power_of_two"])
@pytest.mark.parametrize("bits", [4, 8])
def test_streamed_scale_search_matches_full_corpus_with_unequal_call_sizes(
    scale_mode, bits
):
    """Every output element retains its weight, even across unequal calls."""
    import copy

    class DenseReplay(nn.Module):
        def __init__(self, replay):
            super().__init__()
            self.replay = replay

        def forward(self, inputs):
            return self.replay(inputs)

    class StreamingReplay(AWQReplay):
        def forward(self, inputs):
            raise AssertionError("Scale search must not concatenate replay outputs")

    torch.manual_seed(48)
    module = nn.Linear(8, 64, bias=False)
    features = [
        torch.randn(rows, 5, 8) * magnitude
        for rows, magnitude in [(1, 0.2), (3, 4.0), (2, 1.0)]
    ]
    calls = [AWQCall.capture((feature,), {}) for feature in features]
    dense = DenseReplay(AWQReplay(copy.deepcopy(module), calls))
    streaming = StreamingReplay(copy.deepcopy(module), calls)
    original = module.weight.detach().clone()
    inputs = torch.cat(features)
    options = dict(
        group_size=4,
        zero_point=False,
        n_grid=20,
        linear_schemes=[(bits, 4, False)],
        scale_mode=scale_mode,
        max_chunk_memory=256,
    )
    expected = search_awq_scale(dense, [dense.replay.module], inputs, **options)
    actual = search_awq_scale(streaming, [streaming.module], inputs, **options)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(streaming.module.weight, original, rtol=0, atol=0)


def test_streamed_scale_search_releases_each_device_output_and_restores_on_failure():
    import weakref

    class WatchedLinear(nn.Linear):
        calls = 0

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.outputs = []

        def forward(self, inputs):
            # zip may retain its previous result tuple until the next yield;
            # live device outputs must remain bounded independently of calls.
            assert sum(ref() is not None for ref in self.outputs) <= 1
            self.calls += 1
            if self.calls == 5:
                raise RuntimeError("failure during candidate replay")
            result = super().forward(inputs)
            self.outputs.append(weakref.ref(result))
            return result

    module = WatchedLinear(8, 128, bias=False)
    features = [torch.randn(1, 4, 8) for _ in range(3)]
    replay = AWQReplay(module, [AWQCall.capture((x,), {}) for x in features])
    original = module.weight.detach().clone()
    with pytest.raises(RuntimeError, match="candidate replay"):
        search_awq_scale(replay, [module], torch.cat(features), group_size=4, n_grid=2)
    torch.testing.assert_close(module.weight, original, rtol=0, atol=0)
