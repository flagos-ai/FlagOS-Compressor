"""Exercise layer replay on a tiny V4.1 backbone with two Engram tables."""

from contextlib import ExitStack
import json

import pytest
import torch

from flagos_compressor.calibration.deepseek_v41 import preserve_norm_activation_dtype
from flagos_compressor.calibration.modeling import (
    capture_first_layer_inputs,
    decoder_layers,
    forward_layer_samples,
)
from flagos_compressor.calibration.moe import linearize_fused_experts
from flagos_compressor.calibration.parallel import CalibrationExecution
from flagos_compressor.calibration.runner import quantize_model_sequential
from flagos_compressor.core.policy import (
    AWQPolicy,
    AutoRoundPolicy,
    CalibrationPolicy,
    QuantizationPolicy,
)

CPU = torch.device("cpu")


@pytest.fixture()
def tiny_v41():
    modeling = pytest.importorskip(
        "transformers.models.deepseek_v41.modeling_deepseek_v41"
    )
    torch.manual_seed(42)
    config = modeling.DeepseekV41TextConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=5,
        compress_ratios=[0, 2, 2, 1, 1],
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        qk_rope_head_dim=8,
        q_lora_rank=32,
        o_groups=2,
        o_lora_rank=16,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        sliding_window=8,
        hc_mult=2,
        hc_sinkhorn_iters=3,
        index_n_heads=2,
        index_head_dim=32,
        index_topk=64,
        candidate_topk_blocks=8,
        candidate_block_size=64,
        max_position_embeddings=128,
        num_nextn_predict_layers=0,
        engram_layer_ids=[1, 3],
        engram_num_embeddings=[128, 128],
        engram_vocab_size=32,
        engram_n_heads=1,
        engram_head_dim=32,
        engram_max_ngram_size=2,
        engram_compressed_vocab_size=128,
        dspark_noise_token_id=127,
        use_cache=False,
    )
    model = modeling.DeepseekV41ForCausalLM(config).eval().float()
    # Use an identity token map instead of loading a checkpoint tokenizer.
    model.model.engram_hash_state.token_map = torch.arange(config.vocab_size)
    model.model.engram_hash_state.pad_id = config.engram_pad_id
    linearize_fused_experts(model)
    batches = [
        {
            "input_ids": torch.randint(1, 128, (1, 12)),
            "attention_mask": torch.tensor([[0] * pad + [1] * (12 - pad)]),
        }
        for pad in (0, 2)
    ]
    return model, batches


@torch.no_grad()
def test_v41_replay_matches_whole_model_for_each_sample_and_layer(tiny_v41):
    model, batches = tiny_v41
    layers = decoder_layers(model)
    assert [layer for _, layer in layers] == list(model.model.layers)
    expected = {name: [] for name, _ in layers}
    with ExitStack() as stack:
        for name, layer in layers:
            stack.enter_context(
                layer.register_forward_hook(
                    lambda _m, _args, out, name=name: expected[name].append(out)
                )
            )
        for batch in batches:
            model(**batch, use_cache=False)

    samples = capture_first_layer_inputs(model, layers[0][1], batches, device=CPU)
    for name, layer in layers:
        # Repeated observer forwards must leave the captured state intact.
        forward_layer_samples(layer, samples, device=CPU)
        samples = forward_layer_samples(layer, samples, device=CPU)
        for (args, _), reference in zip(samples, expected[name], strict=True):
            torch.testing.assert_close(args[:2], reference, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("method", "parallel"),
    [
        ("gptq", False),
        ("awq", False),
        ("autoround", False),
        ("awq", True),
        ("autoround", True),
    ],
)
def test_v41_all_experts_reaches_cold_projections_across_layers(
    tiny_v41, method, parallel, tmp_path
):
    model, batches = tiny_v41
    layers = decoder_layers(model)
    for _, layer in layers:
        # Leave two of four experts unused in every layer.
        layer.mlp.gate.e_score_correction_bias.copy_(
            torch.tensor([100, 100, -100, -100])
        )
    samples = capture_first_layer_inputs(model, layers[0][1], batches, device=CPU)
    policy = QuantizationPolicy(
        selections=("moe.routed",),
        method=method,
        num_bits=4,
        group_size=8,
        calibration=CalibrationPolicy(calibrate_all_experts=True),
        awq=AWQPolicy(n_grid=2),
        autoround=AutoRoundPolicy(iters=2, batch_size=1),
    )
    path = tmp_path / "coverage.json"
    with ExitStack() as stack:
        execution = None
        if parallel:
            execution = CalibrationExecution(
                ("cpu:0", "cpu:1"), batch_size=2, expert_chunk_size=2
            )
            stack.callback(execution.close)
        results = quantize_model_sequential(
            layers, samples, policy, device=CPU, report_path=path, execution=execution
        )
        assert torch.isfinite(model(**batches[0], use_cache=False).logits).all()
    assert len(results) == 5 * 4 * 3
    report = json.loads(path.read_text())
    assert report["fallback_modules"] == 0
    for record in report["layers"]:
        assert set(record["input_rows"].values()) == {24}
        assert sorted(record["routed_rows"].values()) == [0] * 6 + [24] * 6


def test_v41_fp32_norm_preserves_bf16_activations_and_gradients(tiny_v41):
    model, _ = tiny_v41
    norm = model.model.layers[0].input_layernorm
    hidden = torch.randn(1, 3, 64, dtype=torch.bfloat16, requires_grad=True)
    expected = norm(hidden).detach().bfloat16()
    preserve_norm_activation_dtype(model)
    output = norm(hidden_states=hidden)
    assert norm.weight.dtype == torch.float32
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    output.sum().backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
