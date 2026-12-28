import json
from collections import OrderedDict

import pytest
import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM

from flagos_compressor.calibration.runner import quantize_layer_gptq, quantize_model_sequential
from flagos_compressor.core.policy import GPTQPolicy, QuantizationPolicy
from flagos_compressor.core.validation import validate_artifact
from flagos_compressor.formats.native_quantized import prepare_w8a8_output, save_w8a8
from flagos_compressor.io.hf_checkpoint import HfSafetensorsCheckpoint


def _identity_projection():
    linear = nn.Linear(2, 2, bias=False)
    nn.init.eye_(linear.weight)
    return linear


@pytest.mark.parametrize("true_sequential", [True, False])
def test_gptq_replays_token_quantized_inputs_across_layers(true_sequential):
    first = nn.Sequential(OrderedDict(up_proj=_identity_projection()))
    second = nn.Sequential(OrderedDict(down_proj=_identity_projection()))
    policy = QuantizationPolicy(
        method="gptq", selections=("linear",), num_bits=8, activation_num_bits=8,
        strategy="channel", gptq=GPTQPolicy(true_sequential=true_sequential),
    )
    inputs = torch.tensor([[[127., 0.49], [63.5, 0.49]]])
    captured = []
    with second.register_forward_pre_hook(lambda module, args: captured.append(args[0].clone())):
        results = quantize_model_sequential(
            [("model.layers.0", first), ("model.layers.1", second)],
            [((inputs,), {})], policy, device=torch.device("cpu"),
        )
    assert set(results) == {"model.layers.0.up_proj", "model.layers.1.down_proj"}
    torch.testing.assert_close(captured[0], torch.tensor([[[127., 0.], [63.5, 0.5]]]))
    assert not first[0]._forward_pre_hooks


@pytest.mark.parametrize("true_sequential", [True, False])
def test_gptq_replays_only_completed_groups(true_sequential):
    layer = nn.Sequential(OrderedDict(
        up_proj=_identity_projection(),
        gate_proj=_identity_projection(),
        down_proj=_identity_projection(),
    ))
    # The bias must reach down_proj unchanged, even after up_proj starts using A8.
    layer.up_proj.bias = nn.Parameter(torch.tensor([0., 0.25]))
    policy = QuantizationPolicy(
        method="gptq", selections=("linear",), exclude_names=(r"gate_proj\.weight$",),
        num_bits=8, activation_num_bits=8, strategy="channel",
        gptq=GPTQPolicy(true_sequential=true_sequential),
    )
    inputs = torch.tensor([[[127., 0.49]]])
    captured = []
    with layer.down_proj.register_forward_hook(
        lambda module, args, output: captured.append(args[0].clone())
    ):
        results = quantize_layer_gptq(
            "model.layers.0.mlp", layer, [((inputs,), {})], policy, device=torch.device("cpu"),
        )
    assert "model.layers.0.mlp.gate_proj" not in results
    assert len(captured) == (2 if true_sequential else 1)
    torch.testing.assert_close(captured[0], torch.tensor([[[127., 0.74]]]))
    if true_sequential:
        torch.testing.assert_close(captured[1], torch.tensor([[[127., 0.25]]]))
    assert all(not linear._forward_pre_hooks for linear in layer)


def test_export_calibrated_channel_codes(tmp_path):
    model = LlamaForCausalLM(LlamaConfig(
        hidden_size=16, intermediate_size=33, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, vocab_size=32,
    )).bfloat16()
    source, output = tmp_path / "source", tmp_path / "output"
    model.save_pretrained(source)
    model.lm_head.weight = model.model.embed_tokens.weight
    model.register_buffer("transposed_slice", model.lm_head.weight.detach()[1:4].T)
    mlp = model.model.layers[0].mlp
    policy = QuantizationPolicy(method="gptq", num_bits=8, activation_num_bits=8,
                                strategy="channel", include_names=(r"down_proj\.weight$",))
    result = quantize_layer_gptq(
        "model.layers.0.mlp", mlp, [((torch.randn(1, 8, 16).bfloat16(),), {})],
        policy, device=torch.device("cpu"),
    )
    checkpoint = prepare_w8a8_output(source, output)
    stats = save_w8a8(checkpoint, output, model, result, policy, calibration_blocks=1)
    validation = validate_artifact(output)
    assert validation["valid"], validation["errors"]
    assert validation["int8_tensors"] == 1
    assert stats.kept == len(model.state_dict()) - 1
    assert stats.output_tensors == validation["tensors"]
    checkpoint = HfSafetensorsCheckpoint(output)
    name = "model.layers.0.mlp.down_proj"
    assert torch.equal(checkpoint.load_tensor("lm_head.weight"),
                       checkpoint.load_tensor("model.embed_tokens.weight"))
    assert torch.equal(checkpoint.load_tensor("transposed_slice"), model.transposed_slice)
    codes = checkpoint.load_tensor(name + ".weight")
    scale = checkpoint.load_tensor(name + ".weight_scale")
    packed = result[name].packed
    assert torch.equal(codes, packed.weight)
    assert torch.equal(scale, packed.weight_scale)
    expected_size = sum(
        tensor.numel() * tensor.element_size()
        for shard in checkpoint.shard_files() for tensor in checkpoint.load_shard(shard).values()
    )
    assert checkpoint.index["metadata"]["total_size"] == expected_size
    assert codes.shape == (16, 33) and codes.dtype == torch.int8
    assert torch.equal((codes.float() * scale).bfloat16(), mlp.down_proj.weight)
    assert checkpoint.load_tensor("model.layers.0.mlp.up_proj.weight").dtype == torch.bfloat16
    config = json.loads((output / "config.json").read_text())["quantization_config"]
    group = config["config_groups"]["w8a8_channel_token"]
    assert group["weights"]["strategy"] == "channel" and "group_size" not in group["weights"]
    assert group["input_activations"]["dynamic"]
    assert policy.format == config["quant_method"] == "compressed-tensors"


@pytest.mark.parametrize("override", [{"group_size": 128}, {"strategy": "group"},
                                      {"gptq": GPTQPolicy(symmetric=False)}, {"format": "gptq"}])
def test_channel_w8a8_rejects_incompatible_contracts(override):
    settings = dict(method="gptq", num_bits=8, activation_num_bits=8, strategy="channel")
    with pytest.raises(ValueError):
        QuantizationPolicy(**(settings | override))


def test_channel_rtn_and_coverage_survive_export(tmp_path):
    from test_calibration_reporting import RoutedBlock
    from flagos_compressor.core.policy import CalibrationPolicy
    from safetensors.torch import save_file

    layer = RoutedBlock(only_first=True)
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([layer])
    policy = QuantizationPolicy(
        method="gptq", selections=("linear",), num_bits=8, activation_num_bits=8,
        strategy="channel", calibration=CalibrationPolicy(unobserved_policy="rtn"),
    )
    source, output = tmp_path / "source", tmp_path / "quantized"
    source.mkdir()
    (source / "config.json").write_text("{}")
    (source / "calibration_report.json").write_text("{}")
    save_file(model.state_dict(), source / "model.safetensors")
    checkpoint = prepare_w8a8_output(source, output)
    assert (output / "_INCOMPLETE").is_file()
    assert not (output / "calibration_report.json").exists()
    result = quantize_model_sequential(
        [("layers.0", layer)], [((torch.randn(1, 6, 8),), {})], policy,
        device=torch.device("cpu"), report_path=output / "calibration_report.json",
    )
    stats = save_w8a8(checkpoint, output, model, result, policy, calibration_blocks=1)
    coverage = json.loads((output / "calibration_report.json").read_text())
    assert coverage["effective_method"] == "gptq+rtn" and coverage["fallback_modules"] == 3
    assert stats.quantized_linears == len(result)
    assert stats.fallback_linears == coverage["fallback_modules"]
    checkpoint = HfSafetensorsCheckpoint(output)
    for name, entry in result.items():
        if entry.algorithm == "rtn":
            codes = checkpoint.load_tensor(name + ".weight")
            scales = checkpoint.load_tensor(name + ".weight_scale")
            assert codes.dtype == torch.int8
            assert torch.equal(codes.float() * scales, model.get_submodule(name).weight)
    assert not (output / "_INCOMPLETE").exists()
    with pytest.raises(FileExistsError):
        prepare_w8a8_output(source, output)
