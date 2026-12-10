import json

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from flagos_compressor.calibration.runner import quantize_layer_gptq
from flagos_compressor.core.policy import GPTQPolicy, QuantizationPolicy
from flagos_compressor.core.validation import validate_artifact
from flagos_compressor.formats.native_quantized import prepare_gptq_w8a8_output, save_gptq_w8a8
from flagos_compressor.io.hf_checkpoint import HfSafetensorsCheckpoint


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
    checkpoint = prepare_gptq_w8a8_output(source, output)
    save_gptq_w8a8(checkpoint, output, model, result, policy, calibration_blocks=1)
    validation = validate_artifact(output)
    assert validation["valid"], validation["errors"]
    assert validation["int8_tensors"] == 1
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
    from flagos_compressor.calibration.runner import quantize_model_sequential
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
    checkpoint = prepare_gptq_w8a8_output(source, output)
    assert (output / "_INCOMPLETE").is_file()
    assert not (output / "calibration_report.json").exists()
    result = quantize_model_sequential(
        [("layers.0", layer)], [((torch.randn(1, 6, 8),), {})], policy,
        device=torch.device("cpu"), report_path=output / "calibration_report.json",
    )
    save_gptq_w8a8(checkpoint, output, model, result, policy, calibration_blocks=1)
    coverage = json.loads((output / "calibration_report.json").read_text())
    assert coverage["effective_method"] == "gptq+rtn" and coverage["fallback_modules"] == 3
    checkpoint = HfSafetensorsCheckpoint(output)
    for name, entry in result.items():
        if entry.algorithm == "rtn":
            codes = checkpoint.load_tensor(name + ".weight")
            scales = checkpoint.load_tensor(name + ".weight_scale")
            assert codes.dtype == torch.int8
            assert torch.equal(codes.float() * scales, model.get_submodule(name).weight)
    assert not (output / "_INCOMPLETE").exists()
    with pytest.raises(FileExistsError):
        prepare_gptq_w8a8_output(source, output)
