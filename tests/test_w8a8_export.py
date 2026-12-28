import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from flagos_compressor.calibration.runner import quantize_layer_gptq
from flagos_compressor.cli.main import main
from flagos_compressor.core.executor import (
    _set_compressed_tensors_dtype,
    write_compressed_tensors_metadata,
)
from flagos_compressor.core.model_dtype import infer_model_dtype
from flagos_compressor.core.plan import ExecutionPlan, FormatSpec
from flagos_compressor.core.policy import QuantizationPolicy
from flagos_compressor.core.profile import TensorInfo
from flagos_compressor.core.validation import validate_artifact
from flagos_compressor.formats import native_quantized
from flagos_compressor.quantizers.w8a8 import quantize_channel_int8


@pytest.fixture(scope="module")
def llama_source(tmp_path_factory):
    source = tmp_path_factory.mktemp("llama")
    config = LlamaConfig(
        hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, vocab_size=32,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        LlamaForCausalLM(config).save_pretrained(source)
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "sample": 1}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]").save_pretrained(source)
    return source


def _quantize(source, output, method, data, scale_dtype="fp32", *, checkpoint_dir=None):
    example = Path(__file__).parents[1] / "examples" / "recipes" / f"{method}-w8a8.yaml"
    recipe = yaml.safe_load(example.read_text(encoding="utf-8"))
    recipe["calibration"].update(data=data, samples=1, sequence_length=16, seed=7)
    if method == "autoround":
        recipe["autoround"].update(iters=1, batch_size=1)
    recipe_path = output.parent / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    main([
        "quantize", "--input", str(source), "--output", str(output),
        "--recipe", str(recipe_path), "--scale-dtype", scale_dtype,
        "--backend", "cpu", "--device", "cpu", "--strict-backend",
        *(["--calibration-checkpoint-dir", str(checkpoint_dir)] if checkpoint_dir else []),
    ])


@pytest.mark.parametrize("method", ["gptq", "awq", "autoround"])
def test_w8a8_checkpoint_resume_preserves_export(tmp_path, llama_source, method, monkeypatch):
    from flagos_compressor.calibration import runner

    checkpoints = tmp_path / "checkpoints"
    first, resumed = tmp_path / "first", tmp_path / "resumed"
    data = ["private sample"]
    _quantize(llama_source, first, method, data, checkpoint_dir=checkpoints)

    def already_complete(*args, **kwargs):
        pytest.fail("Recovered layers should not be calibrated again")

    monkeypatch.setattr(runner, "quantize_layer_" + method, already_complete)
    _quantize(llama_source, resumed, method, data, checkpoint_dir=checkpoints)
    expected = load_file(first / "model.safetensors")
    actual = load_file(resumed / "model.safetensors")
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert validate_artifact(resumed)["valid"]
    for path in resumed.rglob("*.json"):
        assert data[0] not in path.read_text()


@pytest.mark.parametrize("location", ["source", "output"])
def test_w8a8_recovery_state_stays_outside_export(tmp_path, llama_source, location):
    output = tmp_path / "output"
    parent = llama_source if location == "source" else output
    with pytest.raises(ValueError, match="Keep calibration checkpoints outside"):
        _quantize(llama_source, output, "gptq", ["sample"], checkpoint_dir=parent / "recovery")
    assert not (parent / "recovery").exists()


@pytest.mark.parametrize("method", ["gptq", "awq", "autoround"])
@pytest.mark.parametrize("source_type", ["inline", "file", "dataset"])
def test_w8a8_export_excludes_calibration_data(
    tmp_path, llama_source, monkeypatch, method, source_type
):
    texts = ["private sample alpha", "private sample beta"]
    data = texts
    if source_type == "file":
        path = tmp_path / "private-calibration.txt"
        path.write_text("\n".join(texts), encoding="utf-8")
        data = str(path)
    elif source_type == "dataset":
        data = "private-org/private-dataset"
        dataset = SimpleNamespace(load_dataset=lambda name, split: [{"text": t} for t in texts])
        monkeypatch.setitem(sys.modules, "datasets", dataset)

    output = tmp_path / "output"
    _quantize(llama_source, output, method, data)

    # Neither the sampled text nor the unused one may travel with the model.
    for path in output.rglob("*.json"):
        content = path.read_text(encoding="utf-8")
        for text in texts:
            assert text not in content, path
        if isinstance(data, str):
            assert json.dumps(data) not in content, path
    report = json.loads((output / "quantization_report.json").read_text(encoding="utf-8"))
    assert report["calibration"] == {
        "source_type": source_type, "samples": 1, "sequence_length": 16, "seed": 7,
    }
    assert report["calibration_blocks"] == 1
    validation = validate_artifact(output)
    assert validation["valid"], validation["errors"]


@pytest.mark.parametrize("method", ["gptq", "awq", "autoround"])
@pytest.mark.parametrize("scale_dtype,expected_dtype", [("fp32", "float32"), ("bf16", "bfloat16")])
def test_w8a8_export_summary(tmp_path, llama_source, caplog, method, scale_dtype, expected_dtype):
    output = tmp_path / "output"
    _quantize(llama_source, output, method, ["sample"], scale_dtype)

    report = json.loads((output / "quantization_report.json").read_text())
    weights = load_file(output / "model.safetensors")
    kept = sum(
        tensor.dtype != torch.int8 and not name.endswith(".weight_scale")
        for name, tensor in weights.items()
    )
    assert report["quantized_linears"] == 14
    assert report["fallback_linears"] == 0
    assert "kept" not in report and "output_tensors" not in report
    messages = [
        record.getMessage() for record in caplog.records
        if record.name == "flagos_compressor.cli.quantize"
    ]
    assert messages == [
        "Done.",
        f"Method: {method.upper()}",
        "Strategy: channel",
        f"W8A8 scale dtype: {expected_dtype}",
        "W8A8 Linear modules: 14",
        "Explicit RTN fallback modules: 0",
        f"Kept tensors: {kept}",
        f"Output tensors: {len(weights)}",
        "Calibration blocks: 1",
        "Checkpoint format: compressed-tensors",
        f"Manifest: {output / 'quantization_manifest.json'}",
        f"Report: {output / 'quantization_report.json'}",
    ]


@pytest.mark.parametrize("method", ["gptq", "awq", "autoround"])
def test_w8a8_export_preserves_fp32_model_dtype(tmp_path, llama_source, method):
    output = tmp_path / "output"
    _quantize(llama_source, output, method, ["sample"])
    config = json.loads((output / "config.json").read_text())
    assert config["dtype"] == config["torch_dtype"] == "float32"
    checkpoint = load_file(output / "model.safetensors")
    assert checkpoint["model.embed_tokens.weight"].dtype == torch.float32
    assert checkpoint["model.layers.0.self_attn.q_proj.weight"].dtype == torch.int8


def test_w8a8_export_keeps_fp32_exception_under_bfloat16_default(tmp_path):
    config = LlamaConfig(
        hidden_size=16,
        intermediate_size=33,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=32,
    )
    config.dtype = torch.bfloat16
    model = LlamaForCausalLM(config).bfloat16().eval()
    model.model.layers[0].mlp.special_fp32 = torch.nn.Parameter(
        torch.tensor([1.0003, -0.01003], dtype=torch.float32)
    )
    source = tmp_path / "source"
    output = tmp_path / "output"
    model.save_pretrained(source)
    policy = QuantizationPolicy(
        method="gptq",
        num_bits=8,
        activation_num_bits=8,
        strategy="channel",
        include_names=(r"down_proj\.weight$",),
    )
    result = quantize_layer_gptq(
        "model.layers.0.mlp",
        model.model.layers[0].mlp,
        [((torch.randn(1, 8, 16).bfloat16(),), {})],
        policy,
        device=torch.device("cpu"),
    )
    checkpoint = native_quantized.prepare_w8a8_output(source, output)
    native_quantized.save_w8a8(
        checkpoint, output, model, result, policy, calibration_blocks=1
    )
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    assert config["dtype"] == config["torch_dtype"] == "bfloat16"
    exported = load_file(output / "model.safetensors")
    assert exported["model.layers.0.mlp.special_fp32"].dtype == torch.float32
    assert exported["model.embed_tokens.weight"].dtype == torch.bfloat16


def test_dtype_inference_uses_loaded_config_for_mixed_parameters():
    class Config:
        dtype = torch.bfloat16

        def get_text_config(self, decoder=True):
            return self

    model = torch.nn.Module()
    model.config = Config()
    model.main = torch.nn.Parameter(torch.zeros(8, dtype=torch.bfloat16))
    model.special = torch.nn.Parameter(torch.zeros(2, dtype=torch.float32))
    dtype, path = infer_model_dtype(model)
    assert dtype == torch.bfloat16 and path == ()


def test_dtype_inference_treats_declared_dtype_as_model_default():
    class Config:
        dtype = torch.float32

    model = torch.nn.Module()
    model.config = Config()
    model.main = torch.nn.Parameter(torch.zeros(8, dtype=torch.bfloat16))
    dtype, path = infer_model_dtype(model)
    assert dtype == torch.float32 and path == ()


def test_dtype_inference_falls_back_to_parameters_without_model_fields():
    class Config:
        pass

    model = torch.nn.Module()
    model.config = Config()
    model.main = torch.nn.Parameter(torch.zeros(8, dtype=torch.float16))
    model.special = torch.nn.Parameter(torch.zeros(2, dtype=torch.float32))
    dtype, path = infer_model_dtype(model)
    assert dtype == torch.float16 and path == ()


def test_dtype_inference_rejects_equal_unresolved_parameter_dtypes():
    class Config:
        pass

    model = torch.nn.Module()
    model.config = Config()
    model.fp16 = torch.nn.Parameter(torch.zeros(8, dtype=torch.float16))
    model.fp32 = torch.nn.Parameter(torch.zeros(8, dtype=torch.float32))
    with pytest.raises(ValueError, match=r"float16=8, float32=8"):
        infer_model_dtype(model)


def test_dtype_inference_finds_active_nested_config_without_field_names():
    class NestedConfig:
        dtype = torch.bfloat16

    class RootConfig:
        def __init__(self):
            self.decoder_settings = NestedConfig()

        def get_text_config(self, decoder=True):
            return self.decoder_settings

    model = torch.nn.Module()
    model.config = RootConfig()
    model.main = torch.nn.Parameter(torch.zeros(8, dtype=torch.bfloat16))
    dtype, path = infer_model_dtype(model)
    assert dtype == torch.bfloat16 and path == ("decoder_settings",)


@pytest.mark.parametrize("model_type", ["deepseek_v3", "mimo_v2", "minimax"])
def test_dtype_inference_supports_common_model_config_shapes(model_type):
    class Config:
        def __init__(self):
            self.model_type = model_type
            self.text_config = {"dtype": "float16"}
            self.vision_config = {"dtype": "float32"}

        def get_text_config(self, decoder=True):
            return self.text_config

    model = torch.nn.Module()
    model.config = Config()
    model.main = torch.nn.Parameter(torch.zeros(8, dtype=torch.float16))
    model.special = torch.nn.Parameter(torch.zeros(2, dtype=torch.float32))
    dtype, path = infer_model_dtype(model)
    assert dtype == torch.float16 and path == ("text_config",)


def test_dtype_export_updates_only_active_config_and_legacy_root_fields():
    config = {
        "dtype": "float32",
        "torch_dtype": "float32",
        "decoder_settings": {"dtype": "bfloat16", "other_dtype": "float32"},
        "vision_settings": {"dtype": "float16"},
    }
    _set_compressed_tensors_dtype(config, "bfloat16", ("decoder_settings",))
    assert config["dtype"] == config["torch_dtype"] == "bfloat16"
    assert config["decoder_settings"]["dtype"] == "bfloat16"
    assert config["decoder_settings"]["torch_dtype"] == "bfloat16"
    assert config["decoder_settings"]["other_dtype"] == "float32"
    assert config["vision_settings"]["dtype"] == "float16"


def test_dtype_export_updates_mapping_returned_by_active_config():
    config = {
        "text_config": {"dtype": "float16"},
        "vision_config": {"dtype": "float32"},
    }
    _set_compressed_tensors_dtype(config, "float16", ("text_config",))
    assert config["text_config"]["dtype"] == "float16"
    assert config["text_config"]["torch_dtype"] == "float16"
    assert config["vision_config"] == {"dtype": "float32"}


def test_metadata_export_updates_nested_active_dtype_only(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    (output / "config.json").write_text(
        json.dumps(
            {
                "text_config": {"dtype": "float16"},
                "vision_config": {"dtype": "float32"},
            }
        ),
        encoding="utf-8",
    )
    plan = ExecutionPlan()
    tensor = TensorInfo(
        "model.layers.0.proj.weight", (8, 8), "bfloat16", "", 2
    )
    plan.add_action(
        tensor,
        input_format=FormatSpec("bfloat16"),
        output_format=FormatSpec(
            "compressed_tensors_w8a8_channelwise",
            {"activation_num_bits": 8, "strategy": "channel"},
        ),
    )
    write_compressed_tensors_metadata(
        output,
        plan,
        model_dtype="bfloat16",
        dtype_path=("text_config",),
    )
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    assert config["text_config"]["dtype"] == "bfloat16"
    assert config["text_config"]["torch_dtype"] == "bfloat16"
    assert config["vision_config"] == {"dtype": "float32"}
    assert "dtype" not in config and "torch_dtype" not in config


LAST_PROJECTION = "model.layers.1.mlp.down_proj"


def test_finite_weight_checks_group_by_device():
    from flagos_compressor.calibration.runner import _validate_finite_weights

    if not hasattr(torch, "accelerator") or not torch.accelerator.is_available():
        pytest.skip("requires a second device")
    linears = {
        "first": torch.nn.Linear(2, 2),
        "second": torch.nn.Linear(2, 2, device=torch.accelerator.current_accelerator()),
        "third": torch.nn.Linear(2, 2),
    }
    _validate_finite_weights("block", linears)
    linears["second"].weight.detach()[0, 0] = float("inf")
    with pytest.raises(ValueError, match=r"block\.second\.weight: non-finite weights"):
        _validate_finite_weights("block", linears)


@pytest.mark.parametrize("method", ["gptq", "awq", "autoround"])
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_last_layer_weight_aborts_export(tmp_path, llama_source, method, bad_value):
    source = shutil.copytree(llama_source, tmp_path / "source")
    shard = source / "model.safetensors"
    state = load_file(shard)
    state[LAST_PROJECTION + ".weight"][0, 1] = bad_value
    save_file(state, shard, metadata={"format": "pt"})
    output = tmp_path / "output"
    with pytest.raises(ValueError, match=LAST_PROJECTION + ".weight: non-finite weights"):
        _quantize(source, output, method, ["sample"])
    assert (output / "_INCOMPLETE").is_file()
    assert not validate_artifact(output)["valid"]


def test_gptq_exports_zero_channel_with_unit_scale(tmp_path, llama_source):
    source = shutil.copytree(llama_source, tmp_path / "source")
    shard = source / "model.safetensors"
    state = load_file(shard)
    state[LAST_PROJECTION + ".weight"][0].zero_()
    save_file(state, shard, metadata={"format": "pt"})
    output = tmp_path / "output"
    _quantize(source, output, "gptq", ["sample"])
    assert validate_artifact(output)["valid"]
    exported = load_file(output / "model.safetensors")
    assert not exported[LAST_PROJECTION + ".weight"][0].any()
    assert exported[LAST_PROJECTION + ".weight_scale"][0].item() == 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_channel_int8_rejects_nonfinite_weights_but_preserves_zero_rows(dtype):
    for value in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError, match="non-finite"):
            quantize_channel_int8(torch.tensor([[0.2, value]]), dtype)
    codes, scales = quantize_channel_int8(torch.tensor([[0., 0.], [0.2, -0.4]]), dtype)
    assert not codes[0].any() and scales[0].item() == 1
    assert scales.dtype == dtype and torch.isfinite(scales).all() and (scales > 0).all()


def test_gptq_feedback_error_identifies_projection(tmp_path, llama_source, monkeypatch):
    from flagos_compressor.quantizers import gptq

    def unstable_factor(hessian):
        factor = torch.eye(hessian.shape[0], dtype=hessian.dtype, device=hessian.device)
        factor[0, 0] = torch.finfo(hessian.dtype).tiny
        factor[0, 1] = torch.finfo(hessian.dtype).max
        return factor

    monkeypatch.setattr(gptq, "_inverse_hessian_factor", unstable_factor)
    output = tmp_path / "output"
    error = r"model\.layers\.0\.self_attn\.\w+_proj\.weight: non-finite GPTQ codes"
    with pytest.raises(ValueError, match=error):
        _quantize(llama_source, output, "gptq", ["sample"])
    assert (output / "_INCOMPLETE").is_file()


def test_autoround_rejects_nonfinite_learned_codes(tmp_path, llama_source, monkeypatch):
    from flagos_compressor.calibration import runner

    snapshot = runner._snapshot_autoround_parameters

    def corrupt_rounding(wrappers, *, on_device):
        parameters = snapshot(wrappers, on_device=on_device)
        parameters["mlp.down_proj"][0][0, 0] = float("nan")
        return parameters

    monkeypatch.setattr(runner, "_snapshot_autoround_parameters", corrupt_rounding)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="model.layers.0.mlp.down_proj.weight"):
        _quantize(llama_source, output, "autoround", ["sample"])
    assert (output / "_INCOMPLETE").is_file()


@pytest.mark.parametrize("bad_scale", [float("nan"), float("inf"), 0., -1.])
def test_invalid_scale_aborts_export(tmp_path, llama_source, monkeypatch, bad_scale, caplog):
    save = native_quantized.save_w8a8

    def corrupt_scale(checkpoint, destination, model, quantized, policy, **kwargs):
        quantized[LAST_PROJECTION].packed.weight_scale[0] = bad_scale
        save(checkpoint, destination, model, quantized, policy, **kwargs)

    monkeypatch.setattr(native_quantized, "save_w8a8", corrupt_scale)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match=LAST_PROJECTION + ".weight_scale"):
        _quantize(llama_source, output, "gptq", ["sample"])
    assert "Done." not in caplog.messages
    assert (output / "_INCOMPLETE").is_file()
    assert not validate_artifact(output)["valid"]


@pytest.mark.parametrize("scale_dtype", ["fp32", "bf16"])
def test_validate_detects_corrupt_w8a8_scales(tmp_path, llama_source, scale_dtype):
    output = tmp_path / "output"
    _quantize(llama_source, output, "gptq", ["sample"], scale_dtype)
    assert validate_artifact(output)["valid"]
    shard = output / "model.safetensors"
    key = LAST_PROJECTION + ".weight_scale"
    for bad_scale in (float("nan"), float("inf"), 0., -1.):
        state = load_file(shard)
        state[key][0] = bad_scale
        save_file(state, shard, metadata={"format": "pt"})
        result = validate_artifact(output)
        assert not result["valid"]
        assert any(key in error for error in result["errors"])
