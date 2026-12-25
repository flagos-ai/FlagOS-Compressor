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

from flagos_compressor.cli.main import main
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


def _quantize(source, output, method, data, scale_dtype="fp32"):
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
    ])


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

    def corrupt_rounding(wrappers):
        parameters = snapshot(wrappers)
        parameters["mlp.down_proj"][0][0, 0] = float("nan")
        return parameters

    monkeypatch.setattr(runner, "_snapshot_autoround_parameters", corrupt_rounding)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="model.layers.0.mlp.down_proj.weight"):
        _quantize(llama_source, output, "autoround", ["sample"])
    assert (output / "_INCOMPLETE").is_file()


@pytest.mark.parametrize("bad_scale", [float("nan"), float("inf"), 0., -1.])
def test_invalid_scale_aborts_export(tmp_path, llama_source, monkeypatch, bad_scale):
    save = native_quantized.save_w8a8

    def corrupt_scale(checkpoint, destination, model, quantized, policy, **kwargs):
        quantized[LAST_PROJECTION].packed.weight_scale[0] = bad_scale
        save(checkpoint, destination, model, quantized, policy, **kwargs)

    monkeypatch.setattr(native_quantized, "save_w8a8", corrupt_scale)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match=LAST_PROJECTION + ".weight_scale"):
        _quantize(llama_source, output, "gptq", ["sample"])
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
