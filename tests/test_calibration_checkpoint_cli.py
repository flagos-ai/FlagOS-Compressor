"""Checkpoint identity and CLI recovery with recipe-owned calibration data."""

import json
import os
from dataclasses import replace

import pytest
import torch
import yaml
from safetensors.torch import load_file

from flagos_compressor.calibration.checkpoint import calibration_identity
from flagos_compressor.cli.main import build_parser
from flagos_compressor.cli.quantize import run
from flagos_compressor.core.policy import CalibrationPolicy, QuantizationPolicy
from flagos_compressor.core.validation import validate_artifact


@pytest.fixture
def source_model(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    torch.manual_seed(172)
    source = tmp_path / "source"
    model = LlamaForCausalLM(
        LlamaConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            vocab_size=8,
            max_position_embeddings=32,
            use_cache=False,
        )
    )
    model.save_pretrained(source)
    tokenizer = Tokenizer(
        WordLevel(
            vocab={
                word: i
                for i, word in enumerate(["[UNK]", "a", "b", "c", "d", "e", "f", "g"])
            },
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]"
    ).save_pretrained(source)
    return source


@pytest.mark.parametrize(
    "method,bits,activation_bits",
    [
        ("awq", 4, 16),
        ("autoround", 4, 16),
        ("autoround", 4, 8),
        ("autoround", 8, 16),
        ("autoround", 8, 8),
    ],
)
@pytest.mark.parametrize("local_file", [False, True])
def test_recipe_data_checkpoint_resume_preserves_export(
    source_model, tmp_path, monkeypatch, method, bits, activation_bits, local_file
):
    from flagos_compressor.calibration import runner

    texts = ["a b c d", "b c d e", "c d e f", "d e f g"]
    data = texts
    if local_file:
        corpus = tmp_path / "calibration.json"
        corpus.write_text(json.dumps(texts))
        data = str(corpus)
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        yaml.safe_dump(
            {
                "version": 2,
                "method": method,
                "format": "gptq",
                "bits": bits,
                "activation_bits": activation_bits,
                "group_size": 8,
                "calibration": {"data": data, "samples": 4, "sequence_length": 4},
                "autoround": {"iters": 2, "batch_size": 2},
                "awq": {"n_grid": 2, "zero_point": False},
            }
        )
    )
    output = tmp_path / "output"
    checkpoints = tmp_path / "checkpoints"
    args = build_parser().parse_args(
        [
            "quantize",
            "--input",
            str(source_model),
            "--output",
            str(output),
            "--recipe",
            str(recipe),
            "--select-name",
            r"self_attn\.[qkv]_proj\.weight$",
            "--calibration-devices",
            "cpu",
            "--calibration-microbatch-size",
            "2",
            "--calibration-checkpoint-dir",
            str(checkpoints),
        ]
    )
    assert args.calibration_data is None
    run(args)
    first = {
        name: value
        for path in output.glob("*.safetensors")
        for name, value in load_file(path).items()
    }
    assert first
    assert len(json.loads((checkpoints / "latest.json").read_text())["layers"]) == 2

    def already_complete(*args, **kwargs):
        raise AssertionError("Completed layers must not be calibrated again")

    monkeypatch.setattr(runner, "quantize_layer_" + method, already_complete)
    run(args)
    second = {
        name: value
        for path in output.glob("*.safetensors")
        for name, value in load_file(path).items()
    }
    assert first.keys() == second.keys()
    for name in first:
        torch.testing.assert_close(first[name], second[name], rtol=0, atol=0)
    validation = validate_artifact(output)
    assert validation["valid"], validation["errors"]
    config_path = output / "config.json"
    config = json.loads(config_path.read_text())
    quant = config["quantization_config"]
    assert quant["bits"] == bits and quant.get("act_bits", 16) == activation_bits
    if method == "autoround":
        plan = json.loads((output / "calibration_plan.json").read_text())
        schemes = {
            (m["bits"], m["activation_bits"]) for m in plan["selected_modules"].values()
        }
        assert schemes == {(bits, activation_bits)}
        report = json.loads((output / "calibration_report.json").read_text())
        assert report["activation_bits"] == activation_bits
    if activation_bits == 8:
        assert quant["act_dynamic"] is True
        assert quant["act_sym"] is True and quant["act_group_size"] == -1
        quant["act_dynamic"] = False
        config_path.write_text(json.dumps(config))
        assert not validate_artifact(output)["valid"]


def test_identity_uses_content_and_actual_batches_not_file_timestamps(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text("{}")
    weight = source / "model.safetensors"
    weight.write_bytes(b"original")
    policy = QuantizationPolicy(
        method="autoround", calibration=CalibrationPolicy(data=("inline text",))
    )
    batches = [{"input_ids": torch.tensor([[1, 2]])}]
    original = calibration_identity(source, policy, batches)
    stamp = weight.stat()
    os.utime(weight, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1000000))
    assert calibration_identity(source, policy, batches) == original
    weight.write_bytes(b"modified")
    os.utime(weight, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert calibration_identity(source, policy, batches) != original
    weight.write_bytes(b"original")
    assert (
        calibration_identity(source, policy, [{"input_ids": torch.tensor([[1, 3]])}])
        != original
    )
    assert (
        calibration_identity(source, replace(policy, num_bits=8), batches) != original
    )


def test_identity_excludes_nested_outputs_and_checkpoints(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    output, checkpoints = tmp_path / "output", tmp_path / "checkpoints"
    policy = QuantizationPolicy(method="awq")
    original = calibration_identity(
        tmp_path, policy, [], excluded_paths=(output, checkpoints)
    )
    for directory in (output, checkpoints):
        directory.mkdir()
        (directory / "generated.json").write_text("{}")
    assert (
        calibration_identity(tmp_path, policy, [], excluded_paths=(output, checkpoints))
        == original
    )


def test_execution_pool_closes_when_model_loading_fails(
    source_model, tmp_path, monkeypatch
):
    from flagos_compressor.calibration import modeling, parallel

    closed = []
    original = parallel.CalibrationExecution.close

    def close(execution):
        closed.append(True)
        original(execution)

    def fail(*args, **kwargs):
        raise RuntimeError("simulated model load failure")

    monkeypatch.setattr(parallel.CalibrationExecution, "close", close)
    monkeypatch.setattr(modeling, "load_transformers_model", fail)
    args = build_parser().parse_args(
        [
            "quantize",
            "--input",
            str(source_model),
            "--output",
            str(tmp_path / "output"),
            "--select",
            "linear",
            "--method",
            "awq",
            "--calibration-devices",
            "cpu",
        ]
    )
    with pytest.raises(RuntimeError, match="simulated model load failure"):
        run(args)
    assert closed == [True]
