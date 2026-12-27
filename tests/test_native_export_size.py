"""Native export must count the aliases it actually serializes."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from flagos_compressor.calibration.runner import NativeQuantizedLayer
from flagos_compressor.core.validation import validate_artifact
from flagos_compressor.formats.native_quantized import save_native_quantized_model
from flagos_compressor.packing.autogptq import pack_autogptq
from flagos_compressor.quantizers.gptq import GPTQQuantizer


@pytest.mark.parametrize("max_shard_size", [200, "5GB"])
def test_native_index_counts_cloned_tied_weights(tmp_path, max_shard_size):
    model = nn.Module()
    model.proj = nn.Linear(8, 8, bias=False)
    model.embedding = nn.Embedding(16, 8)
    model.lm_head = nn.Linear(8, 16, bias=False)
    model.lm_head.weight = model.embedding.weight
    quantizer = GPTQQuantizer(model.proj.weight)
    quantizer.add_batch(torch.randn(1, 32, 8))
    result = quantizer.quantize(group_size=8)
    packed = pack_autogptq(
        result.weight, result.scales, result.zeros, result.g_idx, bits=4
    )
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"model_type": "toy"}))
    save_file({"dummy": torch.ones(1)}, source / "model.safetensors")
    output = tmp_path / "output"
    save_native_quantized_model(
        source,
        output,
        model,
        {"proj": NativeQuantizedLayer("gptq", packed)},
        method="gptq",
        bits=4,
        group_size=8,
        max_shard_size=max_shard_size,
    )
    actual = sum(
        t.numel() * t.element_size()
        for path in output.glob("*.safetensors")
        for t in load_file(path).values()
    )
    for path in output.glob("*.index.json"):
        assert json.loads(path.read_text())["metadata"]["total_size"] == actual
    validation = validate_artifact(output)
    assert validation["valid"], validation["errors"]
