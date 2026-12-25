import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from flagos_compressor.cli.main import main
from flagos_compressor.core.validation import validate_artifact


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

    example = Path(__file__).parents[1] / "examples" / "recipes" / f"{method}-w8a8.yaml"
    recipe = yaml.safe_load(example.read_text(encoding="utf-8"))
    recipe["calibration"].update(data=data, samples=1, sequence_length=16, seed=7)
    if method == "autoround":
        recipe["autoround"].update(iters=1, batch_size=1)
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    output = tmp_path / "output"
    main([
        "quantize", "--input", str(llama_source), "--output", str(output),
        "--recipe", str(recipe_path), "--backend", "cpu", "--device", "cpu", "--strict-backend",
    ])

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
