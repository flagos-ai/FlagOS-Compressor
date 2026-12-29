import importlib.util
import json
from pathlib import Path
import sys

import torch


def test_paired_sensitivity_uses_disjoint_blocks_and_preserves_source(tmp_path, monkeypatch):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen3MoeConfig, Qwen3MoeForCausalLM

    script = Path(__file__).resolve().parents[1] / "scripts" / "measure_sensitivity.py"
    spec = importlib.util.spec_from_file_location("measure_sensitivity", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(123)
    torch.set_num_threads(1)
    config = Qwen3MoeConfig(vocab_size=64, hidden_size=128, intermediate_size=256,
        moe_intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=4, head_dim=32, num_experts=4, num_experts_per_tok=2,
        decoder_sparse_step=1, max_position_embeddings=128, use_cache=False)
    model = Qwen3MoeForCausalLM(config).bfloat16().eval()
    source = tmp_path / "source"
    model.save_pretrained(source)
    originals = {name: value.detach().clone() for name, value in model.state_dict().items()}
    tokenizer = Tokenizer(WordLevel({f"w{i}": i for i in range(64)}, unk_token="w0"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="w0").save_pretrained(source)
    data = tmp_path / "data.jsonl"
    data.write_text("\n".join(json.dumps({"text": " ".join(f"w{(i * 7 + j) % 64}" for j in range(12))}) for i in range(16)))
    output = tmp_path / "sensitivity"
    recipe = Path(__file__).resolve().parents[1] / "profiles" / "w4a16.yaml"
    monkeypatch.setattr(sys, "argv", [str(script), "--input", str(source), "--output", str(output),
        "--recipe", str(recipe), "--method", "gptq", "--backend", "cpu", "--device", "cpu",
        "--calibration-data", str(data), "--calibration-samples", "16", "--calibration-seq-length", "16",
        "--layer-indices", "0,1", "--rows-per-split", "32"])
    module.main()
    result = json.loads((output / "sensitivity.json").read_text())
    assert result["state"] == "completed" and not result["release_pass"]
    assert result["sample_count"] == 12
    assert set(result["block_token_sha256"][::2]).isdisjoint(result["block_token_sha256"][1::2])
    assert {item["group"] for item in result["observations"]} == {"attention", "moe.routed"}
    assert all(item["relative_mse_int8"] < item["relative_mse_int4"] for item in result["observations"])
    assert all(item["calibration_rows"] and item["evaluation_rows"] for item in result["modules"])
    restored = Qwen3MoeForCausalLM.from_pretrained(source)
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(value, originals[name], rtol=0, atol=0, check_dtype=False)
