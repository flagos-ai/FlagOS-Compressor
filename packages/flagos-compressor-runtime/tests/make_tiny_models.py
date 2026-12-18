"""Structural integration fixtures, never release-model accuracy evidence."""

import json
from pathlib import Path
import random
import sys

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    PreTrainedTokenizerFast,
    Qwen3_5TextConfig,
    Qwen3_5MoeTextConfig,
    Qwen3_5ForCausalLM,
    Qwen3_5MoeForCausalLM,
)


def main():
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20261125)
    torch.set_num_threads(4)
    tokenizer = Tokenizer(
        models.WordLevel(
            {"[UNK]": 0, **{f"w{i}": i + 1 for i in range(1023)}}, unk_token="[UNK]"
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]")
    for name, config_cls, model_cls in (
        ("dense", Qwen3_5TextConfig, Qwen3_5ForCausalLM),
        ("moe", Qwen3_5MoeTextConfig, Qwen3_5MoeForCausalLM),
    ):
        common = dict(
            vocab_size=1024,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=128,
            max_position_embeddings=256,
            layer_types=["linear_attention", "full_attention"],
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 1000000,
                "partial_rotary_factor": 0.25,
                "mrope_section": [6, 5, 5],
                "mrope_interleaved": True,
            },
        )
        if name == "moe":
            common.update(
                moe_intermediate_size=256,
                shared_expert_intermediate_size=256,
                num_experts=4,
                num_experts_per_tok=2,
            )
        else:
            common["intermediate_size"] = 512
        model = model_cls(config_cls(**common)).to(torch.bfloat16).eval()
        dest = root / name
        model.save_pretrained(dest)
        tokenizer.save_pretrained(dest)
    rng = random.Random(42)
    with (root / "calibration.jsonl").open("w") as stream:
        for _ in range(16):
            stream.write(
                json.dumps(
                    {"text": " ".join(f"w{rng.randrange(1023)}" for _ in range(80))}
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
