"""Create a random structural fixture; not release-model accuracy evidence."""

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    DeepseekV4Config,
    DeepseekV4ForCausalLM,
    PreTrainedTokenizerFast,
)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--source-config", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hash-layers", type=int, choices=range(4), default=0)
    parser.add_argument(
        "--source-layer-layout",
        action="store_true",
        help="Keep the source layer count and compression pattern.",
    )
    parser.add_argument(
        "--tensor-parallel-size", type=int, choices=(1, 2, 4, 8), default=1
    )
    parser.add_argument(
        "--index-heads",
        type=int,
        choices=(32, 64),
        help="CUDA DeepGEMM's replicated sparse indexer requires 32 or 64 heads.",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.manual_seed(20261126)
    torch.set_num_threads(4)
    config = DeepseekV4Config.from_pretrained(args.source_config)
    # Transformers normalizes the checkpoint's compress_ratios into its own
    # layer configuration, so retain the original checkpoint field explicitly.
    source_config, _ = DeepseekV4Config.get_config_dict(args.source_config)
    ratios = (
        source_config["compress_ratios"][: config.num_hidden_layers]
        if args.source_layer_layout
        else [0, 4, 128]
    )
    layer_types = {
        0: "sliding_attention",
        4: "compressed_sparse_attention",
        128: "heavily_compressed_attention",
    }
    if not ratios or any(r not in layer_types for r in ratios):
        raise ValueError("Fixture requires SWA/C4/C128 source layers")
    values = dict(
        vocab_size=128,
        hidden_size=256,
        moe_intermediate_size=128 * args.tensor_parallel_size,
        num_hidden_layers=len(ratios),
        num_attention_heads=8,
        num_key_value_heads=1,
        head_dim=512,
        q_lora_rank=128,
        num_experts_per_tok=2,
        # The stock DeepSeek runtime requires expert count divisible by TP.
        n_routed_experts=max(4, args.tensor_parallel_size),
        n_shared_experts=1,
        num_hash_layers=args.hash_layers,
        max_position_embeddings=4096,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        o_groups=args.tensor_parallel_size,
        o_lora_rank=128,
        index_n_heads=args.index_heads or max(4, args.tensor_parallel_size),
        index_head_dim=128,
        index_topk=512,
        num_nextn_predict_layers=0,
        compress_ratios=ratios,
        layer_types=[layer_types[r] for r in ratios],
        mlp_layer_types=["hash_moe"] * args.hash_layers
        + ["moe"] * (len(ratios) - args.hash_layers),
        dspark_noise_token_id=None,
        use_cache=True,
    )
    for key, value in values.items():
        setattr(config, key, value)
    model = DeepseekV4ForCausalLM(config).to(torch.bfloat16).eval()
    # HF initializes this checkpoint buffer to zero. Use distinct expert IDs
    # and cover every expert, so calibration and inference exercise hashing.
    for index, layer in enumerate(model.model.layers[: args.hash_layers]):
        table = layer.mlp.gate.tid2eid
        table.copy_(
            (
                torch.arange(config.vocab_size)[:, None]
                + torch.arange(config.num_experts_per_tok)[None, :]
                + index
            )
            % config.n_routed_experts
        )
    model.save_pretrained(args.output)
    # vLLM's checkpoint-config adapter derives HF layer types from ratios and
    # hash layers. Preserve the source checkpoint format for both loaders.
    path = args.output / "config.json"
    saved = json.loads(path.read_text())
    for key in ("rope_parameters", "layer_types", "mlp_layer_types"):
        saved.pop(key, None)
    saved["rope_scaling"] = dict(
        beta_fast=32,
        beta_slow=1,
        factor=16,
        original_max_position_embeddings=256,
        type="yarn",
    )
    path.write_text(json.dumps(saved, indent=2) + "\n")
    tokenizer = Tokenizer(
        models.WordLevel(
            {"[UNK]": 0, **{f"w{i}": i + 1 for i in range(127)}},
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]"
    ).save_pretrained(args.output)


if __name__ == "__main__":
    main()
