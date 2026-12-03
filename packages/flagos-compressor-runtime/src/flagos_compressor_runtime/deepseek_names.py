"""Transformers 5.17 module names to the locked vLLM DeepSeek-V4 loader.

Matches the official Transformers deepseek_v4 conversion mapping and vLLM's
registered projection names, including Transformers' partially reversed save
layout. This changes names only, preserving the tensor values and bit widths.
"""

import re


def name_rules():
    pairs = [
        (r"^head\.weight$", "lm_head.weight"),
        (r"\.self_attn\.compressor\.indexer\.", ".attn.indexer."),
        (r"\.attn\.indexer\.scorer\.weights_proj\.", ".attn.indexer.weights_proj."),
        (r"\.attn\.indexer\.kv_proj\.", ".attn.indexer.compressor.wkv."),
        (r"\.attn\.indexer\.gate_proj\.", ".attn.indexer.compressor.wgate."),
        (r"\.attn\.indexer\.kv_norm\.", ".attn.indexer.compressor.norm."),
        (r"\.attn\.indexer\.position_bias$", ".attn.indexer.compressor.ape"),
        (r"\.attn\.indexer\.q_b_proj\.", ".attn.indexer.wq_b."),
        (r"\.self_attn\.", ".attn."),
        (r"\.attn\.q_a_proj\.", ".attn.wq_a."),
        (r"\.attn\.q_b_proj\.", ".attn.wq_b."),
        (r"\.attn\.q_a_norm\.", ".attn.q_norm."),
        (r"\.attn\.kv_proj\.", ".attn.wkv."),
        (r"\.attn\.o_a_proj\.", ".attn.wo_a."),
        (r"\.attn\.o_b_proj\.", ".attn.wo_b."),
        (r"\.attn\.sinks$", ".attn.attn_sink"),
        (r"\.attn\.norm\.", ".attn.kv_norm."),
        (r"\.attn\.compressor\.kv_proj\.", ".attn.compressor.wkv."),
        (r"\.attn\.compressor\.gate_proj\.", ".attn.compressor.wgate."),
        (r"\.attn\.compressor\.kv_norm\.", ".attn.compressor.norm."),
        (r"\.attn\.compressor\.position_bias$", ".attn.compressor.ape"),
        (r"\.mlp\.", ".ffn."),
        (r"(\.ffn\.experts\.\d+)\.gate_proj\.", r"\1.w1."),
        (r"(\.ffn\.experts\.\d+)\.up_proj\.", r"\1.w3."),
        (r"(\.ffn\.experts\.\d+)\.down_proj\.", r"\1.w2."),
        (r"\.ffn\.shared_experts\.gate_proj\.", ".ffn.shared_experts.w1."),
        (r"\.ffn\.shared_experts\.up_proj\.", ".ffn.shared_experts.w3."),
        (r"\.input_layernorm\.", ".attn_norm."),
        (r"\.post_attention_layernorm\.", ".ffn_norm."),
        (r"\.attn_hc\.(fn|base|scale)$", r".hc_attn_\1"),
        (r"\.ffn_hc\.(fn|base|scale)$", r".hc_ffn_\1"),
        (r"\.hc_head\.hc_(fn|base|scale)$", r".hc_head_\1"),
    ]
    return {re.compile(pattern): replacement for pattern, replacement in pairs}


def expand_hf_experts(weights):
    import torch

    for name, value in weights:
        if name.endswith(".g_idx"):
            # The packed methods use contiguous groups and store no g_idx
            # parameter. Unlike AutoWeightsLoader, DeepSeek's custom loader
            # does not skip these tensors. Reject permutations before skipping.
            expected = (
                torch.arange(value.numel(), dtype=torch.int32, device=value.device)
                // 128
            )
            if (
                value.ndim != 1
                or value.dtype != torch.int32
                or not torch.equal(value, expected)
            ):
                raise ValueError(f"Unsupported DeepSeek group indices: {name}")
            continue
        if name.endswith(".mlp.experts.gate_up_proj"):
            if value.ndim != 3 or value.shape[1] % 2:
                raise ValueError("Invalid fused HF expert gate/up shape")
            prefix = name.removesuffix(".gate_up_proj")
            for expert in range(value.shape[0]):
                gate, up = value[expert].chunk(2, dim=0)
                yield f"{prefix}.{expert}.gate_proj.weight", gate
                yield f"{prefix}.{expert}.up_proj.weight", up
        elif name.endswith(".mlp.experts.down_proj"):
            if value.ndim != 3:
                raise ValueError("Invalid fused HF expert down shape")
            prefix = name.removesuffix(".down_proj")
            for expert in range(value.shape[0]):
                yield f"{prefix}.{expert}.down_proj.weight", value[expert]
        else:
            yield name, value
