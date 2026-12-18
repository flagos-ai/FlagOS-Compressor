import pytest
import torch

from flagos_compressor_runtime.deepseek_names import expand_hf_experts, name_rules


@pytest.mark.parametrize(
    "name,expected",
    [
        ("head.weight", "lm_head.weight"),
        ("lm_head.weight", "lm_head.weight"),
        ("model.layers.0.attn_hc.scale", "model.layers.0.hc_attn_scale"),
        ("model.layers.0.ffn_hc.scale", "model.layers.0.hc_ffn_scale"),
        (
            "model.layers.0.mlp.experts.2.down_proj.qweight",
            "model.layers.0.ffn.experts.2.w2.qweight",
        ),
    ],
)
def test_native_names_keep_head_and_hyperconnection_scales(name, expected):
    for pattern, replacement in name_rules().items():
        name = pattern.sub(replacement, name)
    assert name == expected


def test_fused_experts_expand_without_changing_values():
    gate_up = torch.arange(48).reshape(2, 6, 4)
    down = torch.arange(24).reshape(2, 4, 3)
    prefix = "model.layers.0.mlp.experts"
    result = dict(
        expand_hf_experts(
            [
                (prefix + ".gate_up_proj", gate_up),
                (prefix + ".down_proj", down),
            ]
        )
    )
    for expert in range(2):
        torch.testing.assert_close(
            result[f"{prefix}.{expert}.gate_proj.weight"], gate_up[expert, :3]
        )
        torch.testing.assert_close(
            result[f"{prefix}.{expert}.up_proj.weight"], gate_up[expert, 3:]
        )
        torch.testing.assert_close(
            result[f"{prefix}.{expert}.down_proj.weight"], down[expert]
        )


def test_group_indices_are_checked_before_omission():
    indices = torch.arange(256, dtype=torch.int32) // 128
    weight = torch.ones(32, 256, dtype=torch.int32)
    result = list(
        expand_hf_experts([("module.g_idx", indices), ("module.qweight", weight)])
    )
    assert len(result) == 1 and result[0][0] == "module.qweight"
    assert result[0][1] is weight
    for invalid in (indices.flip(0), indices.long(), indices.reshape(2, 128)):
        with pytest.raises(ValueError, match="group indices"):
            list(expand_hf_experts([("module.g_idx", invalid)]))
