import copy
import json

import pytest
import torch
from safetensors.torch import save_file

from flagos_compressor.packing.autogptq import pack_autogptq
from flagos_compressor_runtime.contract import (
    Scheme,
    inspect_checkpoint,
    parse_config,
    resolve_scheme,
)
from flagos_compressor_runtime.packing import repack, unpack_columns


def config():
    names = ["model.layers.0.self_attn.q_proj", "model.layers.0.mlp.down_proj"]
    return {
        "model_type": "qwen3_5_text",
        "quantization_config": {
            "provider": "flagos-compressor",
            "quant_method": "gptq",
            "checkpoint_format": "gptq",
            "bits": 4,
            "group_size": 128,
            "sym": True,
            "desc_act": False,
            "modules_in_block_to_quantize": [names],
            "flagos_module_quantization": {
                names[0]: {"bits": 8, "group_size": 128},
                names[1]: {"bits": 4, "group_size": 128},
            },
        },
    }


def packed(bits, k=256, n=64, signed_scales=False, seed=None):
    generator = torch.Generator().manual_seed(bits if seed is None else seed)
    codes = torch.randint(
        -(1 << (bits - 1)), 1 << (bits - 1), (n, k), generator=generator
    )
    scales = torch.rand(n, k // 128, generator=generator).mul_(0.01).add_(0.01).half()
    if signed_scales:
        scales[::2] *= -1
    g_idx = torch.arange(k, dtype=torch.int32) // 128
    weight = codes.float() * scales[:, g_idx.long()].float()
    value = pack_autogptq(
        weight, scales, torch.full_like(scales, 1 << (bits - 1)), g_idx, bits=bits
    )
    return value, weight


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("signed_scales", [False, True])
def test_lossless_repack_preserves_signed_extremes_and_scales(bits, signed_scales):
    value, expected = packed(bits, signed_scales=signed_scales)
    weight, scales = repack(value.qweight, value.qzeros, value.scales, bits)
    if bits == 4:
        codes = unpack_columns(weight, bits)
        codes = torch.where(codes >= 8, codes - 16, codes)
    else:
        codes = weight.int()
    restored = (codes.float() * scales.repeat_interleave(128, 0).float()).t()
    torch.testing.assert_close(restored, expected, rtol=0, atol=0)
    assert weight.numel() * weight.element_size() == expected.numel() * bits // 8


def artifact(tmp_path):
    cfg = config()
    state = {}
    for name, spec in cfg["quantization_config"]["flagos_module_quantization"].items():
        value, _ = packed(spec["bits"])
        for suffix in ("qweight", "qzeros", "scales", "g_idx"):
            state[name + "." + suffix] = getattr(value, suffix)
    state["model.layers.0.input_layernorm.weight"] = torch.ones(
        256, dtype=torch.bfloat16
    )
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    save_file(state, tmp_path / "model.safetensors")
    return cfg, state


def test_preflight_covers_both_widths_and_counts_same_weight_scope(tmp_path):
    artifact(tmp_path)
    report = inspect_checkpoint(tmp_path)
    assert {m["bits"] for m in report["modules"]} == {4, 8}
    assert report["selected_weight_bf16_bytes"] == 2 * 256 * 64 * 2
    assert report["same_scope_bf16_bytes"] == 2 * 256 * 64 * 2 + 512
    assert report["same_scope_reduction"] > 0.5


@pytest.mark.parametrize("invalid_scale", [False, True])
def test_qparam_validation_reuses_shard_headers_and_closes_readers(
    tmp_path, monkeypatch, invalid_scale
):
    import safetensors

    _, state = artifact(tmp_path)
    if invalid_scale:
        state["model.layers.0.mlp.down_proj.scales"][0, 0] = float("nan")
        save_file(state, tmp_path / "model.safetensors")
    real_open = safetensors.safe_open
    counts = {"opened": 0, "active": 0, "qparams": 0}

    class Reader:
        def __init__(self, *args, **kwargs):
            self.context = real_open(*args, **kwargs)
            counts["opened"] += 1

        def __enter__(self):
            self.reader = self.context.__enter__()
            counts["active"] += 1
            return self

        def __exit__(self, *args):
            counts["active"] -= 1
            return self.context.__exit__(*args)

        def __getattr__(self, name):
            return getattr(self.reader, name)

        def get_tensor(self, name):
            counts["qparams"] += 1
            return self.reader.get_tensor(name)

    monkeypatch.setattr(safetensors, "safe_open", Reader)
    if invalid_scale:
        with pytest.raises(ValueError, match="Zero/nonfinite scale"):
            inspect_checkpoint(tmp_path)
    else:
        assert len(inspect_checkpoint(tmp_path)["modules"]) == 2
        assert counts["qparams"] == 6  # Both widths retain every qparam check.
    assert counts["active"] == 0
    assert counts["opened"] <= 2  # Bound header parsing by shards, not modules.


@pytest.mark.parametrize(
    "defect",
    [
        "missing_scale",
        "permuted_g_idx",
        "asymmetric_zero",
        "nan_scale",
        "zero_scale",
        "duplicate_float",
    ],
)
def test_invalid_checkpoint_cannot_start_runtime(tmp_path, defect):
    _, state = artifact(tmp_path)
    prefix = "model.layers.0.self_attn.q_proj"
    if defect == "missing_scale":
        del state[prefix + ".scales"]
    elif defect == "permuted_g_idx":
        state[prefix + ".g_idx"] = state[prefix + ".g_idx"].flip(0)
    elif defect == "asymmetric_zero":
        state[prefix + ".qzeros"].zero_()
    elif defect == "nan_scale":
        state[prefix + ".scales"][0, 0] = float("nan")
    elif defect == "zero_scale":
        state[prefix + ".scales"][0, 0] = 0
    else:
        state[prefix + ".weight"] = torch.zeros(64, 256)
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError):
        inspect_checkpoint(tmp_path)


def test_signed_autoround_scales_are_valid_and_calibration_coverage_is_required(
    tmp_path,
):
    cfg, state = artifact(tmp_path)
    cfg["quantization_config"]["algorithm"] = "autoround"
    names = cfg["quantization_config"]["modules_in_block_to_quantize"][0]
    for name in names:
        state[name + ".scales"][::2] *= -1
    save_file(state, tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    assert inspect_checkpoint(tmp_path)["calibration"] == {"verified": False}
    report = {
        "state": "completed",
        "effective_method": "autoround",
        "fallback_modules": 0,
        "calibrated_modules": 2,
        "sample_blocks": 8,
        "layers": [
            {
                "name": "model.layers.0",
                "state": "completed",
                "fallbacks": {},
                "input_rows": {n.removeprefix("model.layers.0."): 128 for n in names},
            }
        ],
    }
    path = tmp_path / "calibration_report.json"
    path.write_text(json.dumps(report))
    assert inspect_checkpoint(tmp_path)["calibration"]["verified"]
    report["layers"][0]["input_rows"]["mlp.down_proj"] = 0
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="coverage"):
        inspect_checkpoint(tmp_path)


def test_foreign_and_fallback_artifacts_are_not_accepted():
    cfg = config()["quantization_config"]
    for change in (
        {"provider": "other"},
        {"desc_act": True},
        {"algorithm": "gptq+rtn"},
        {"group_size": 64},
    ):
        modified = copy.deepcopy(cfg)
        modified.update(change)
        with pytest.raises(ValueError):
            parse_config(modified)


def test_fused_mixed_float_or_width_is_rejected_and_shared_expert_is_separate():
    mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    states = {f"attn.{p}": Scheme(8, 128) for p in mapping["qkv_proj"]}
    assert resolve_scheme("attn.qkv_proj", states, mapping) == Scheme(8, 128)
    states["attn.v_proj"] = None
    with pytest.raises(ValueError, match="Fused"):
        resolve_scheme("attn.qkv_proj", states, mapping)
    states = {
        "mlp.experts.0.gate_proj": Scheme(4, 128),
        "mlp.experts.0.up_proj": Scheme(4, 128),
        "mlp.shared_expert.gate_proj": Scheme(8, 128),
    }
    assert resolve_scheme("mlp.experts", states, {}) == Scheme(4, 128)
    states["mlp.experts.0.down_proj"] = Scheme(8, 128)
    with pytest.raises(ValueError, match="routed"):
        resolve_scheme("mlp.experts", states, {})
