"""Small, offline ERNIE checkpoint with distinct input and intermediate widths."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from flagos_compressor.formats.int4_pack import unpack_uint4b8_int32
from flagos_compressor.quantizers.per_channel import quantize_per_channel_int4


@pytest.fixture
def example(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from ernie55 import quantize

    return quantize


def test_capture_is_bounded_reproducible_and_removes_hooks(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from ernie55.capture import capture_routed_inputs

    class Experts(torch.nn.Module):
        def forward(self, hidden_states, router_logits):
            return hidden_states

    model = torch.nn.Module()
    experts = Experts()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
    model.model.layers[1].ffn = torch.nn.Module()
    model.model.layers[1].ffn.experts = experts
    rows = torch.arange(32, dtype=torch.float32).view(16, 2)
    banks = []
    for i in range(2):
        output = tmp_path / f"capture-{i}"
        with capture_routed_inputs(model, output, capacity=5):
            experts(rows[:8], -rows[:8])
            experts(hidden_states=rows[8:], router_logits=-rows[8:])
        assert not experts._forward_pre_hooks
        path = output / "model.layers.1.ffn.routed_inputs_and_scores.safetensors"
        banks.append(load_file(path)["inputs"])
    assert torch.equal(*banks)
    assert banks[0].shape == (5, 4)
    assert torch.equal(banks[0][:, :2], -banks[0][:, 2:])
    with pytest.raises(ValueError, match="Non-finite"):
        with capture_routed_inputs(model, tmp_path / "failed"):
            experts(rows, rows * torch.nan)
    assert not experts._forward_pre_hooks
    assert not (tmp_path / "failed").exists()


def test_routing_uses_bias_and_excludes_holdout_from_pool_and_batches(example):
    rows = torch.ones(4096, 5)
    rows[3072:, :2] = 100
    rows[:, 2:] = torch.tensor([0.2, 0.8, 0.7])
    pool, groups = example.route_inputs(rows, torch.tensor([1.0, 0.0, 0.0]), 2, 2)
    assert pool.shape == (3072, 2) and torch.all(pool == 1)
    assert [len(g) for g in groups] == [3072, 3072, 0]
    assert torch.equal(groups[0], torch.arange(3072))
    batch = example._batch(pool, groups)
    assert batch.shape == (3, 768, 2)
    assert torch.all(batch[:2] == 1) and torch.all(batch[2] == 0)


def _checkpoint(root, shards):
    index = {}
    for name, tensors in shards.items():
        save_file(tensors, root / name, metadata={"format": "pt"})
        index.update(dict.fromkeys(tensors, name))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index})
    )


@pytest.fixture
def paths(tmp_path):
    source, ref, cal = (tmp_path / name for name in ("bf16", "int4", "cal"))
    for root in (source, ref, cal):
        root.mkdir()
    group = {
        "format": "pack-quantized",
        "targets": [
            r"re:.*model\.layers\.\d+\.block_sparse_moe\.experts\..*$",
            r"re:.*model\.mtp\.\d+\.block_sparse_moe\.experts\..*$",
        ],
        "weights": dict(
            type="int",
            num_bits=4,
            strategy="channel",
            symmetric=True,
            dynamic=False,
            group_size=None,
        ),
        "input_activations": dict(
            type="int", num_bits=8, strategy="token", symmetric=True, dynamic=True
        ),
    }
    config = dict(
        model_type="ernie5_5_moe",
        activation_situ_beta=4,
        activation_situ_linear_beta=25,
        first_k_dense_replace=1,
        num_hidden_layers=2,
        dspark_target_layer_ids=[1],
        moe_latent_size=16,
        moe_intermediate_size=8,
        n_routed_experts=3,
        num_experts_per_tok=1,
        quantization_config={
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "config_groups": {"group_0": group},
        },
    )
    (ref / "config.json").write_text(json.dumps(config))
    (ref / "LICENSE").write_text("template")
    (source / "LICENSE").write_text("source")
    (ref / ".cache").mkdir()
    (ref / ".cache" / "local").write_text("discard")
    rng = torch.Generator().manual_seed(123)
    w13, w2 = {}, {}
    shards = {"dense.safetensors": {"model.layers.0.mlp.w1.weight": torch.eye(8)}}
    for layer in ("layers.1", "mtp.0"):
        prefix = f"model.{layer}.block_sparse_moe"
        state = {
            f"model.{layer}.self_attn.q_proj.weight": torch.eye(8).bfloat16(),
            f"{prefix}.shared_experts.w1.weight": torch.eye(8).bfloat16(),
            f"{prefix}.e_score_correction_bias": torch.tensor([2.0, 0.0, 0.0]),
        }
        for expert in range(3):
            for proj, shape in (("w1", (8, 16)), ("w2", (16, 8)), ("w3", (8, 16))):
                name = f"{prefix}.experts.{expert}.{proj}.weight"
                tensors = w2 if proj == "w2" else w13
                tensors[name] = torch.randn(shape, generator=rng).bfloat16()
                state[name + "_shape"] = torch.tensor(shape)
                state[name + "_scale"] = torch.zeros(shape[0], 1, dtype=torch.bfloat16)
                state[name + "_packed"] = torch.zeros(
                    shape[0], shape[1] // 8, dtype=torch.int32
                )
        shards[f"{layer}.safetensors"] = state
    _checkpoint(source, {"up.safetensors": w13, "down.safetensors": w2})
    _checkpoint(ref, shards)
    bank = torch.randn(40, 19, generator=rng)
    bank[:, 16:] = 0
    save_file(
        {"inputs": bank},
        cal / "model.layers.1.ffn.routed_inputs_and_scores.safetensors",
    )
    return dict(
        bf16=source,
        template=ref,
        calibration=cal,
        output=tmp_path / "out",
        device="cpu",
        batch_size=2,
    )


def test_export_replaces_only_routed_payloads(example, paths):
    ref, out = paths["template"], paths["output"]
    original = {
        p: p.read_bytes()
        for key in ("bf16", "template")
        for p in paths[key].iterdir()
        if p.is_file()
    }
    example.export_checkpoint(**paths)
    assert all(p.read_bytes() == data for p, data in original.items())
    assert not (out / ".cache").exists()
    assert (out / "LICENSE.BF16").read_text() == "source"
    for name in (
        "model.safetensors.index.json",
        "config.json",
        "dense.safetensors",
        "LICENSE",
    ):
        assert (out / name).read_bytes() == (ref / name).read_bytes()

    weights = {
        **load_file(paths["bf16"] / "up.safetensors"),
        **load_file(paths["bf16"] / "down.safetensors"),
    }
    calibrated = 0
    for layer in ("layers.1", "mtp.0"):
        name = f"{layer}.safetensors"
        old = (ref / name).read_bytes()
        end = 8 + int.from_bytes(old[:8], "little")
        assert (out / name).read_bytes()[:end] == old[:end]
        result = load_file(out / name)
        for key, value in load_file(ref / name).items():
            if key.endswith("_packed"):
                weight = key.removesuffix("_packed")
                q, s = unpack_uint4b8_int32(result[key]), result[weight + "_scale"]
                assert q.shape == weights[weight].shape
                assert (s > 0).all() and torch.isfinite(s).all()
                q0, s0 = quantize_per_channel_int4(weights[weight])
                if layer == "mtp.0":
                    assert torch.equal(q, q0) and torch.equal(s, s0)
                else:
                    calibrated += int(not torch.equal(q, q0))
            elif not key.endswith("_scale"):
                assert torch.equal(value, result[key])
    assert calibrated > 0
    with pytest.raises(ValueError, match="new output"):
        example.export_checkpoint(**paths)


def test_export_rejects_groupwise_template(example, paths):
    path = paths["template"] / "config.json"
    config = json.loads(path.read_bytes())
    weights = config["quantization_config"]["config_groups"]["group_0"]["weights"]
    weights.update(strategy="group", group_size=128)
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="per-channel"):
        example.export_checkpoint(**paths)
    assert not paths["output"].exists()


def test_failed_export_does_not_publish_partial_checkpoint(example, paths):
    path = paths["template"] / "mtp.0.safetensors"
    tensors = load_file(path)
    key = next(k for k in tensors if k.endswith("weight_scale"))
    tensors[key] = tensors[key].float()
    save_file(tensors, path)
    with pytest.raises(ValueError, match="Template mismatch"):
        example.export_checkpoint(**paths)
    assert not paths["output"].exists()


def test_missing_calibration_does_not_silently_fall_back(example, paths):
    next(paths["calibration"].glob("*.safetensors")).unlink()
    with pytest.raises(FileNotFoundError, match="inputs_and_scores"):
        example.export_checkpoint(**paths)
    assert not paths["output"].exists()
