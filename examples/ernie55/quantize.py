"""Rebuild ERNIE 5.5 Flash routed experts using a local INT4 template.

From a checkout with FlagOS-Compressor installed, run

    python examples/ernie55/quantize.py \\
        --bf16 ERNIE-5.5-Flash-Preview-BF16 \\
        --template ERNIE-5.5-Flash-Preview-INT4 \\
        --calibration calibration --output ernie55-per-channel \\
        --device cuda --batch-size 4

Use local snapshots of baidu/ERNIE-5.5-Flash-Preview-BF16 and
baidu-aicapx/ERNIE-5.5-Flash-Preview-INT4. The latter supplies the
compressed-tensors layout, router bias, and all non-routed tensors.
Choose a new output directory with space for one full INT4 checkpoint.

See capture.py for collecting prefill inputs. Each MoE decoder layer i reads
model.layers.{i}.ffn.routed_inputs_and_scores.safetensors with an 'inputs'
tensor of up to 32,768 rows. Each row concatenates 2,048 latent features and
512 native router scores before bias correction. Six of every eight 512-row
blocks form the calibration pool. Each expert uses up to 768 routed rows.

The exported weights have one BF16 scale per output channel. The template
specifies symmetric, dynamic per-token INT8 at inference. MTP uses weight-only
fitting with that same inference configuration.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from flagos_compressor.formats.compressed_tensors import compressed_tensor_names
from flagos_compressor.formats.int4_pack import pack_uint4b8_int32
from flagos_compressor.io.hf_checkpoint import HfSafetensorsCheckpoint
from flagos_compressor.quantizers.per_channel import quantize_per_channel_int4


def _bank_path(calibration: Path, block: str) -> Path:
    layer = block.removesuffix(".block_sparse_moe")
    return calibration / f"{layer}.ffn.routed_inputs_and_scores.safetensors"


def _situ(x: torch.Tensor, w13: torch.Tensor) -> torch.Tensor:
    gate, up = torch.bmm(x, w13.transpose(1, 2)).float().chunk(2, dim=-1)
    gate = 4 * torch.tanh(gate / 4) * torch.sigmoid(gate)
    return (gate * (25 * torch.tanh(up / 25))).bfloat16()


def route_inputs(bank: torch.Tensor, bias: torch.Tensor, width: int, top_k: int):
    """Select fit folds before routing. The final two folds are reserved."""
    experts = bias.numel()
    if (
        bank.ndim != 2
        or bank.shape[1] != width + experts
        or not 0 < bank.shape[0] <= 32768
        or not bank.is_floating_point()
        or not torch.isfinite(bank).all()
    ):
        raise ValueError("Expected finite [tokens, latent width + experts] inputs")
    if (
        bias.shape != (experts,)
        or not torch.isfinite(bias).all()
        or not 0 < top_k <= experts
    ):
        raise ValueError("Invalid router bias or top-k")
    fit = bank[torch.arange(len(bank), device=bank.device) // 512 % 8 < 6]
    pool = fit[:, :width].bfloat16().contiguous()
    scores = fit[:, width:].float() + bias.float()
    ids = torch.topk(scores, top_k, sorted=False).indices.flatten().cpu()
    rows = torch.argsort(ids, stable=True) // top_k
    groups = rows.split(torch.bincount(ids, minlength=experts).tolist())
    return pool, groups


def _batch(pool: torch.Tensor, groups: tuple[torch.Tensor, ...]) -> torch.Tensor:
    # Subsample in capture order and pad cold experts with zero rows.
    indices = [
        rows[torch.linspace(0, len(rows) - 1, 768).round().long()]
        if len(rows) > 768
        else rows
        for rows in groups
    ]
    length = max(16, ((max(map(len, indices)) + 15) // 16) * 16)
    padded = torch.full((len(groups), length), -1, dtype=torch.long)
    for row, ids in zip(padded, indices):
        row[: len(ids)] = ids
    padded = padded.to(pool.device)
    return torch.where((padded >= 0).unsqueeze(-1), pool[padded.clamp_min(0)], 0)


def quantize_experts(
    w13: torch.Tensor,
    w2: torch.Tensor,
    pool: torch.Tensor | None = None,
    groups: tuple[torch.Tensor, ...] | None = None,
    gram: torch.Tensor | None = None,
):
    """Return (codes, scales) for fused W1/W3 and W2, respectively."""
    if pool is None:
        # MTP has no decoder calibration rows.
        return quantize_per_channel_int4(w13), quantize_per_channel_int4(w2)
    if groups is None or gram is None:
        raise ValueError("Expected routed rows and a shared Gram matrix")
    x = _batch(pool, groups)
    up = quantize_per_channel_int4(
        w13,
        x,
        shared_gram=gram,
        local_weight=0.01,
        damping=0.01,
        sweeps=6,
        block_size=2,
    )
    # SiTU makes the prior for W2 expert-specific even with a shared input pool.
    z = _situ(pool.expand(len(w13), -1, -1).contiguous(), w13).float()
    down_gram = (z.transpose(1, 2) @ z) / len(pool)
    del z
    down = quantize_per_channel_int4(
        w2,
        _situ(x, w13),
        shared_gram=down_gram,
        local_weight=0.12,
        damping=0.35,
        sweeps=5,
        block_size=4,
    )
    return up, down


def _check_config(config: dict) -> None:
    scheme = config["quantization_config"]
    (group,) = scheme["config_groups"].values()
    w, a = group["weights"], group["input_activations"]
    targets = {
        r"re:.*model\.layers\.\d+\.block_sparse_moe\.experts\..*$",
        r"re:.*model\.mtp\.\d+\.block_sparse_moe\.experts\..*$",
    }
    if (
        config["model_type"] != "ernie5_5_moe"
        or (config["activation_situ_beta"], config["activation_situ_linear_beta"])
        != (4, 25)
        or scheme["quant_method"] != "compressed-tensors"
        or scheme["format"] != "pack-quantized"
        or group["format"] != "pack-quantized"
        or set(group["targets"]) != targets
        or group.get("output_activations") is not None
        or (
            w["type"],
            w["num_bits"],
            w["strategy"],
            w["symmetric"],
            w["dynamic"],
            w["group_size"],
        )
        != ("int", 4, "channel", True, False, None)
        or (a["type"], a["num_bits"], a["strategy"], a["symmetric"], a["dynamic"])
        != ("int", 8, "token", True, True)
    ):
        raise ValueError("Expected an ERNIE 5.5 per-channel W4A8 template")


def _blocks(
    source: HfSafetensorsCheckpoint, template: HfSafetensorsCheckpoint, config: dict
) -> dict[str, list[str]]:
    """Require complete W1/W2/W3 triples and one template shard per block."""
    blocks = {}
    expected = set()
    prefixes = [
        f"model.layers.{i}"
        for i in range(config["first_k_dense_replace"], config["num_hidden_layers"])
    ]
    prefixes.extend(
        f"model.mtp.{i}" for i in range(len(config["dspark_target_layer_ids"]))
    )
    for base in prefixes:
        block = base + ".block_sparse_moe"
        files = set()
        if base.startswith("model.layers."):
            files.add(template.weight_map[block + ".e_score_correction_bias"])
        for expert in range(config["n_routed_experts"]):
            for proj in ("w1", "w2", "w3"):
                key = f"{block}.experts.{expert}.{proj}.weight"
                if key not in source.weight_map:
                    raise ValueError(f"Missing BF16 weight {key}")
                names = compressed_tensor_names(key)
                for name in (names.weight, names.scale, names.shape):
                    if name not in template.weight_map:
                        raise ValueError(f"Missing template tensor {name}")
                    files.add(template.weight_map[name])
                    expected.add(name)
        if len(files) != 1:
            raise ValueError(f"Expected a single template shard for {block}")
        blocks.setdefault(files.pop(), []).append(block)
    actual = {
        k
        for k in template.weight_map
        if ".experts." in k or k.endswith(".weight_packed")
    }
    if actual != expected:
        raise ValueError("Template has unexpected or missing quantized tensors")
    return blocks


def _write_tensor(file, header, start, name, value):
    spec = header[name]
    lo, hi = spec["data_offsets"]
    if (
        spec["dtype"] != {torch.int32: "I32", torch.bfloat16: "BF16"}[value.dtype]
        or spec["shape"] != list(value.shape)
        or hi - lo != value.numel() * value.element_size()
    ):
        raise ValueError(f"Template mismatch for {name}")
    file.seek(start + lo)
    file.write(value.contiguous().view(torch.uint8).numpy().tobytes())


def _write_projections(reference, write, keys, projections, result):
    codes, scales = result
    packed = (
        pack_uint4b8_int32(codes.flatten(0, 1)).view(len(keys), codes.size(1), -1).cpu()
    )
    count = len(projections)
    for proj, values, scale in zip(
        projections, packed.chunk(count, 1), scales.cpu().chunk(count, 1), strict=True
    ):
        for key, v, s in zip(keys, values, scale, strict=True):
            names = compressed_tensor_names(f"{key}.{proj}.weight")
            shape = reference.get_tensor(names.shape)
            if shape.dtype != torch.int64 or shape.tolist() != [
                len(v),
                codes.shape[-1],
            ]:
                raise ValueError(f"Wrong logical shape for {key}.{proj}")
            write(names.weight, v)
            write(names.scale, s)


@torch.no_grad()
def _rebuild_block(
    source, reference, block, config, calibration, batch_size, device, write
):
    width = config["moe_latent_size"]
    hidden = config["moe_intermediate_size"]
    count = config["n_routed_experts"]
    pool = groups = gram = None
    if block.startswith("model.layers."):
        bank = load_file(_bank_path(calibration, block))["inputs"]
        bias = reference.get_tensor(block + ".e_score_correction_bias")
        if bias.shape != (count,):
            raise ValueError(f"Wrong router width in {block}")
        pool, groups = route_inputs(
            bank.to(device), bias.to(device), width, config["num_experts_per_tok"]
        )
        x = pool.float()
        gram = x.T @ x / len(pool)
        del x, bank

    with ExitStack() as stack:
        handles = {}

        def read(name, shape):
            shard = source.weight_map[name]
            if shard not in handles:
                handles[shard] = stack.enter_context(
                    safe_open(source.model_path / shard, framework="pt")
                )
            w = handles[shard].get_tensor(name)
            if w.dtype != torch.bfloat16 or w.shape != shape:
                raise ValueError(f"Expected BF16 {shape} for {name}")
            return w

        for start in range(0, count, batch_size):
            end = min(count, start + batch_size)
            keys = [f"{block}.experts.{i}" for i in range(start, end)]
            w13 = torch.stack(
                [
                    torch.cat(
                        [read(f"{k}.{p}.weight", (hidden, width)) for p in ("w1", "w3")]
                    )
                    for k in keys
                ]
            ).to(device)
            w2 = torch.stack(
                [read(f"{k}.w2.weight", (width, hidden)) for k in keys]
            ).to(device)
            batch = None if groups is None else groups[start:end]
            up, down = quantize_experts(w13, w2, pool, batch, gram)
            _write_projections(reference, write, keys, ("w1", "w3"), up)
            _write_projections(reference, write, keys, ("w2",), down)


def export_checkpoint(
    *,
    bf16: Path,
    template: Path,
    calibration: Path,
    output: Path,
    device: str,
    batch_size: int = 4,
):
    """Copy the reference layout, replacing only expert codes and scales."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if output.exists() or any(
        p.resolve() in output.resolve().parents for p in (bf16, template, calibration)
    ):
        raise ValueError("Use a new output directory outside the input trees")
    config = json.loads((template / "config.json").read_bytes())
    _check_config(config)
    source = HfSafetensorsCheckpoint(bf16)
    target = HfSafetensorsCheckpoint(template)
    for checkpoint in (source, target):
        if any(
            Path(f).name != f or not f.endswith(".safetensors")
            for f in checkpoint.shard_files()
        ):
            raise ValueError("Expected flat safetensors shard paths")
    blocks = _blocks(source, target, config)
    for shard_blocks in blocks.values():
        for block in shard_blocks:
            if block.startswith("model.layers."):
                path = _bank_path(calibration, block)
                if not path.is_file():
                    raise FileNotFoundError(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        # Only copy assets distributed with the flat ERNIE checkpoint.
        for name in (
            "LICENSE",
            "__init__.py",
            "config.json",
            "decoding_ernie.py",
            "encoding_ernie.py",
            "flex-ckpt.auto_generated.metadata",
            "generation_config.json",
            target.index_path.name,
            "tokenization_ernie.py",
            "tokenizer.json",
            "tokenizer_config.json",
        ):
            if (template / name).is_file():
                shutil.copyfile(template / name, stage / name)
        if (bf16 / "LICENSE").is_file():
            shutil.copyfile(bf16 / "LICENSE", stage / "LICENSE.BF16")
        for name, path in target.iter_shards():
            print(f"Building {name}", flush=True)
            dest = stage / name
            shutil.copyfile(path, dest)
            if name not in blocks:
                continue
            # Validate the original safetensors layout before writing fixed-size
            # payloads to the private copy. Preserve header, offsets and metadata.
            with safe_open(path, framework="pt") as reference, dest.open("r+b") as file:
                length = int.from_bytes(file.read(8), "little")
                header = json.loads(file.read(length))

                def write(key, value):
                    _write_tensor(file, header, 8 + length, key, value)

                for block in blocks[name]:
                    _rebuild_block(
                        source,
                        reference,
                        block,
                        config,
                        calibration,
                        batch_size,
                        device,
                        write,
                    )
        (stage / "README.md").write_text(
            "# ERNIE 5.5 Flash per-channel INT4\n\nPowered by ERNIE\n\n"
            "Modified checkpoint. FlagOS-Compressor rebuilt the routed expert weights "
            "from BF16 using activation calibration for the decoder and weight-only "
            "fitting for MTP. Other tensors come from the provided INT4 template.\n"
        )
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("bf16", "template", "calibration", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Experts per batch (default 4). Lower to reduce device memory.",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if torch.device(args.device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    export_checkpoint(**vars(args))


if __name__ == "__main__":
    main()
