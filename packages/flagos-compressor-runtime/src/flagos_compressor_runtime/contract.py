"""Narrow, lossless contract shared by preflight and the runtime loader."""

from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re

METHOD = "flagos_compressor_npu"
FAMILIES = {
    "qwen3_5",
    "qwen3_5_text",
    "qwen3_5_moe",
    "qwen3_5_moe_text",
    "qwen3_6",
    "qwen3_6_text",
    "qwen3_6_moe",
    "qwen3_6_moe_text",
    "deepseek_v4",
}


@dataclass(frozen=True)
class Scheme:
    bits: int
    group_size: int

    def __post_init__(self):
        if self.bits not in (4, 8) or self.group_size != 128:
            raise ValueError(
                "This release adapter requires W4A16/W8A16, group_size=128"
            )


def flatten(values):
    for value in values:
        if isinstance(value, list):
            yield from flatten(value)
        else:
            yield value


def parse_config(config):
    if config.get("provider") != "flagos-compressor":
        raise ValueError("Checkpoint must declare provider=flagos-compressor")
    if (
        config.get("quant_method") != "gptq"
        or config.get("checkpoint_format") != "gptq"
    ):
        raise ValueError("Use format: gptq for GPTQ, AWQ and native AutoRound")
    if config.get("desc_act") or config.get("sym") is not True:
        raise ValueError(
            "This release adapter requires desc_act=false and symmetric weights"
        )
    algorithm = config.get("algorithm", "gptq")
    if algorithm not in ("gptq", "awq", "autoround"):
        raise ValueError(f"Unqualified algorithm/fallback: {algorithm}")
    if config.get("fallback_quantization"):
        raise ValueError("RTN fallback is not an algorithm acceptance result")
    base = Scheme(int(config["bits"]), int(config["group_size"]))
    selected = list(flatten(config.get("modules_in_block_to_quantize", [])))
    if not selected or any(not isinstance(n, str) or not n for n in selected):
        raise ValueError("An explicit list of quantized module names is required")
    per_module = config.get("flagos_module_quantization", {})
    if per_module and set(per_module) != set(selected):
        raise ValueError("Per-module metadata must cover exactly the selected modules")
    specs = {}
    for name in selected:
        item = per_module.get(name, {})
        if item.get("sym", True) is not True:
            raise ValueError(
                f"Asymmetric module is outside this release profile: {name}"
            )
        specs[name] = Scheme(
            item.get("bits", base.bits), item.get("group_size", base.group_size)
        )
    # Prevent metadata disagreement being silently hidden by the explicit table.
    exact_names = {f"^{re.escape(name)}$": name for name in specs}
    for pattern, item in config.get("dynamic", {}).items():
        raw = pattern.removeprefix("+:").removeprefix("-:")
        name = exact_names.get(raw)
        if pattern.startswith("-:"):
            if name is not None:
                raise ValueError(f"Selected module is also excluded: {name}")
            continue
        if name is None:
            raise ValueError(
                "This release profile requires exact per-module dynamic rules"
            )
        spec = specs[name]
        if item.get("desc_act", False) or not item.get("sym", True):
            raise ValueError(f"Unsupported dynamic scheme for {name}")
        if (
            Scheme(item.get("bits", base.bits), item.get("group_size", base.group_size))
            != spec
        ):
            raise ValueError(f"Dynamic metadata disagrees for {name}")
    return specs


def fingerprint(config):
    return hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def checkpoint_identity(model):
    root = Path(model)
    config = json.loads((root / "config.json").read_text())
    files = {}
    for path in sorted(root.glob("*.safetensors")):
        with path.open("rb") as stream:
            files[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    if not files:
        raise ValueError("No safetensors weights")
    return {
        "config_sha256": fingerprint(config),
        "weight_sha256": files,
        "artifact_sha256": fingerprint({"config": config, "weights": files}),
        "safetensors_file_bytes": sum((root / name).stat().st_size for name in files),
    }


def inspect_checkpoint(model):
    """Check headers/qparams and stream hashes without materializing full shards."""
    import torch
    from safetensors import safe_open

    root = Path(model)
    if (root / "_INCOMPLETE").exists():
        raise ValueError("Checkpoint is marked _INCOMPLETE")
    config = json.loads((root / "config.json").read_text())
    family = config.get("model_type")
    if family not in FAMILIES:
        raise ValueError(f"Model family outside release scope: {family}")
    quant = config["quantization_config"]
    specs = parse_config(quant)
    calibration = {"verified": False}
    calibration_path = root / "calibration_report.json"
    if calibration_path.exists():
        raw = calibration_path.read_bytes()
        report = json.loads(raw)
        algorithm = quant.get("algorithm", "gptq")
        if (
            report.get("state") != "completed"
            or report.get("effective_method") != algorithm
            or report.get("fallback_modules") != 0
            or report.get("calibrated_modules") != len(specs)
        ):
            raise ValueError(
                "Incomplete calibration, fallback, or algorithm/module-count mismatch"
            )
        covered = {}
        for layer in report.get("layers", []):
            if layer.get("state") != "completed" or layer.get("fallbacks"):
                raise ValueError("Incomplete calibration layer")
            for name, rows in layer.get("input_rows", {}).items():
                covered[layer["name"] + "." + name] = rows
            if layer.get("optimization_unobserved_modules"):
                raise ValueError(
                    "AutoRound optimization did not cover all selected modules"
                )
        if set(covered) != set(specs) or any(rows <= 0 for rows in covered.values()):
            raise ValueError("Calibration coverage does not match serialized modules")
        if algorithm == "awq":
            awq = json.loads((root / "awq_scaling_report.json").read_text())
            if awq.get("state") != "complete":
                raise ValueError("AWQ scaling report is incomplete")
        calibration = {
            "verified": True,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "sample_blocks": report["sample_blocks"],
            "algorithm": algorithm,
        }
    files = sorted(root.glob("*.safetensors"))
    if not files:
        raise ValueError("No safetensors weights")
    metadata = {}
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as f:
            for name in f.keys():
                if name in metadata:
                    raise ValueError(f"Duplicate tensor: {name}")
                item = f.get_slice(name)
                metadata[name] = (tuple(item.get_shape()), item.get_dtype(), path.name)
    index_path = root / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        if weight_map != {n: m[2] for n, m in metadata.items()}:
            raise ValueError("Safetensors index and shard contents disagree")
    found = {n.removesuffix(".qweight") for n in metadata if n.endswith(".qweight")}
    if found != set(specs):
        raise ValueError(
            f"Quantized module coverage mismatch: missing={sorted(set(specs)-found)[:3]}, extra={sorted(found-set(specs))[:3]}"
        )
    quant_bytes = 0
    same_scope_bf16_bytes = 0
    summary = []
    # A MoE shard may contain tens of thousands of tensor headers. Reopening
    # it for each qparam repeatedly reparses that whole header. Keep one mmap
    # reader per shard; get_tensor still materializes only the small qparams.
    with ExitStack() as stack:
        readers = {
            path.name: stack.enter_context(
                safe_open(path, framework="pt", device="cpu")
            )
            for path in files
        }
        for name, spec in specs.items():
            shape, dtype, _ = metadata[name + ".qweight"]
            if len(shape) != 2 or dtype != "I32":
                raise ValueError(f"Invalid GPTQ qweight: {name}")
            k, n = shape[0] * (32 // spec.bits), shape[1]
            if k % 128 or n % 32:
                raise ValueError(
                    f"NPU alignment requires K % 128 == 0 and N % 32 == 0: {name}"
                )
            expected = {
                "qzeros": ((k // 128, n // (32 // spec.bits)), {"I32"}),
                "scales": ((k // 128, n), {"F16", "BF16"}),
                "g_idx": ((k,), {"I32"}),
            }
            if name + ".weight" in metadata:
                raise ValueError(f"Both float and packed weight exist: {name}")
            for suffix, (expected_shape, dtypes) in expected.items():
                key = name + "." + suffix
                if (
                    key not in metadata
                    or metadata[key][0] != expected_shape
                    or metadata[key][1] not in dtypes
                ):
                    raise ValueError(
                        f"Invalid {key}; expected {expected_shape}, {dtypes}"
                    )
                value = readers[metadata[key][2]].get_tensor(key)
                if suffix == "g_idx" and not torch.equal(
                    value, torch.arange(k, dtype=torch.int32) // 128
                ):
                    raise ValueError(
                        f"Activation order/permuted groups are unsupported: {name}"
                    )
                if suffix == "scales" and not (
                    torch.isfinite(value).all() and (value != 0).all()
                ):
                    raise ValueError(f"Zero/nonfinite scale: {name}")
                if suffix == "qzeros":
                    from .packing import unpack_columns

                    zeros = (unpack_columns(value, spec.bits) + 1) & (
                        (1 << spec.bits) - 1
                    )
                    if not torch.all(zeros == (1 << (spec.bits - 1))):
                        raise ValueError(
                            f"Weight is not symmetric despite metadata: {name}"
                        )
            size = k * n * spec.bits // 8 + k // 128 * n * (2 + spec.bits / 8) + k * 4
            quant_bytes += int(size)
            same_scope_bf16_bytes += k * n * 2
            summary.append(
                {"name": name, "bits": spec.bits, "group_size": 128, "k": k, "n": n}
            )
    qkeys = {
        name + "." + suffix
        for name in specs
        for suffix in ("qweight", "qzeros", "scales", "g_idx")
    }
    dtype_bytes = {
        "BF16": 2,
        "F16": 2,
        "F32": 4,
        "F64": 8,
        "I64": 8,
        "I32": 4,
        "I16": 2,
        "I8": 1,
        "U8": 1,
        "BOOL": 1,
    }
    unchanged_bytes = 0
    for name, (shape, dtype, _) in metadata.items():
        if name in qkeys:
            continue
        if dtype not in dtype_bytes or (
            name.endswith(".weight") and dtype not in {"BF16", "F16", "F32"}
        ):
            raise ValueError(
                f"Unconverted source weight/layout is unsupported: {name} ({dtype})"
            )
        unchanged_bytes += math.prod(shape) * dtype_bytes[dtype]
    file_bytes = sum(p.stat().st_size for p in files)
    return {
        "schema_version": 1,
        "model": str(root.resolve()),
        "family": family,
        "algorithm": quant.get("algorithm", "gptq"),
        "calibration": calibration,
        **checkpoint_identity(root),
        "quantized_bytes": quant_bytes,
        "selected_weight_bf16_bytes": same_scope_bf16_bytes,
        "selected_weight_reduction": 1 - quant_bytes / same_scope_bf16_bytes,
        "unchanged_tensor_bytes": unchanged_bytes,
        "same_scope_bf16_bytes": same_scope_bf16_bytes + unchanged_bytes,
        # This is a same-serialized-layout estimate, including cloned aliases.
        # Formal acceptance must use actual same-scope BF16 file bytes.
        "same_scope_reduction": 1
        - file_bytes / (same_scope_bf16_bytes + unchanged_bytes),
        "safetensors_file_bytes": file_bytes,
        "modules": summary,
        "float_modules": sorted(
            n.removesuffix(".weight") for n in metadata if n.endswith(".weight")
        ),
    }


def resolve_scheme(prefix, states, packed_mapping):
    if prefix in states:
        return states[prefix]
    parent, _, leaf = prefix.rpartition(".")
    if leaf in packed_mapping:
        names = [
            (parent + "." if parent else "") + part for part in packed_mapping[leaf]
        ]
        values = [states.get(name) for name in names]
        if len(set(values)) != 1:
            raise ValueError(
                f"Fused module must use one scheme, including float: {names}"
            )
        return values[0]
    # RoutedExperts is one fused bank. Shared experts have a separate prefix.
    children = {v for n, v in states.items() if n.startswith(prefix + ".")}
    if children and (leaf == "experts" or leaf == "routed_experts"):
        if len(children) != 1:
            raise ValueError(
                f"All routed experts/projections must use one scheme: {prefix}"
            )
        return children.pop()
    return None
