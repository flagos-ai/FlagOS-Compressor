"""Bind a same-scope tensor comparison to the actual checkpoint file bytes.

Retained tensors must keep their names, shapes and dtypes. Their values may
change, for example when AWQ rescales a normalization layer. This check does
not assert numerical equivalence or replace calibration/qparam inspection.
"""

import hashlib
import json
from pathlib import Path
import re
import struct

from .contract import fingerprint


def _deepseek_name_mapper():
    # The external loader first applies these HF rules, then the locked vLLM
    # checkpoint prefix/suffix aliases. Unlike the inference loader, scope
    # verification must never drop MTP or other extra tensors.
    from .deepseek_names import name_rules

    rules = name_rules()

    def canonical(name):
        for pattern, replacement in rules.items():
            name = pattern.sub(replacement, name)
        for source, destination in (
            ("layers.", "model.layers."),
            ("embed.", "model.embed."),
            ("norm.", "model.norm."),
            ("hc_head", "model.hc_head"),
            ("mtp.", "model.mtp."),
        ):
            if name.startswith(source):
                name = destination + name[len(source) :]
                break
        for source, destination in (
            ("embed.weight", "embed_tokens.weight"),
            (".ffn.gate.bias", ".ffn.gate.e_score_correction_bias"),
        ):
            if name.endswith(source):
                name = name[: -len(source)] + destination
        return name.replace(".shared_experts.w2.", ".shared_experts.down_proj.")

    return canonical


def _rename_tensors(tensors, canonical, side):
    normalized, renamed = {}, 0
    for name, metadata in tensors.items():
        destination = canonical(name)
        if destination in normalized:
            raise ValueError(f"{side} DeepSeek mapping collides: {destination}")
        normalized[destination] = metadata
        renamed += destination != name
    return normalized, renamed


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def checkpoint_headers_and_identity(directory):
    root = Path(directory)
    if (root / "_INCOMPLETE").exists():
        raise ValueError("Checkpoint is marked _INCOMPLETE")
    config_raw = (root / "config.json").read_bytes()
    config = json.loads(config_raw)
    tensors, hashes, locations = {}, {}, {}
    file_bytes = 0
    files = sorted(root.glob("*.safetensors"))
    if not files:
        raise ValueError("No safetensors weights")
    for path in files:
        before = path.stat()
        with path.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ValueError(f"Truncated safetensors prefix: {path.name}")
            length = struct.unpack("<Q", prefix)[0]
            if not 2 <= length <= min(before.st_size - 8, 100_000_000):
                raise ValueError(f"Invalid safetensors header length: {path.name}")
            header_raw = stream.read(length)
            header = json.loads(header_raw, object_pairs_hook=_unique_object)
            digest = hashlib.sha256(prefix + header_raw)
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        after = path.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ):
            raise ValueError(f"Checkpoint changed during inspection: {path.name}")
        hashes[path.name] = digest.hexdigest()
        file_bytes += after.st_size
        for name, item in header.items():
            if name == "__metadata__":
                continue
            if name in tensors:
                raise ValueError(f"Duplicate tensor across shards: {name}")
            shape, dtype, offsets = item["shape"], item["dtype"], item["data_offsets"]
            if (
                not isinstance(shape, list)
                or any(type(n) is not int or n < 0 for n in shape)
                or len(offsets) != 2
                or any(type(n) is not int for n in offsets)
                or not 0 <= offsets[0] <= offsets[1] <= after.st_size - 8 - length
            ):
                raise ValueError(f"Invalid tensor metadata: {name}")
            tensors[name] = {"shape": shape, "dtype": dtype}
            locations[name] = path.name
    index = root / "model.safetensors.index.json"
    if index.exists():
        mapping = json.loads(index.read_text(), object_pairs_hook=_unique_object)[
            "weight_map"
        ]
        if mapping != locations:
            raise ValueError("Safetensors index and actual shard contents disagree")
    if (
        (root / "_INCOMPLETE").exists()
        or sorted(root.glob("*.safetensors")) != files
        or (root / "config.json").read_bytes() != config_raw
    ):
        raise ValueError("Checkpoint files or configuration changed during inspection")
    return tensors, {
        "config_sha256": fingerprint(config),
        "weight_sha256": hashes,
        "artifact_sha256": fingerprint({"config": config, "weights": hashes}),
        "safetensors_file_bytes": file_bytes,
    }


def _expand_qwen_expert_banks(tensors, config):
    """Expand the verified Qwen [E, out, in] ABI without changing file bytes.

    Calibration serializes independent Linear experts, whereas the source BF16
    checkpoint stores paired 3D banks. Every expert and both gate/up halves must
    remain in the exact-replacement comparison, including unquantized experts.
    """
    pattern = re.compile(
        r"^(.*\.layers\.(\d+)\.mlp\.experts)\.(gate_up_proj|down_proj)$"
    )
    groups = {}
    for name in tensors:
        match = pattern.fullmatch(name)
        if match:
            groups.setdefault((match[1], int(match[2])), {})[match[3]] = name
    if not groups:
        return tensors, []
    text = config.get("text_config", config)
    allowed = {"qwen3_5_moe", "qwen3_5_moe_text"}
    if config.get("model_type") not in allowed or text.get("model_type") not in allowed:
        raise ValueError("Fused expert scope requires the verified Qwen MoE layout")
    dimensions = [
        text.get(k)
        for k in (
            "num_experts",
            "hidden_size",
            "moe_intermediate_size",
            "num_hidden_layers",
        )
    ]
    if any(type(n) is not int or n <= 0 for n in dimensions):
        raise ValueError("Invalid Qwen fused expert dimensions")
    experts, hidden, intermediate, layers = dimensions
    expanded, mappings = dict(tensors), []
    for (prefix, layer), banks in sorted(groups.items()):
        if layer >= layers or set(banks) != {"gate_up_proj", "down_proj"}:
            raise ValueError(f"Incomplete Qwen fused expert bank pair: {prefix}")
        expected = {
            "gate_up_proj": (
                [experts, 2 * intermediate, hidden],
                ("gate_proj", "up_proj"),
                [intermediate, hidden],
            ),
            "down_proj": (
                [experts, hidden, intermediate],
                ("down_proj",),
                [hidden, intermediate],
            ),
        }
        for kind, name in banks.items():
            shape, leaves, logical_shape = expected[kind]
            if tensors[name] != {"shape": shape, "dtype": "BF16"}:
                raise ValueError(
                    f"Qwen fused expert shape/dtype disagrees with config: {name}"
                )
            del expanded[name]
            for expert in range(experts):
                for leaf in leaves:
                    destination = f"{prefix}.{expert}.{leaf}.weight"
                    if destination in expanded:
                        raise ValueError(
                            f"Fused expert mapping collides: {destination}"
                        )
                    expanded[destination] = {"shape": logical_shape, "dtype": "BF16"}
            mappings.append(
                {
                    "source": name,
                    "source_shape": shape,
                    "dtype": "BF16",
                    "layout": "qwen3_5_moe_out_in",
                    "expert_count": experts,
                    "logical_projections": list(leaves),
                    "logical_shape": logical_shape,
                    "logical_weight_count": experts * len(leaves),
                    "logical_weight_template": prefix + ".{expert}.{projection}.weight",
                }
            )
    return expanded, mappings


def compare_checkpoint_scope(
    baseline, candidate, baseline_report, artifact_report, baseline_prefix=None
):
    original, base_identity = checkpoint_headers_and_identity(baseline)
    packed, quant_identity = checkpoint_headers_and_identity(candidate)
    for observed, expected in (
        (base_identity, baseline_report),
        (quant_identity, artifact_report),
    ):
        for key in (
            "artifact_sha256",
            "config_sha256",
            "weight_sha256",
            "safetensors_file_bytes",
        ):
            if observed[key] != expected.get(key):
                raise ValueError(f"Actual checkpoint differs from bound report: {key}")
    normalized, renamed = {}, 0
    for name, metadata in original.items():
        destination = name
        if baseline_prefix and name.startswith(baseline_prefix[0]):
            destination = baseline_prefix[1] + name[len(baseline_prefix[0]) :]
            renamed += 1
        if destination in normalized:
            raise ValueError(f"Baseline prefix mapping collides: {destination}")
        normalized[destination] = metadata
    base_config = json.loads((Path(baseline) / "config.json").read_bytes())
    if fingerprint(base_config) != base_identity["config_sha256"]:
        raise ValueError("Baseline configuration changed during scope comparison")
    quant_config = json.loads((Path(candidate) / "config.json").read_bytes())
    if fingerprint(quant_config) != quant_identity["config_sha256"]:
        raise ValueError("Candidate configuration changed during scope comparison")
    is_deepseek = base_config.get("model_type") == "deepseek_v4"
    if is_deepseek != (quant_config.get("model_type") == "deepseek_v4"):
        raise ValueError("DeepSeek scope requires matching model families")
    canonical = _deepseek_name_mapper() if is_deepseek else lambda name: name
    name_mapping = None
    if is_deepseek:
        normalized, base_renamed = _rename_tensors(normalized, canonical, "Baseline")
        packed, quant_renamed = _rename_tensors(packed, canonical, "Candidate")
        name_mapping = dict(
            implementation="deepseek_v4_locked_loader_names_v1",
            baseline_renamed_tensors=base_renamed,
            candidate_renamed_tensors=quant_renamed,
            changed_shapes=False,
            changed_dtypes=False,
            omitted_tensors=0,
        )
    normalized, expert_mappings = _expand_qwen_expert_banks(normalized, base_config)
    selected, expected_packed = set(), set()
    for module in artifact_report["modules"]:
        name, k, n, bits = (module[key] for key in ("name", "k", "n", "bits"))
        weight = canonical(name + ".weight")
        if weight in selected:
            raise ValueError(f"Duplicate selected module: {name}")
        if normalized.get(weight) != {"shape": [n, k], "dtype": "BF16"}:
            raise ValueError(f"Selected BF16 weight has different shape/dtype: {name}")
        if (
            type(k) is not int
            or type(n) is not int
            or k <= 0
            or n <= 0
            or bits not in (4, 8)
            or module["group_size"] != 128
            or k % 128
            or n % 32
        ):
            raise ValueError(f"Unexpected packed ABI: {name}")
        expected = {
            "qweight": ([k // (32 // bits), n], {"I32"}),
            "qzeros": ([k // 128, n // (32 // bits)], {"I32"}),
            "scales": ([k // 128, n], {"BF16", "F16"}),
            "g_idx": ([k], {"I32"}),
        }
        for suffix, (shape, dtypes) in expected.items():
            key = canonical(name + "." + suffix)
            item = packed.get(key)
            if item is None or item["shape"] != shape or item["dtype"] not in dtypes:
                raise ValueError(f"Packed tensor has unexpected shape/dtype: {key}")
            expected_packed.add(key)
        selected.add(weight)
    if not selected:
        raise ValueError("No selected quantized weights")
    retained = set(normalized) - selected
    if set(packed) != retained | expected_packed:
        raise ValueError("Candidate does not exactly replace the selected BF16 tensors")
    if any(packed[name] != normalized[name] for name in retained):
        raise ValueError("Retained tensor shape/dtype differs from baseline")
    result = {
        "schema_version": 1,
        "verification": "full_checkpoint_sha256_and_exact_tensor_replacement",
        "scope": "Exact packed replacement and retained shapes/dtypes, bound to all actual checkpoint bytes; retained values need not be equal",
        "verified": True,
        "baseline_artifact_sha256": base_identity["artifact_sha256"],
        "artifact_sha256": quant_identity["artifact_sha256"],
        # Counts used by the exact-replacement gate are logical projections.
        # Preserve the actual stored tensor count and bank expansion separately.
        "baseline_tensor_count": len(normalized),
        "baseline_stored_tensor_count": len(original),
        "baseline_expert_bank_mappings": expert_mappings,
        "candidate_tensor_count": len(packed),
        "selected_weight_tensors": len(selected),
        "retained_tensors": len(retained),
        "baseline_prefix_mapping": list(baseline_prefix) if baseline_prefix else None,
        "baseline_renamed_tensor_count": renamed,
        "baseline_safetensors_file_bytes": base_identity["safetensors_file_bytes"],
        "candidate_safetensors_file_bytes": quant_identity["safetensors_file_bytes"],
        "actual_file_reduction": 1
        - quant_identity["safetensors_file_bytes"]
        / base_identity["safetensors_file_bytes"],
    }
    if name_mapping is not None:
        result["checkpoint_name_mapping"] = name_mapping
    return result
