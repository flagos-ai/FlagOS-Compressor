import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

from flagos_compressor_runtime.contract import fingerprint
from flagos_compressor_runtime.scope import compare_checkpoint_scope


def write_checkpoint(root, tensors, config=None):
    config = {"fixture": True} if config is None else config
    (root / "config.json").write_text(json.dumps(config))
    header, payload = {}, bytearray()
    for name, (shape, dtype, value) in tensors.items():
        size = {"BF16": 2, "F16": 2, "I32": 4, "F32": 4}[dtype]
        for dim in shape:
            size *= dim
        header[name] = dict(
            shape=shape, dtype=dtype, data_offsets=[len(payload), len(payload) + size]
        )
        payload.extend(bytes([value]) * size)
    raw_header = json.dumps(header).encode()
    raw_header += b" " * (-len(raw_header) % 8)
    raw = struct.pack("<Q", len(raw_header)) + raw_header + payload
    (root / "model.safetensors").write_bytes(raw)
    hashes = {"model.safetensors": hashlib.sha256(raw).hexdigest()}
    return dict(
        config_sha256=fingerprint(config),
        weight_sha256=hashes,
        artifact_sha256=fingerprint({"config": config, "weights": hashes}),
        safetensors_file_bytes=len(raw),
    )


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.base = Path(self.folder.name) / "base"
        self.quant = Path(self.folder.name) / "quant"
        self.base.mkdir()
        self.quant.mkdir()
        self.b = {
            "model.language_model.proj.weight": ([32, 128], "BF16", 0),
            "model.language_model.norm.weight": ([128], "BF16", 0),
        }
        self.q = {
            "model.proj.qweight": ([16, 32], "I32", 0),
            "model.proj.qzeros": ([1, 4], "I32", 0),
            "model.proj.scales": ([1, 32], "F16", 0),
            "model.proj.g_idx": ([128], "I32", 0),
            # AWQ may rescale retained tensors; equality of values is not required.
            "model.norm.weight": ([128], "BF16", 1),
        }
        self.module = dict(name="model.proj", k=128, n=32, bits=4, group_size=128)

    def reports(self):
        b, q = write_checkpoint(self.base, self.b), write_checkpoint(self.quant, self.q)
        q["modules"] = [self.module]
        return b, q

    def compare(self, reports=None):
        b, q = reports or self.reports()
        return compare_checkpoint_scope(
            self.base, self.quant, b, q, ("model.language_model.", "model.")
        )

    def test_int4_and_int8_with_rescaled_retained_values(self):
        for bits in (4, 8):
            with self.subTest(bits=bits):
                self.module["bits"] = bits
                self.q["model.proj.qweight"] = ([128 // (32 // bits), 32], "I32", 0)
                self.q["model.proj.qzeros"] = ([1, bits], "I32", 0)
                result = self.compare()
                self.assertTrue(result["verified"])
                self.assertEqual(result["selected_weight_tensors"], 1)
                self.assertEqual(result["retained_tensors"], 1)

    def test_changed_actual_bytes_reject_stale_inspection(self):
        reports = self.reports()
        p = self.quant / "model.safetensors"
        raw = bytearray(p.read_bytes())
        raw[-1] ^= 1
        p.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "bound report"):
            self.compare(reports)

    def test_dropped_retained_weight_is_not_compression(self):
        del self.q["model.norm.weight"]
        with self.assertRaisesRegex(ValueError, "exactly replace"):
            self.compare()

    def test_duplicate_float_and_packed_weight_is_rejected(self):
        self.q["model.proj.weight"] = ([32, 128], "BF16", 0)
        with self.assertRaisesRegex(ValueError, "exactly replace"):
            self.compare()

    def test_retained_dtype_change_is_rejected(self):
        self.q["model.norm.weight"] = ([128], "F32", 0)
        with self.assertRaisesRegex(ValueError, "Retained tensor"):
            self.compare()

    def test_selected_shape_mismatch_is_rejected(self):
        self.b["model.language_model.proj.weight"] = ([64, 64], "BF16", 0)
        with self.assertRaisesRegex(ValueError, "Selected BF16 weight"):
            self.compare()

    def test_prefix_collision_is_rejected(self):
        self.b["model.proj.weight"] = ([32, 128], "BF16", 0)
        with self.assertRaisesRegex(ValueError, "mapping collides"):
            self.compare()

    def test_incomplete_export_is_rejected(self):
        reports = self.reports()
        (self.quant / "_INCOMPLETE").touch()
        with self.assertRaisesRegex(ValueError, "_INCOMPLETE"):
            self.compare(reports)

    def test_wrong_index_is_rejected(self):
        reports = self.reports()
        (self.quant / "model.safetensors.index.json").write_text('{"weight_map":{}}')
        with self.assertRaisesRegex(ValueError, "index"):
            self.compare(reports)


class DeepseekScopeTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.base = Path(self.folder.name) / "base"
        self.quant = Path(self.folder.name) / "quant"
        self.base.mkdir()
        self.quant.mkdir()
        self.config = {"model_type": "deepseek_v4", "num_hidden_layers": 4}
        # Original checkpoint and HF export spell the same tensors differently.
        pairs = [
            ("head.weight", "lm_head.weight"),
            ("embed.weight", "model.embed_tokens.weight"),
            (
                "model.layers.3.attn.norm.weight",
                "model.layers.3.self_attn.kv_norm.weight",
            ),
            (
                "model.layers.3.attn.q_norm.weight",
                "model.layers.3.self_attn.q_a_norm.weight",
            ),
            (
                "model.layers.3.attn_norm.weight",
                "model.layers.3.input_layernorm.weight",
            ),
            (
                "model.layers.3.ffn_norm.weight",
                "model.layers.3.post_attention_layernorm.weight",
            ),
            (
                "model.layers.3.ffn.gate.bias",
                "model.layers.3.mlp.gate.e_score_correction_bias",
            ),
            ("model.layers.3.hc_attn_scale", "model.layers.3.attn_hc.scale"),
            ("model.layers.3.hc_ffn_base", "model.layers.3.ffn_hc.base"),
            ("model.hc_head.hc_fn", "model.hc_head_fn"),
            (
                "model.layers.3.attn.indexer.compressor.ape",
                "model.layers.3.self_attn.compressor.indexer.position_bias",
            ),
        ]
        self.b = {name: ([128], "F32", 0) for name, _ in pairs}
        self.q = {name: ([128], "F32", 0) for _, name in pairs}
        self.modules = []
        for index, (old, new) in enumerate(
            [
                ("attn.wq_a", "self_attn.q_a_proj"),
                ("attn.compressor.wgate", "self_attn.compressor.gate_proj"),
                ("attn.indexer.compressor.wkv", "self_attn.compressor.indexer.kv_proj"),
                (
                    "attn.indexer.weights_proj",
                    "self_attn.compressor.indexer.scorer.weights_proj",
                ),
                ("ffn.experts.2.w1", "mlp.experts.2.gate_proj"),
                ("ffn.experts.2.w3", "mlp.experts.2.up_proj"),
                ("ffn.experts.2.w2", "mlp.experts.2.down_proj"),
                ("ffn.shared_experts.w2", "mlp.shared_experts.down_proj"),
            ]
        ):
            old, new = "model.layers.3." + old, "model.layers.3." + new
            bits = 4 if index % 2 else 8
            self.b[old + ".weight"] = ([32, 128], "BF16", 0)
            self.q.update(
                {
                    new + ".qweight": ([128 // (32 // bits), 32], "I32", 0),
                    new + ".qzeros": ([1, bits], "I32", 0),
                    new + ".scales": ([1, 32], "BF16", 0),
                    new + ".g_idx": ([128], "I32", 0),
                }
            )
            self.modules.append(dict(name=new, k=128, n=32, bits=bits, group_size=128))

    def compare(self):
        b = write_checkpoint(self.base, self.b, self.config)
        q = write_checkpoint(self.quant, self.q, self.config)
        q["modules"] = self.modules
        return compare_checkpoint_scope(self.base, self.quant, b, q)

    def test_official_names_and_hf_mixed_names_preserve_every_tensor(self):
        result = self.compare()
        self.assertTrue(result["verified"])
        self.assertEqual(result["selected_weight_tensors"], 8)
        self.assertEqual(result["retained_tensors"], 11)
        self.assertEqual(result["baseline_tensor_count"], 19)
        self.assertEqual(result["candidate_tensor_count"], 43)
        self.assertEqual(result["checkpoint_name_mapping"]["omitted_tensors"], 0)

    def test_alias_collision_is_rejected_on_either_side(self):
        for tensors, alias in ((self.b, "lm_head.weight"), (self.q, "head.weight")):
            with self.subTest(alias=alias):
                tensors[alias] = ([128], "F32", 0)
                with self.assertRaisesRegex(ValueError, "mapping collides"):
                    self.compare()
                del tensors[alias]

    def test_mtp_tensors_cannot_disappear_under_loader_mapping(self):
        self.b["mtp.layers.0.extra.weight"] = ([128], "BF16", 0)
        with self.assertRaisesRegex(ValueError, "exactly replace"):
            self.compare()

    def test_retained_dtype_promotion_is_still_rejected(self):
        self.q["model.layers.3.self_attn.kv_norm.weight"] = ([128], "BF16", 0)
        with self.assertRaisesRegex(ValueError, "Retained tensor"):
            self.compare()

    def test_mapping_does_not_allow_missing_packed_projection(self):
        del self.q[self.modules[0]["name"] + ".qweight"]
        with self.assertRaisesRegex(ValueError, "Packed tensor"):
            self.compare()

    def test_unrelated_model_family_is_rejected(self):
        b = write_checkpoint(self.base, self.b, self.config)
        q = write_checkpoint(self.quant, self.q, {"model_type": "qwen3_5_moe"})
        q["modules"] = self.modules
        with self.assertRaisesRegex(ValueError, "matching model families"):
            compare_checkpoint_scope(self.base, self.quant, b, q)


class FusedExpertScopeTests(ScopeTests):
    """Exercise full file identity and exact replacement for a fused BF16 bank."""

    def setUp(self):
        super().setUp()
        self.config = dict(
            model_type="qwen3_5_moe",
            text_config=dict(
                model_type="qwen3_5_moe_text",
                num_experts=2,
                hidden_size=128,
                moe_intermediate_size=128,
                num_hidden_layers=1,
            ),
        )
        self.prefix = "model.layers.0.mlp.experts"
        self.source = "model.language_model.layers.0.mlp.experts"
        self.b.update(
            {
                self.source + ".gate_up_proj": ([2, 256, 128], "BF16", 0),
                self.source + ".down_proj": ([2, 128, 128], "BF16", 0),
            }
        )
        self.expert_modules = []
        for expert in range(2):
            for leaf in ("gate_proj", "up_proj", "down_proj"):
                name = f"{self.prefix}.{expert}.{leaf}"
                # Keep expert 1 in BF16 to check retained slices as well.
                if expert == 1:
                    self.q[name + ".weight"] = ([128, 128], "BF16", 0)
                    continue
                bits = 8 if leaf == "down_proj" else 4
                self.expert_modules.append(
                    dict(name=name, k=128, n=128, bits=bits, group_size=128)
                )
                for suffix, shape, dtype in [
                    ("qweight", [128 // (32 // bits), 128], "I32"),
                    ("qzeros", [1, 128 // (32 // bits)], "I32"),
                    ("scales", [1, 128], "F16"),
                    ("g_idx", [128], "I32"),
                ]:
                    self.q[name + "." + suffix] = (shape, dtype, 0)

    def reports(self):
        b = write_checkpoint(self.base, self.b, self.config)
        q = write_checkpoint(self.quant, self.q)
        q["modules"] = [self.module, *self.expert_modules]
        return b, q

    def test_fused_banks_preserve_all_experts_and_actual_bytes(self):
        b, q = self.reports()
        r = self.compare((b, q))
        self.assertEqual(r["baseline_stored_tensor_count"], 4)
        self.assertEqual(r["baseline_tensor_count"], 8)
        self.assertEqual(r["selected_weight_tensors"], 4)
        self.assertEqual(r["retained_tensors"], 4)
        self.assertEqual(
            sum(m["logical_weight_count"] for m in r["baseline_expert_bank_mappings"]),
            6,
        )
        self.assertEqual(
            r["baseline_safetensors_file_bytes"], b["safetensors_file_bytes"]
        )
        self.assertEqual(
            r["actual_file_reduction"],
            1 - q["safetensors_file_bytes"] / b["safetensors_file_bytes"],
        )

    def test_missing_retained_expert_is_rejected(self):
        del self.q[self.prefix + ".1.up_proj.weight"]
        with self.assertRaisesRegex(ValueError, "exactly replace"):
            self.compare()

    def test_missing_quantized_expert_is_rejected(self):
        self.expert_modules.pop()
        for suffix in ["qweight", "qzeros", "scales", "g_idx"]:
            del self.q[self.prefix + ".0.down_proj." + suffix]
        with self.assertRaisesRegex(ValueError, "exactly replace"):
            self.compare()

    def test_unverified_layout_is_rejected(self):
        self.config["model_type"] = "different_moe"
        with self.assertRaisesRegex(ValueError, "verified Qwen"):
            self.compare()

    def test_malformed_fused_pair_is_rejected(self):
        self.b[self.source + ".gate_up_proj"] = ([2, 128, 256], "BF16", 0)
        with self.assertRaisesRegex(ValueError, "disagrees with config"):
            self.compare()

    def test_incomplete_fused_pair_is_rejected(self):
        del self.b[self.source + ".down_proj"]
        with self.assertRaisesRegex(ValueError, "Incomplete Qwen"):
            self.compare()

    def test_expansion_collision_is_rejected(self):
        self.b[self.source + ".0.gate_proj.weight"] = ([128, 128], "BF16", 0)
        with self.assertRaisesRegex(ValueError, "mapping collides"):
            self.compare()

    def test_int4_and_int8_with_rescaled_retained_values(self):
        self.assertTrue(self.compare()["verified"])


if __name__ == "__main__":
    unittest.main()
