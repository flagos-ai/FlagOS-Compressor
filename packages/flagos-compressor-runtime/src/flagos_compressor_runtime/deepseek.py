"""Opt-in DeepSeek-V4 context adapter for the locked, unchanged FL package.

This candidate is registered under a separate architecture name. It retains
all cache rows up to the configured context, reuses FL's compressor, and adds
BF16 indexer ranking. Full-model qualification is required before release use.
"""

from dataclasses import fields
from importlib.metadata import version
from types import SimpleNamespace

import torch
from vllm.forward_context import get_forward_context
from vllm.models.deepseek_v4.attention import (
    DeepseekV4Attention,
    DeepseekV4IndexerCache,
)
from vllm.models.deepseek_v4.compressor import CompressorStateCache
from vllm.models.deepseek_v4.xpu import model as xpu_model
from vllm.model_executor.models.utils import WeightsMapper
from vllm.v1.attention.backend import MultipleOf
from vllm_fl.models.deepseek_v4 import (
    DeepseekV4FLAttention,
    DeepseekV4FLBackend,
    DeepseekV4FLMetadataBuilder,
    DeepseekV4FLSWABackend,
)

from .audit import emit
from .deepseek_cache import install_mla_cache_binding
from .deepseek_math import rank_compressed, rotate_tail, sparse_attention
from .deepseek_names import expand_hf_experts, name_rules
from .deepseek_specs import CompressorStateSpec


class CompressorStateCacheWithLayout(CompressorStateCache):
    def get_kv_cache_spec(self, vllm_config):
        spec = super().get_kv_cache_spec(vllm_config)
        return CompressorStateSpec(
            **{field.name: getattr(spec, field.name) for field in fields(spec)}
        )


class CompressorSWAMetadataBuilder(DeepseekV4FLMetadataBuilder):
    def build_tile_scheduler(self, num_decode_tokens):
        # vLLM 0.32 reads these additional metadata fields even when the
        # model contains only SWA/C4A/C128A. This adapter uses no FlashMLA.
        return {
            **super().build_tile_scheduler(num_decode_tokens),
            "c1a": None,
            "c2a": None,
        }


class CompressorSWABackend(DeepseekV4FLSWABackend):
    @staticmethod
    def get_name():
        return "COMPRESSOR_DEEPSEEK_BF16_SWA"

    @staticmethod
    def get_builder_cls():
        return CompressorSWAMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return [MultipleOf(1)]


class CompressorMLABackend(DeepseekV4FLBackend):
    @staticmethod
    def get_name():
        return "COMPRESSOR_DEEPSEEK_BF16_MLA"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        # Shared-page planning can enlarge the indexer or C128 blocks. Our
        # paged math uses manager IDs directly, without virtual subdivision.
        return [MultipleOf(256)]

    @classmethod
    def get_supported_head_sizes(cls):
        return [128, 512]


class CompressorIndexerCache(DeepseekV4IndexerCache):
    def get_attn_backend(self):
        # BF16 compressed rows use the same metadata as the main compressed
        # cache; the upstream FP8 indexer metadata has no block_size field.
        return CompressorMLABackend


class CompressorDeepseekAttention(DeepseekV4FLAttention):
    swa_backend_cls = CompressorSWABackend
    backend_cls = CompressorMLABackend

    def __init__(self, *args, **kwargs):
        config = kwargs.get("vllm_config") or args[0]
        hf = config.model_config.hf_config
        if not (
            1 <= config.model_config.max_model_len <= 4096
            and config.model_config.enforce_eager
            and config.use_v2_model_runner
            and config.cache_config.cache_dtype == "auto"
        ):
            raise ValueError(
                "DeepSeek context adapter requires eager V2 runner, BF16 cache, context <=4096"
            )
        if any(
            r not in (0, 1, 4, 128) for r in hf.compress_ratios[: hf.num_hidden_layers]
        ):
            raise ValueError("Unsupported DeepSeek compression ratio")
        if config.speculative_config is not None or getattr(hf, "vision_n_layers", 0):
            raise ValueError(
                "This adapter supports text inference without speculative decoding"
            )
        original_event = torch.cuda.Event
        torch.cuda.Event = torch.npu.Event
        try:
            # Bypass only FL's bounded-context constructor. All projection,
            # model and weight-loading definitions are the installed versions.
            DeepseekV4Attention.__init__(self, *args, **kwargs)
        finally:
            torch.cuda.Event = original_event
        if self.n_local_groups != 1:
            raise ValueError(
                "Use TP equal to o_groups for the stock FL output projection"
            )
        # Preserve full prefill history. The model's actual attention window
        # remains self.window_size; these are cache-retention descriptors only.
        self.swa_cache_layer.window_size = self.max_model_len
        if self.compressor is not None:
            self.compressor.state_cache.sliding_window = self.max_model_len
            self.compressor.state_cache.__class__ = CompressorStateCacheWithLayout
        if self.indexer is not None:
            self.indexer.compressor.state_cache.sliding_window = self.max_model_len
            self.indexer.compressor.state_cache.__class__ = (
                CompressorStateCacheWithLayout
            )
            self.indexer.k_cache.dtype = torch.bfloat16
            self.indexer.k_cache.head_dim = self.indexer.head_dim
            self.indexer.k_cache.__class__ = CompressorIndexerCache

    def _run_parallel_input_projections(self, hidden_states):
        qr_kv, kv_score, _, _ = super()._run_parallel_input_projections(hidden_states)
        if self.indexer is None:
            return qr_kv, kv_score, None, None
        weights, _ = self.indexer.weights_proj(hidden_states)
        indexer_score = (
            hidden_states.float()
            @ self.indexer.compressor.fused_wkv_wgate.weight.float().T
        )
        return qr_kv, kv_score, indexer_score, weights

    def _prepare_and_attn(
        self,
        hidden_states,
        qr,
        kv,
        kv_score,
        indexer_kv_score,
        indexer_weights,
        positions,
        o_padded,
    ):
        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, dict):
            o_padded.zero_()
            return
        q = self.wq_b(qr).view(-1, self.n_local_heads, self.head_dim)
        q = self._fused_qnorm_rope_kv_insert(q, kv, positions, metadata)
        if self.compressor is not None:
            self._compress_kv_bf16(kv_score, positions)
        swa = metadata[self.swa_cache_layer.prefix]
        requests = swa.token_to_req_indices[: len(positions)].long()
        candidates = None
        compressed = None
        if self.compress_ratio > 1:
            compressed = metadata[self.prefix]
            count = (
                self.max_model_len + self.compress_ratio - 1
            ) // self.compress_ratio
            candidates = torch.arange(count, device=q.device)[None, :].expand(
                len(q), -1
            )
        if self.indexer is not None:
            indexer = self.indexer
            # FL's compressor operates on supplied cache descriptors and
            # projections; the same routine applies to the smaller indexer.
            proxy = SimpleNamespace(
                compressor=indexer.compressor,
                compress_ratio=4,
                head_dim=indexer.head_dim,
                prefix=indexer.k_cache.prefix,
                kv_cache=indexer.k_cache.kv_cache,
                eps=self.eps,
                rope_head_dim=self.rope_head_dim,
                rotary_emb=self.indexer_rotary_emb,
            )
            DeepseekV4FLAttention._compress_kv_bf16(proxy, indexer_kv_score, positions)
            iq, _ = indexer.wq_b(qr)
            iq = rotate_tail(
                iq.view(-1, indexer.n_head, indexer.head_dim),
                positions,
                self.indexer_rotary_emb.cos_sin_cache,
                self.rope_head_dim,
            )
            im = metadata[indexer.k_cache.prefix]
            candidates = rank_compressed(
                iq,
                indexer_weights,
                positions,
                requests,
                indexer.k_cache.kv_cache,
                im.block_table,
                im.block_size // 4,
                (self.max_model_len + 3) // 4,
                indexer.topk_tokens,
            )
        result = sparse_attention(
            q,
            positions,
            requests,
            swa_cache=self.swa_cache_layer.kv_cache,
            swa_blocks=swa.block_table,
            swa_block_size=swa.block_size,
            window_size=self.window_size,
            sink=self.attn_sink[: self.n_local_heads],
            scale=self.scale,
            compressed_cache=self.kv_cache if compressed is not None else None,
            compressed_blocks=(
                compressed.block_table if compressed is not None else None
            ),
            compressed_block_size=(
                compressed.block_size // self.compress_ratio
                if compressed is not None
                else None
            ),
            compress_ratio=self.compress_ratio,
            candidates=candidates,
        )
        o_padded.copy_(result)


def checkpoint_mapper():
    mapper = xpu_model._make_deepseek_v4_weights_mapper("bf16")
    # Stock's suffix replacement also rewrites an already-canonical
    # lm_head.weight to lm_lm_head.weight. Use our exact-name rule instead.
    mapper.orig_to_new_suffix = {
        key: value
        for key, value in mapper.orig_to_new_suffix.items()
        if key != "head.weight"
    }
    # Rename HC parameters before upstream's generic '.scale' rule, which
    # otherwise mistakes a native attn_hc.scale for an FP8 weight scale.
    return WeightsMapper(orig_to_new_regex=name_rules()) | mapper


class CompressorDeepseekV4ForCausalLM(xpu_model.DeepseekV4ForCausalLM):
    hf_to_vllm_mapper = checkpoint_mapper()

    def __init__(self, *, vllm_config, prefix=""):
        if version("vllm-plugin-fl") != "0.5.0.dev0+g4856534":
            raise RuntimeError("DeepSeek context adapter requires the locked FL wheel")
        from vllm_fl.utils import use_flaggems

        if use_flaggems():
            raise ValueError("DeepSeek context candidate requires USE_FLAGGEMS=0")
        offload = vllm_config.offload_config
        if offload.uva.cpu_offload_gb:
            from vllm import envs

            if (
                offload.offload_backend not in ("auto", "uva")
                or offload.prefetch.offload_group_size
                or offload.uva.cpu_offload_params != {"experts"}
                or not envs.VLLM_WEIGHT_OFFLOADING_DISABLE_UVA
            ):
                raise ValueError(
                    "DeepSeek CPU offload requires --cpu-offload-params experts "
                    "and VLLM_WEIGHT_OFFLOADING_DISABLE_UVA=1; prefetch is unqualified"
                )
        install_mla_cache_binding()
        original = xpu_model.DeepseekV4XPUAttention
        xpu_model.DeepseekV4XPUAttention = CompressorDeepseekAttention
        try:
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        finally:
            xpu_model.DeepseekV4XPUAttention = original
        self.hf_to_vllm_mapper = type(self).hf_to_vllm_mapper
        if offload.uva.cpu_offload_gb:

            def record_offload(module, inputs):
                # Inspect after weight postprocessing but before the official
                # per-layer offloader stages parameters for forward execution.
                host = {
                    name: p
                    for name, p in module.named_parameters()
                    if p.device.type == "cpu"
                }
                if not host:
                    raise RuntimeError(
                        "Configured DeepSeek offload retained no CPU weights"
                    )
                emit(
                    "runtime_override",
                    operation="deepseek_cpu_offload",
                    implementation="stock_functional_call_experts_only",
                    cpu_parameter_count=len(host),
                    cpu_parameter_bytes=sum(
                        p.numel() * p.element_size() for p in host.values()
                    ),
                    cpu_packed_weight_bytes=sum(
                        p.numel() * p.element_size()
                        for name, p in host.items()
                        if "qweight" in name
                    ),
                    cpu_routing_parameters=[
                        name
                        for name in host
                        if "tid2eid" in name or "e_score_correction_bias" in name
                    ],
                    budget_gib=offload.uva.cpu_offload_gb,
                    scope="parameter storage before per-layer staging; device peak measured separately",
                )
                handle.remove()

            handle = self.model.register_forward_pre_hook(record_offload)
        emit(
            "runtime_override",
            operation="deepseek_context",
            implementation="full_history_bf16_indexer",
            max_model_len=vllm_config.model_config.max_model_len,
        )

    def load_weights(self, weights):
        # vLLM's device_loading_context restores CPU parameters by their
        # original names. Our MoE repacker replaces a bank with separately
        # allocated experts, so preserve its placement before that context.
        for module in self.modules():
            stems = {
                stem
                for stem in ("w13", "w2")
                if isinstance(
                    getattr(module, stem + "_qweight", None), torch.nn.Parameter
                )
                and getattr(module, stem + "_qweight").device.type == "cpu"
            }
            if stems:
                module._compressor_cpu_qweight_stems = stems
        return super().load_weights(expand_hf_experts(weights))
