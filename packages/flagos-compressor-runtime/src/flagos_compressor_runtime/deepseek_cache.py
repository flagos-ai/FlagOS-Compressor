"""MLA cache binding for the explicitly selected Compressor DeepSeek model.

The locked FL allocator expects separate K/V planes. DeepSeek stores one
latent vector, with compressed rows and FP32 compressor state. Use vLLM's
native MLA manager views and retain their scheduler-owned backing storage.
"""

from contextlib import nullcontext
from functools import wraps

from .audit import emit


def allocate_mla_cache(config, device, layout):
    import torch
    from vllm.v1.kv_cache_interface import MLAAttentionSpec, SlidingWindowMLASpec
    from vllm.v1.worker.utils import allocate_kv_cache
    from vllm_fl.kv_cache.ascend.hybrid import _deduplicate_block_planes, _layer_specs

    if layout.name != "LBNHC":
        raise ValueError("Compressor DeepSeek MLA cache requires LBNHC")
    if any(t.host_resident for t in config.kv_cache_tensors):
        raise ValueError("Compressor DeepSeek does not support host KV pools")
    specs, _ = _layer_specs(config)
    for spec in specs.values():
        if not isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec)):
            raise TypeError("Compressor DeepSeek requires MLA cache specs only")
        if spec.num_kv_heads != 1 or spec.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("Unsupported Compressor DeepSeek cache dtype or heads")
    # No block subdivision: the external attention/compressor kernels address
    # the scheduler's manager block IDs and account for tokens_per_state.
    managers = allocate_kv_cache(config, device, layout, kernel_block_sizes=None)
    planes = []
    for name, view in managers.items():
        spec = specs[name]
        if (
            view.ndim != 4
            or view.shape[1] != 1
            or view.shape[2] != spec.block_size // spec.tokens_per_state
            or view.shape[3] != spec.head_size
        ):
            raise ValueError(f"Unexpected MLA manager view for {name}: {view.shape}")
        planes.append(view[:, 0])
    return managers, _deduplicate_block_planes(planes)


def install_mla_cache_binding():
    from vllm_fl.dispatch.backends.vendor.ascend.worker import model_runner_v2 as runner

    original = runner.GPUModelRunnerFLV2._allocate_and_bind_kv_cache
    if getattr(original, "_compressor_deepseek_mla", False):
        return

    @wraps(original)
    def allocate_and_bind(self, kv_cache_allocation_context=None):
        architectures = self.model_config.hf_config.architectures or []
        if architectures != ["CompressorDeepseekV4ForCausalLM"]:
            return original(self, kv_cache_allocation_context)
        if (
            self.vllm_config.kv_transfer_config is not None
            or self.vllm_config.attention_config.hisparse_config is not None
        ):
            raise ValueError(
                "Compressor DeepSeek does not support KV transfer or HiSparse"
            )
        if any(
            size != group.kv_cache_spec.block_size
            for size, group in zip(
                self.kernel_block_sizes,
                self.kv_cache_config.kv_cache_groups,
                strict=True,
            )
        ):
            raise ValueError(
                "Compressor DeepSeek requires unsplit manager block metadata"
            )
        from vllm_fl.kv_cache.ascend.hybrid import _layer_specs

        context = self.compilation_config.static_forward_context
        planned_specs, _ = _layer_specs(self.kv_cache_config)
        for name, planned in planned_specs.items():
            if name not in context:
                continue
            requested = context[name].get_kv_cache_spec(self.vllm_config)
            # The planner may enlarge blocks, but must preserve each row's
            # logical contents. Reject a lossy group merge before allocating.
            for field in (
                "head_size",
                "num_kv_heads",
                "dtype",
                "tokens_per_state",
                "state_content_bytes",
            ):
                if getattr(planned, field) != getattr(requested, field):
                    raise ValueError(
                        f"DeepSeek cache planner changed {name}.{field}: "
                        f"{getattr(requested, field)} -> {getattr(planned, field)}"
                    )
        with kv_cache_allocation_context or nullcontext():
            managers, planes = allocate_mla_cache(
                self.kv_cache_config,
                self.device,
                self.cache_config.get_resolved_kv_cache_layout(),
            )
        for name, target in runner.get_shared_kv_cache_layers(self.vllm_config).items():
            managers[name] = managers[target]
        runner.bind_kv_cache_to_layers(
            {name: view for name, view in managers.items() if name in context},
            context,
            num_attn_module=1,
            kv_cache_groups=self.kv_cache_config.kv_cache_groups,
        )
        self._ascend_manager_views = managers
        self._ascend_block_planes = planes
        emit(
            "runtime_override",
            operation="deepseek_mla_cache",
            implementation="upstream_shared_manager_views",
            layers=len(managers),
            block_planes=len(planes),
            layout="LBNHC",
        )
        return managers

    allocate_and_bind._compressor_deepseek_mla = True
    runner.GPUModelRunnerFLV2._allocate_and_bind_kv_cache = allocate_and_bind
