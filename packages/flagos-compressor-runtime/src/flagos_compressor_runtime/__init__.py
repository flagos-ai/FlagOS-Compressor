"""Opt-in runtime; importing this package does not import vLLM or torch-npu."""

__version__ = "0.1.0"


def register():
    import os

    # vLLM loads all installed entry points when VLLM_PLUGINS is unset.
    # Installing this optional package alone must not change other workloads.
    enabled = {s.strip() for s in os.getenv("VLLM_PLUGINS", "").split(",")}
    if "flagos_compressor" not in enabled:
        return
    if "fl" not in enabled:
        raise RuntimeError("Use VLLM_PLUGINS=fl,flagos_compressor")
    from vllm.platforms import current_platform

    if current_platform.device_type == "cuda":
        from .cuda import register_config

        from vllm import ModelRegistry

        ModelRegistry.register_model(
            "CompressorDeepseekV4CUDAForCausalLM",
            "flagos_compressor_runtime.deepseek_cuda:CompressorDeepseekV4CUDAForCausalLM",
        )
    elif (
        current_platform.device_type == "npu"
        and os.getenv("VLLM_FL_PLATFORM") == "ascend"
    ):
        from .vllm import register_config

        # A distinct architecture avoids depending on FL plugin load order.
        # Select explicitly with --hf-overrides only for the DeepSeek case.
        from vllm import ModelRegistry

        ModelRegistry.register_model(
            "CompressorDeepseekV4ForCausalLM",
            "flagos_compressor_runtime.deepseek:CompressorDeepseekV4ForCausalLM",
        )
        fast_gdn = os.getenv("FLAGOS_COMPRESSOR_NPU_FAST_GDN", "0") == "1"
        fp32_solve = os.getenv("FLAGOS_COMPRESSOR_NPU_GDN_FP32_SOLVE", "0") == "1"
        host_solve = os.getenv("FLAGOS_COMPRESSOR_NPU_GDN_HOST_SOLVE", "0") == "1"
        if sum((fast_gdn, fp32_solve, host_solve)) > 1:
            raise RuntimeError("Select only one optional GDN implementation")
        if os.getenv("FLAGOS_COMPRESSOR_NPU_OFFLOAD_SWAP", "0") == "1":
            from .offload_swap import enable

            enable()
        if fast_gdn:
            from .gdn import enable_fast_prefill

            enable_fast_prefill()
        if fp32_solve:
            from .gdn_fp32 import enable_fp32_prefill_solve

            enable_fp32_prefill_solve()
        if host_solve:
            from .gdn_host import enable_host_prefill_solve

            enable_host_prefill_solve()
    else:
        raise RuntimeError(
            "Compressor requires FL NVIDIA CUDA or FL Ascend (VLLM_FL_PLATFORM=ascend)"
        )
    register_config()
