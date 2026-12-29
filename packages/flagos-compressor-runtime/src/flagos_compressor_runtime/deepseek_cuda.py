"""Opt-in Compressor checkpoint loading for the stock NVIDIA DeepSeek model.

Keep the installed CUDA attention and generic FusedMoE implementation. Only
checkpoint names, fused HF expert banks, and contiguous group indices need
translation; low-bit layers use CompressorCUDAConfig's native Marlin methods.
Full TP8 qualification is required before this candidate is a supported case.
"""

from importlib.metadata import version

from vllm.model_executor.models.utils import WeightsMapper
from vllm.models.deepseek_v4.nvidia import model as nvidia_model

from .audit import emit
from .deepseek_names import expand_hf_experts, name_rules


def checkpoint_mapper():
    mapper = nvidia_model._make_deepseek_v4_weights_mapper("bf16")
    # Match an original head exactly; do not rewrite canonical lm_head twice.
    mapper.orig_to_new_suffix = {
        key: value
        for key, value in mapper.orig_to_new_suffix.items()
        if key != "head.weight"
    }
    # Normalize HC scale names before the generic FP8 scale suffix rule.
    return WeightsMapper(orig_to_new_regex=name_rules()) | mapper


class CompressorDeepseekV4CUDAForCausalLM(nvidia_model.DeepseekV4ForCausalLM):
    hf_to_vllm_mapper = checkpoint_mapper()

    def __init__(self, *, vllm_config, prefix=""):
        if version("vllm-plugin-fl") != "0.5.0.dev0+g4856534":
            raise RuntimeError("DeepSeek CUDA requires the locked official FL wheel")
        if (
            not vllm_config.model_config.enforce_eager
            or not 1 <= vllm_config.model_config.max_model_len <= 4096
            or vllm_config.parallel_config.enable_expert_parallel
            or vllm_config.speculative_config is not None
        ):
            raise ValueError(
                "DeepSeek CUDA candidate requires eager TP, context <=4096, no speculation"
            )
        if vllm_config.quant_config is not None:
            if (
                vllm_config.quant_config.get_name() != "flagos_compressor_cuda"
                or vllm_config.kernel_config.linear_backend != "marlin"
                or vllm_config.kernel_config.moe_backend != "marlin"
            ):
                raise ValueError(
                    "Quantized DeepSeek CUDA requires Compressor native Marlin linear/MoE"
                )
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        # The parent chooses its mapper from expert_dtype during construction.
        self.hf_to_vllm_mapper = type(self).hf_to_vllm_mapper
        emit(
            "runtime_override",
            operation="deepseek_cuda_checkpoint_loader",
            implementation="stock_nvidia_model_with_compressor_name_mapping",
            tensor_parallel_size=vllm_config.parallel_config.tensor_parallel_size,
            max_model_len=vllm_config.model_config.max_model_len,
        )

    def load_weights(self, weights):
        return super().load_weights(expand_hf_experts(weights))
