"""Opt-in CUDA adapter for the same validated Compressor GPTQ ABI.

Only native Marlin W4/W8 A16 execution is accepted. All schema, calibration,
fusion and source-coverage checks are shared with the NPU adapter. Stock FL
registrations and vLLM's ordinary GPTQ behavior are never changed.
"""

from importlib.metadata import version

import torch
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import WNA16MoEBackend
from vllm.model_executor.layers.linear import register_weight_loader_v2_supported_method
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.auto_gptq import (
    AutoGPTQConfig, AutoGPTQLinearMethod, AutoGPTQMoEMethod,
)
from vllm.model_executor.kernels.linear.mixed_precision.marlin import MarlinLinearKernel

from .audit import emit
from .vllm import CompressorNPUConfig

METHOD = "flagos_compressor_cuda"
_registered = False


def native_config(scheme):
    return AutoGPTQConfig(
        weight_bits=scheme.bits, group_size=scheme.group_size, desc_act=False,
        is_sym=True, lm_head_quantized=False, dynamic={}, full_config={},
    )


class _Audit:
    def _init_audit(self, scheme, prefix):
        self.scheme, self.prefix = scheme, prefix
        self._executed = False

    def _loaded(self, layer, weights, scales, kernel):
        if any(getattr(layer, name).dtype != torch.int32
               or getattr(layer, name).device.type != "cuda" for name in weights):
            raise ValueError(f"Expected resident CUDA packed integer weights: {self.prefix}")
        if any(not (torch.isfinite(getattr(layer, name)).all()
                    and (getattr(layer, name) != 0).all()) for name in scales):
            raise ValueError(f"Missing/nonfinite scales: {self.prefix}")
        if any(p.is_floating_point() for name, p in layer.named_parameters(recurse=False)
               if name == "weight" or name.endswith(("_weight", "qweight"))):
            raise ValueError(f"Unexpected resident floating weight: {self.prefix}")
        self.audit_kernel = kernel
        # named_parameters removes aliases such as w13_weight/w13_qweight.
        resident = sum(p.numel() * p.element_size()
                       for p in layer.parameters(recurse=False))
        emit("loaded", module=self.prefix, bits=self.scheme.bits,
             group_size=self.scheme.group_size, kernel=kernel,
             resident_bytes=resident, float_weight_resident=False,
             source_modules=self.source_modules)

    def _executed_once(self):
        if not self._executed:
            emit("executed", module=self.prefix, bits=self.scheme.bits,
                 kernel=self.audit_kernel)
            self._executed = True


@register_weight_loader_v2_supported_method
class CompressorCUDALinearMethod(_Audit, AutoGPTQLinearMethod):
    def __init__(self, scheme, prefix):
        super().__init__(native_config(scheme))
        self._init_audit(scheme, prefix)

    def create_weights(self, *args, **kwargs):
        super().create_weights(*args, **kwargs)
        if not isinstance(self.kernel, MarlinLinearKernel):
            raise ValueError("Compressor CUDA requires --linear-backend marlin")

    def process_weights_after_loading(self, layer):
        # Check scales before padding: Marlin may append zero scale rows/columns.
        if not (torch.isfinite(layer.scales).all() and (layer.scales != 0).all()):
            raise ValueError(f"Missing/nonfinite scales: {self.prefix}")
        super().process_weights_after_loading(layer)
        self._loaded(layer, ["qweight"], [], "marlin_gemm")

    def apply(self, *args, **kwargs):
        result = super().apply(*args, **kwargs)
        self._executed_once()
        return result


class CompressorCUDAMoEMethod(_Audit, AutoGPTQMoEMethod):
    def __init__(self, scheme, moe, prefix):
        super().__init__(native_config(scheme), moe)
        self._init_audit(scheme, prefix)
        if self.wna16_moe_backend != WNA16MoEBackend.MARLIN:
            raise ValueError("Compressor CUDA requires --moe-backend marlin")

    def create_weights(self, layer, num_experts, hidden_size,
                       intermediate_size_per_partition, params_dtype, **extra_weight_attrs):
        if hidden_size % 128 or intermediate_size_per_partition % 128:
            raise ValueError("Compressor CUDA MoE requires group-aligned TP partitions")
        super().create_weights(layer, num_experts, hidden_size,
                               intermediate_size_per_partition, params_dtype, **extra_weight_attrs)

    def process_weights_after_loading(self, layer):
        for name in ("w13_scales", "w2_scales"):
            value = getattr(layer, name)
            if not (torch.isfinite(value).all() and (value != 0).all()):
                raise ValueError(f"Missing/nonfinite expert scales: {self.prefix}")
        # vLLM 0.32 selects w13's scale permutation using intermediate K,
        # although gate/up reduce over hidden K. This chooses the wrong
        # permutation when one of those dimensions is exactly one group
        # (e.g. hidden=256, intermediate/TP=128). Retain only the small scale
        # tensor and correct its permutation without changing packed weights.
        group = self.scheme.group_size
        fix_w13 = (group < layer.hidden_size) != (group < layer.intermediate_size_per_partition)
        original = layer.w13_scales.detach().clone() if fix_w13 else None
        super().process_weights_after_loading(layer)
        if original is not None:
            from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_moe_permute_scales

            corrected = marlin_moe_permute_scales(
                original, size_k=layer.hidden_size, size_n=original.shape[2], group_size=group,
            )
            # The quant config/kernel already references this parameter.
            # Update its storage in place to preserve that reference.
            layer.w13_scales.data.copy_(corrected)
        self._loaded(layer, ["w13_qweight", "w2_qweight"], [], "moe_wna16_marlin_gemm")

    def apply(self, *args, **kwargs):
        result = super().apply(*args, **kwargs)
        self._executed_once()
        return result

    def apply_monolithic(self, *args, **kwargs):
        result = super().apply_monolithic(*args, **kwargs)
        self._executed_once()
        return result


class CompressorCUDAConfig(CompressorNPUConfig):
    @classmethod
    def get_name(cls):
        return METHOD

    @classmethod
    def get_min_capability(cls):
        return 75

    def _make_method(self, layer, scheme, prefix):
        if isinstance(layer, RoutedExperts):
            return CompressorCUDAMoEMethod(scheme, layer.moe_config, prefix)
        return CompressorCUDALinearMethod(scheme, prefix)


def register_config():
    global _registered
    if _registered:
        return
    from vllm.platforms import current_platform

    if version("vllm").split("+")[0] != "0.32.0":
        raise RuntimeError("Compressor CUDA adapter requires vLLM 0.32.0")
    if not current_platform.is_cuda() or not type(current_platform).__module__.startswith("vllm_fl."):
        raise RuntimeError("Compressor CUDA adapter requires the stock FL NVIDIA platform")
    register_quantization_config(METHOD)(CompressorCUDAConfig)
    _registered = True
    emit("registered", vllm=version("vllm"), fl=version("vllm-plugin-fl"), platform="cuda")
