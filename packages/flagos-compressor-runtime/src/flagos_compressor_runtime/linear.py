import torch
from torch import nn
from vllm.model_executor.layers.linear import (
    LinearMethodBase,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.parameter import PackedvLLMParameter, GroupQuantScaleParameter

from .packing import repack, weight_matmul
from .audit import emit


@register_weight_loader_v2_supported_method
class CompressorNPULinearMethod(LinearMethodBase):
    def __init__(self, scheme, prefix):
        self.scheme = scheme
        self.prefix = prefix
        self._executed = False

    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **extra_weight_attrs,
    ):
        k, n = input_size_per_partition, sum(output_partition_sizes)
        factor = 32 // self.scheme.bits
        if k % 128 or any(size % 32 for size in output_partition_sizes):
            raise ValueError(
                f"TP partition/fused output alignment unsupported: {self.prefix}, K={k}, N={output_partition_sizes}"
            )
        loader = extra_weight_attrs["weight_loader"]
        layer.register_parameter(
            "qweight",
            PackedvLLMParameter(
                data=torch.zeros(k // factor, n, dtype=torch.int32),
                input_dim=0,
                output_dim=1,
                packed_dim=0,
                packed_factor=factor,
                weight_loader=loader,
            ),
        )
        layer.register_parameter(
            "qzeros",
            PackedvLLMParameter(
                data=torch.zeros(k // 128, n // factor, dtype=torch.int32),
                input_dim=0,
                output_dim=1,
                packed_dim=1,
                packed_factor=factor,
                weight_loader=loader,
            ),
        )
        layer.register_parameter(
            "scales",
            GroupQuantScaleParameter(
                data=torch.zeros(k // 128, n, dtype=params_dtype),
                input_dim=0,
                output_dim=1,
                weight_loader=loader,
            ),
        )

    def process_weights_after_loading(self, layer):
        device = layer.qweight.device
        if device.type != "npu":
            raise RuntimeError("Expected NPU post-load processing")
        # Native AutoRound legitimately exports signed scales.
        if not (torch.isfinite(layer.scales).all() and (layer.scales != 0).all()):
            raise ValueError(
                f"Missing/nonfinite scale values after loading: {self.prefix}"
            )
        weight, scales = repack(
            layer.qweight, layer.qzeros, layer.scales, self.scheme.bits
        )
        layer.qweight = nn.Parameter(weight.to(device), requires_grad=False)
        layer.scales = nn.Parameter(scales.to(device), requires_grad=False)
        del layer.qzeros
        emit(
            "loaded",
            module=self.prefix,
            bits=self.scheme.bits,
            group_size=128,
            kernel="npu_weight_quant_batchmatmul",
            resident_bytes=weight.numel() * weight.element_size()
            + scales.numel() * scales.element_size(),
            float_weight_resident=False,
            source_modules=self.source_modules,
        )

    def apply(self, layer, x, bias=None):
        result = weight_matmul(x, layer.qweight, layer.scales, bias=bias)
        if not self._executed:
            emit(
                "executed",
                module=self.prefix,
                bits=self.scheme.bits,
                kernel="npu_weight_quant_batchmatmul",
            )
            self._executed = True
        return result
