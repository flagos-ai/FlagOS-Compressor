"""Eager TP-only MoE adapter. Routing/communication remain owned by stock FL."""

import os

import torch
from torch import nn
import torch.nn.functional as F
from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase, FusedMoEQuantConfig
from vllm.model_executor.utils import set_weight_attrs

from .packing import repack, weight_matmul
from .audit import emit


def expert_routes(topk_ids):
    """Group integer routing metadata without device-side dynamic nonzero.

    The eager path already synchronizes active expert IDs to the host. Sort the
    small routing table there, preserving row-major order within each expert,
    then copy all row/slot indices to the device together. Model activations,
    routing weights and packed expert weights remain on their original devices.
    """
    ids = topk_ids.cpu().reshape(-1)
    experts, counts = torch.unique(ids, sorted=True, return_counts=True)
    order = torch.argsort(ids, stable=True)
    width = topk_ids.shape[1]
    positions = torch.stack((order // width, order % width)).to(topk_ids.device)
    return zip(experts.tolist(), positions.split(counts.tolist(), dim=1))


class CompressorNPUMoEMethod(FusedMoEMethodBase):
    def __init__(self, scheme, moe, prefix):
        super().__init__(moe)
        self.scheme = scheme
        self.prefix = prefix
        self._executed = False
        self.grouped_int4 = (
            scheme.bits == 4
            and os.environ.get("FLAGOS_COMPRESSOR_NPU_GROUPED_MOE") == "1"
        )
        self.grouped_int8 = (
            scheme.bits == 8
            and os.environ.get("FLAGOS_COMPRESSOR_NPU_GROUPED_MOE") == "1"
        )
        self.kernel = (
            "npu_grouped_matmul_int4"
            if self.grouped_int4
            else (
                "npu_grouped_matmul_int8_k_groups"
                if self.grouped_int8
                else "npu_weight_quant_batchmatmul_per_expert"
            )
        )
        if moe.moe_parallel_config.use_ep or moe.has_bias:
            raise ValueError(
                "Initial Compressor NPU profile supports bias-free TP MoE, EP disabled"
            )
        if moe.activation.value != "silu" or moe.w13_num_shards != 2:
            raise ValueError("Initial Compressor NPU profile supports SwiGLU MoE only")

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **extra_weight_attrs,
    ):
        e, h, i = num_experts, hidden_size, intermediate_size_per_partition
        if h % 128 or i % 128:
            raise ValueError(f"MoE TP partition must align to group 128: {h}, {i}")
        factor = 32 // self.scheme.bits
        attrs = {
            "weight_loader": extra_weight_attrs["weight_loader"],
            "quant_method": "group",
            "is_transposed": True,
        }
        for stem, k, n in (("w13", h, 2 * i), ("w2", i, h)):
            for suffix, shape, dtype in (
                ("qweight", (e, k // factor, n), torch.int32),
                ("qzeros", (e, k // 128, n // factor), torch.int32),
                ("scales", (e, k // 128, n), params_dtype),
            ):
                param = nn.Parameter(
                    torch.zeros(shape, dtype=dtype), requires_grad=False
                )
                set_weight_attrs(param, attrs)
                layer.register_parameter(stem + "_" + suffix, param)

    def process_weights_after_loading(self, layer):
        for stem in ("w13", "w2"):
            packed = getattr(layer, stem + "_qweight")
            zeros = getattr(layer, stem + "_qzeros")
            scales = getattr(layer, stem + "_scales")
            if not (torch.isfinite(scales).all() and (scales != 0).all()):
                raise ValueError(
                    f"Missing expert/scale after loading: {self.prefix}.{stem}"
                )
            target = nn.ParameterList()
            target_device = (
                "cpu"
                if stem in getattr(layer, "_compressor_cpu_qweight_stems", set())
                else packed.device
            )
            for expert in range(packed.shape[0]):
                weight, _ = repack(
                    packed[expert], zeros[expert], scales[expert], self.scheme.bits
                )
                # CANN 9.0 INT4 GEMM misinterprets nonzero storage offsets
                # in slices of a packed expert bank. Allocate each packed
                # expert once at load time; never clone weights per token.
                target.append(
                    nn.Parameter(weight.to(target_device), requires_grad=False)
                )
            delattr(layer, stem + "_qweight")
            layer.add_module(stem + "_qweight", target)
            delattr(layer, stem + "_qzeros")
        emit(
            "loaded",
            module=self.prefix,
            bits=self.scheme.bits,
            group_size=128,
            kernel=self.kernel,
            resident_bytes=sum(
                p.numel() * p.element_size() for p in layer.parameters()
            ),
            float_weight_resident=False,
            packed_weight_storage_devices=sorted(
                {
                    p.device.type
                    for stem in ("w13", "w2")
                    for p in getattr(layer, stem + "_qweight")
                }
            ),
            source_modules=self.source_modules,
        )

    def get_fused_moe_quant_config(self, layer):
        # This adapter owns packed weights; vLLM only needs activation/routing metadata.
        return FusedMoEQuantConfig.make()

    def apply(
        self,
        layer,
        x,
        topk_weights,
        topk_ids,
        shared_experts=None,
        shared_experts_input=None,
    ):
        if getattr(layer, "expert_map", None) is not None:
            raise ValueError("Expert parallelism is outside the initial profile")
        tokens = topk_ids.shape[0]
        if tokens == 0:
            return x.new_empty((0, x.shape[-1]))
        if self.grouped_int4 or self.grouped_int8:
            from .grouped_moe import grouped_moe

            result = grouped_moe(
                layer, x, topk_weights, topk_ids, self.moe.swiglu_limit
            )
            self._emit_execution()
            return result
        result = x.new_zeros((tokens, x.shape[-1]), dtype=torch.float32)
        # Bounded eager path: invoke the native low-bit GEMM only for active
        # experts. No full-precision weight expansion or silent BF16 fallback.
        for expert, positions in expert_routes(topk_ids):
            rows, slots = positions.unbind(0)
            selected = x[rows]
            route = topk_weights[rows, slots].float().unsqueeze(-1)
            if layer.apply_router_weight_on_input:
                selected = (selected.float() * route).to(x.dtype)
            gate_up = weight_matmul(
                selected, layer.w13_qweight[expert], layer.w13_scales[expert]
            )
            gate, up = gate_up.float().chunk(2, dim=-1)
            if self.moe.swiglu_limit is not None:
                gate = gate.clamp(max=self.moe.swiglu_limit)
                up = up.clamp(-self.moe.swiglu_limit, self.moe.swiglu_limit)
            hidden = (F.silu(gate) * up).to(x.dtype)
            out = weight_matmul(
                hidden, layer.w2_qweight[expert], layer.w2_scales[expert]
            ).float()
            if not layer.apply_router_weight_on_input:
                out = out * route
            # Keep FP32 row accumulation on the native NPU operator. The image's
            # FlagGems index_add_ kernel faults in full Qwen35 warmup. This API
            # fixes dim=0; MoE uses its qualified default alpha=1 only.
            torch.ops.npu._npu_index_add_(result, rows, out)
        self._emit_execution()
        return result.to(x.dtype)

    def _emit_execution(self):
        if not self._executed:
            emit(
                "executed",
                module=self.prefix,
                bits=self.scheme.bits,
                kernel=self.kernel,
            )
            self._executed = True
