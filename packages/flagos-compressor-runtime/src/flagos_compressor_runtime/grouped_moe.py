"""Eager INT4/INT8 MoE using the locked CANN grouped weight-only GEMM.

Only routing and activations are gathered. Expert weights stay signed packed
INT4 or INT8 throughout inference; batches contain at most 128 active experts,
the native operator's weight-list limit. INT8 group-128 uses per-channel
native products for each K group and accumulates their outputs in FP32.
"""

import torch
import torch.nn.functional as F


def _native_matmul(x, weights, scales, counts):
    import torch_npu

    if len(weights) == 1:
        # CANN interprets a one-element weight list as one expert bank, so it
        # requires the leading expert dimension even for a singleton batch.
        weights = [weights[0].unsqueeze(0)]
        scales = [scales[0].unsqueeze(0)]
    # The symmetric packed representation has zero antiquant offsets. CANN
    # requires this argument even though per-expert weight GEMM can omit it.
    offset = torch.zeros_like(scales[0])
    return torch_npu.npu_grouped_matmul(
        [x.contiguous()],
        weights,
        antiquant_scale=scales,
        antiquant_offset=[offset] * len(weights),
        group_list=counts,
        split_item=3,
        group_type=0,
        group_list_type=0,
        output_dtype=x.dtype,
    )[0]


def _matmul(x, weights, scales, counts):
    if all(w.dtype == torch.int32 for w in weights):
        if any(w.storage_offset() != 0 for w in weights):
            raise ValueError(
                "Grouped INT4 GEMM requires independent signed packed weights"
            )
        return _native_matmul(x, weights, scales, counts)
    if not all(w.dtype == torch.int8 for w in weights):
        raise ValueError("Grouped MoE requires homogeneous signed INT4 or INT8 weights")
    k, n = weights[0].shape
    if (
        k % 128
        or any(tuple(w.shape) != (k, n) for w in weights)
        or any(tuple(s.shape) != (k // 128, n) for s in scales)
    ):
        raise ValueError("Grouped INT8 requires uniform group-128 matrices")
    # The locked CANN grouped INT8 operator accepts only per-channel scales.
    # Split the K reduction at the checkpoint's existing group boundaries;
    # no weight requantization, float expansion, or new activation quantization.
    # Unlike packed INT4, native INT8 correctly handles nonzero slice offsets.
    # BF16 grouped INT8 products in the locked operator exceeded the independent
    # clamped-MoE oracle tolerance. FP16 intermediates retain more mantissa bits;
    # keep the checkpoint's scales and accumulate K groups in FP32. Refuse a
    # cast outside FP16's representable range instead of silently overflowing.
    native_x = x.to(torch.float16)
    original_scales = torch.stack(scales)
    native_scales = original_scales.to(torch.float16)
    if not bool(torch.isfinite(native_x).all()):
        raise ValueError("Grouped INT8 activation exceeds finite FP16 range")
    if not bool(torch.isfinite(native_scales).all()) or bool(
        ((original_scales != 0) & (native_scales == 0)).any()
    ):
        raise ValueError("Grouped INT8 scale overflows or underflows FP16")
    result = x.new_zeros((x.shape[0], n), dtype=torch.float32)
    for group in range(k // 128):
        section = slice(group * 128, (group + 1) * 128)
        partial = _native_matmul(
            native_x[:, section],
            [w[section] for w in weights],
            [native_scales[expert, group] for expert in range(len(weights))],
            counts,
        )
        result.add_(partial.float())
    result = result.to(x.dtype)
    if not bool(torch.isfinite(result).all()):
        raise ValueError("Grouped INT8 FP16 product overflowed")
    return result


def grouped_moe(layer, x, topk_weights, topk_ids, swiglu_limit):
    import torch_npu

    tokens, top_k = topk_ids.shape
    result = x.new_zeros((tokens, x.shape[-1]), dtype=torch.float32)
    if tokens == 0:
        return result.to(x.dtype)
    num_experts = len(layer.w13_qweight)
    valid = (topk_ids >= 0) & (topk_ids < num_experts)
    # Match stock FL's treatment of padded routes: make the permutation total,
    # give invalid slots zero probability, and clear wholly padded NaN inputs.
    native_ids = topk_ids.masked_fill(~valid, 0).to(torch.int32)
    native_input = x.masked_fill(~valid.any(dim=-1, keepdim=True), 0)
    native_weights = topk_weights.masked_fill(~valid, 0)
    # Calling the native router also avoids FlagGems' global argsort override,
    # which fails compilation for this flattened routing shape in the lock.
    routed, order, expert_counts, _ = torch_npu.npu_moe_init_routing_v2(
        native_input,
        native_ids,
        active_num=tokens * top_k,
        expert_num=num_experts,
        expert_tokens_num_type=1,
        expert_tokens_num_flag=True,
        active_expert_range=[0, num_experts],
        quant_mode=-1,
        row_idx_type=1,
    )
    counts = expert_counts.cpu().tolist()
    active = [expert for expert, count in enumerate(counts) if count]
    # row_idx_type=1 maps each sorted row to the original token-major slot.
    order = order.long()
    rows = order // top_k
    routes = native_weights.reshape(-1)[order].float().unsqueeze(-1)
    position = 0
    for start in range(0, len(active), 128):
        experts = active[start : start + 128]
        sizes = [counts[expert] for expert in experts]
        end = position + sum(sizes)
        selected_rows = rows[position:end]
        route = routes[position:end]
        selected = routed[position:end]
        if layer.apply_router_weight_on_input:
            selected = (selected.float() * route).to(x.dtype)
        group_list = torch.tensor(sizes, device=x.device, dtype=torch.int64).cumsum(0)
        gate_up = _matmul(
            selected,
            [layer.w13_qweight[e] for e in experts],
            [layer.w13_scales[e] for e in experts],
            group_list,
        )
        gate, up = gate_up.float().chunk(2, dim=-1)
        if swiglu_limit is not None:
            gate = gate.clamp(max=swiglu_limit)
            up = up.clamp(-swiglu_limit, swiglu_limit)
        hidden = (F.silu(gate) * up).to(x.dtype)
        output = _matmul(
            hidden,
            [layer.w2_qweight[e] for e in experts],
            [layer.w2_scales[e] for e in experts],
            group_list,
        ).float()
        if not layer.apply_router_weight_on_input:
            output = output * route
        # Keep the same native FP32 row accumulation used by eager MoE.
        # Generic index_add_ faults during full-model grouped warmup in the
        # locked environment. This operator fixes dim=0 and uses alpha=1.
        torch.ops.npu._npu_index_add_(result, selected_rows, output)
        position = end
    return result.to(x.dtype)
