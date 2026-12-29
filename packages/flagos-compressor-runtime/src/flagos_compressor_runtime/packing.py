"""GPTQ unsigned K packing -> Ascend signed N packing, without requantization."""

import torch


def unpack_columns(packed, bits):
    factor = 32 // bits
    shifts = torch.arange(factor, device=packed.device, dtype=torch.int64) * bits
    return (
        ((packed.to(torch.int64).unsqueeze(-1) >> shifts) & ((1 << bits) - 1))
        .flatten(-2)
        .to(torch.int32)
    )


def unpack_rows(packed, bits):
    return unpack_columns(packed.t().contiguous(), bits).t().contiguous()


def repack(qweight, qzeros, scales, bits):
    """Return signed packed weight [K,N/8] (W4) or int8 [K,N] (W8).

    Conversion is performed on CPU once per local matrix, bounding temporary
    NPU memory. The inference path never materializes float model weights.
    """
    qweight = qweight.cpu()
    qzeros = qzeros.cpu()
    scales = scales.cpu().contiguous()
    midpoint = 1 << (bits - 1)
    zeros = (unpack_columns(qzeros, bits) + 1) & ((1 << bits) - 1)
    if not torch.all(zeros == midpoint):
        raise ValueError("Only symmetric GPTQ zero points are supported")
    codes = unpack_rows(qweight, bits) - midpoint
    if bits == 8:
        return codes.to(torch.int8).contiguous(), scales
    if bits != 4:
        raise ValueError("Expected 4 or 8 bits")
    groups = (codes.to(torch.int64) & 15).reshape(codes.shape[0], -1, 8)
    shifts = torch.arange(8, dtype=torch.int64) * 4
    packed = (groups << shifts).sum(-1).to(torch.int32)
    return packed.contiguous(), scales


def weight_matmul(x, weight, scales, group_size=128, bias=None):
    import torch_npu

    if x.device.type != "npu":
        raise RuntimeError("NPU runtime requires actual NPU tensors")
    if weight.dtype == torch.int32 and weight.storage_offset() != 0:
        raise ValueError("CANN 9.0 packed INT4 weights require storage_offset=0")
    original = x.shape
    output = torch_npu.npu_weight_quant_batchmatmul(
        x.reshape(-1, original[-1]).contiguous(),
        weight,
        scales,
        # After row-parallel sharding K can equal one group. CANN requires
        # group_size < K; the equivalent one-row scale is per-channel.
        antiquant_group_size=0 if scales.shape[0] == 1 else group_size,
    )
    if bias is not None:
        output = output + bias
    return output.reshape(*original[:-1], scales.shape[-1])
