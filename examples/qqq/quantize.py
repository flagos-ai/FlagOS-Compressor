"""Run a small, deterministic QQQ W4A8 calibration without downloading a model."""

import torch
from flagos_compressor.quantizers.qqq import (
    QQQProjection,
    quantize_qqq,
    search_qqq_scale,
)


def main():
    rng = torch.Generator().manual_seed(42)
    inputs = torch.randn(64, 256, generator=rng).bfloat16()
    inputs[:, 0] *= 16
    projections = [
        QQQProjection(
            torch.randn(32, 256, generator=rng).bfloat16(),
            inputs,
            input_partitions=(1, 2),
            bank=name,
        )
        for name in ("gate", "up")
    ]
    smooth = search_qqq_scale(projections, group_size=128)
    for projection in projections:
        result = quantize_qqq(projection, smooth=smooth, group_size=128)
        print(
            projection.bank,
            "packed shape",
            tuple(result.packed.qweight.shape),
            "group scales",
            tuple(result.packed.scales.shape),
            "Hessian dtype",
            result.hessian_dtype,
        )


if __name__ == "__main__":
    main()
