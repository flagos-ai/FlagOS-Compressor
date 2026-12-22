"""Run python examples/autoround/quantize.py --scheme W4A8 on CPU, or add --device cuda.

For decoder-block calibration use examples/recipes/autoround-w4a8.yaml.
For A8, enable dynamic symmetric per-token INT8 in the inference backend.
"""

import argparse

import torch

from flagos_compressor.quantizers.autoround import quantize_autoround


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--scheme", default="W4A8", help="W4A8, W4A16, W8A8 or W8A16")
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--iters", type=int, default=200)
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(42)
    # Replace these with the projection weight and its captured calibration rows.
    weight = torch.randn(32, 256, generator=generator).to(args.device, torch.bfloat16)
    inputs = torch.randn(64, 256, generator=generator).to(args.device, torch.bfloat16)
    # Alternatively pass bits=4 and activation_bits=8 instead of scheme="W4A8".
    result = quantize_autoround(
        weight, inputs, scheme=args.scheme, group_size=args.group_size, iters=args.iters
    )
    print(f"W{result.bits}A{result.activation_bits} G{result.group_size}")
    packed = result.pack()
    for name in ("qweight", "qzeros", "scales", "g_idx"):
        tensor = getattr(packed, name)
        print(name, tuple(tensor.shape), tensor.dtype)


if __name__ == "__main__":
    main()
