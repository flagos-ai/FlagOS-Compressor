"""Run with python examples/autoround/w4a8.py on CPU, or add --device cuda.

For decoder-block calibration use examples/recipes/autoround-w4a8.yaml.
GPTQ describes the packed weights. Enable dynamic symmetric per-token INT8
in the inference backend as well.
"""

import argparse

import torch

from flagos_compressor.quantizers.autoround_w4a8 import autoround_w4a8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(42)
    # Replace these with the projection weight and its captured calibration rows.
    weight = torch.randn(32, 256, generator=generator).to(args.device, torch.bfloat16)
    inputs = torch.randn(64, 256, generator=generator).to(args.device, torch.bfloat16)
    packed = autoround_w4a8(weight, inputs, group_size=128, iters=200)
    for name in ("qweight", "qzeros", "scales", "g_idx"):
        tensor = getattr(packed, name)
        print(name, tuple(tensor.shape), tensor.dtype)


if __name__ == "__main__":
    main()
