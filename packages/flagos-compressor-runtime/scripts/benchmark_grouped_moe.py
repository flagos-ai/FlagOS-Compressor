"""Compare native per-expert/grouped execution at release-model TP shapes.
Shared device: this diagnostic is not a formal isolated model benchmark.
"""

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from types import SimpleNamespace
import torch
import torch_npu  # noqa: F401 - register the native NPU backend
from flagos_compressor_runtime.moe import CompressorNPUMoEMethod
from flagos_compressor_runtime.contract import Scheme


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--bits", type=int, choices=(4, 8), default=4)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.repetitions < 1:
        raise ValueError("At least one measured repetition is required")
    torch.set_num_threads(4)
    torch.npu.set_device(args.device)
    torch.manual_seed(42)
    config = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(use_ep=False),
        has_bias=False,
        activation=SimpleNamespace(value="silu"),
        w13_num_shards=2,
        swiglu_limit=None,
    )
    records = []
    shapes = [("Qwen3.6-35B-A3B", 2048, 256, 8, 2)]
    if args.bits == 4:
        shapes.append(("DeepSeek-V4-Flash", 4096, 256, 6, 8))
    for label, h, i, topk, tp in shapes:
        layer = torch.nn.Module()
        layer.expert_map = None
        layer.apply_router_weight_on_input = False
        for stem, k, n in [("w13", h, 2 * i), ("w2", i, h)]:
            layer.add_module(
                stem + "_qweight",
                torch.nn.ParameterList(
                    [
                        torch.nn.Parameter(
                            torch.randint(
                                -(2**31) if args.bits == 4 else -128,
                                2**31 - 1 if args.bits == 4 else 128,
                                (k, n // 8 if args.bits == 4 else n),
                                dtype=torch.int32 if args.bits == 4 else torch.int8,
                            ).npu(),
                            requires_grad=False,
                        )
                        for _ in range(256)
                    ]
                ),
            )
            layer.register_parameter(
                stem + "_scales",
                torch.nn.Parameter(
                    (
                        (torch.rand(256, k // 128, n) * 0.01 + 0.01)
                        / (1 if args.bits == 4 else 16)
                    )
                    .bfloat16()
                    .npu(),
                    requires_grad=False,
                ),
            )
        methods = {}
        for grouped in (False, True):
            os.environ["FLAGOS_COMPRESSOR_NPU_GROUPED_MOE"] = str(int(grouped))
            methods[grouped] = CompressorNPUMoEMethod(
                Scheme(args.bits, 128), config, "benchmark.experts"
            )
            methods[grouped].source_modules = []
        for tokens in (1, 32, 256):
            x = torch.randn(tokens, h).bfloat16().npu()
            ids = torch.rand(tokens, 256).argsort(-1)[:, :topk].int().npu()
            routes = torch.rand(tokens, topk).npu()
            routes /= routes.sum(-1, keepdim=True)
            outputs = {}
            elapsed = {False: [], True: []}
            with torch.no_grad():
                for mode in (False, True):
                    outputs[mode] = methods[mode].apply(layer, x, routes, ids)
                torch.npu.synchronize()
                for repeat in range(args.repetitions):
                    for mode in ((False, True) if repeat % 2 == 0 else (True, False)):
                        torch.npu.synchronize()
                        start = time.perf_counter()
                        methods[mode].apply(layer, x, routes, ids)
                        torch.npu.synchronize()
                        elapsed[mode].append(time.perf_counter() - start)
            error = float(
                (outputs[True].float() - outputs[False].float()).norm()
                / outputs[False].float().norm()
            )
            assert error < 0.015
            active = int(ids.unique().numel())
            record = dict(
                model_shape=label,
                bits=args.bits,
                tp=tp,
                experts=256,
                hidden=h,
                local_intermediate=i,
                top_k=topk,
                tokens=tokens,
                active_experts=active,
                packed_bytes=sum(
                    w.numel() * w.element_size()
                    for name in ("w13_qweight", "w2_qweight")
                    for w in getattr(layer, name)
                ),
                relative_error_vs_per_expert=error,
                per_expert_seconds=elapsed[False],
                grouped_seconds=elapsed[True],
                per_expert_median_seconds=statistics.median(elapsed[False]),
                grouped_median_seconds=statistics.median(elapsed[True]),
                native_per_expert_gemm_calls=2 * active,
                native_grouped_gemm_calls=(
                    (2 if args.bits == 4 else (h + i) // 128) * ((active + 127) // 128)
                ),
            )
            record["median_speed_ratio"] = (
                record["per_expert_median_seconds"] / record["grouped_median_seconds"]
            )
            records.append(record)
            print(json.dumps(record), flush=True)
        del layer, methods, outputs, x, ids, routes
        torch.npu.empty_cache()
    args.output.write_text(
        json.dumps(
            dict(
                scope="Synthetic MoE at release-model per-rank dimensions; device isolation is not asserted; no model-level performance or release pass",
                cases=records,
                release_pass=False,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
