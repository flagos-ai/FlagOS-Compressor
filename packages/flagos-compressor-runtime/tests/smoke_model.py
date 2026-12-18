"""Real vLLM worker/TP integration; small fixtures are not model accuracy tests."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--output", required=True)
    parser.add_argument("--platform", choices=("npu", "cuda"), default="npu")
    parser.add_argument("--baseline", action="store_true", help="Use stock unquantized runtime for an oracle control")
    args = parser.parse_args()
    from vllm import LLM, SamplingParams

    platform_options = {}
    if args.platform == "cuda" and not args.baseline:
        from vllm.config import KernelConfig

        platform_options["kernel_config"] = KernelConfig(linear_backend="marlin", moe_backend="marlin")
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        dtype="bfloat16",
        skip_tokenizer_init=True,
        quantization=None if args.baseline else "flagos_compressor_" + args.platform,
        max_model_len=128,
        max_num_batched_tokens=128,
        max_num_seqs=2,
        gpu_memory_utilization=0.2,
        kv_cache_memory_bytes=536870912,
        enforce_eager=True,
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        async_scheduling=False,
        **platform_options,
    )
    params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True, logprobs=5)
    prompts = [
        {"prompt_token_ids": [1, 2, 3, 4, 5, 6, 7, 8]},
        {"prompt_token_ids": [12, 45, 89, 101]},
    ]
    results = llm.generate(prompts, params)
    tokens = [list(result.outputs[0].token_ids) for result in results]
    assert all(len(ids) == 8 for ids in tokens)
    Path(args.output).write_text(
        json.dumps(
            {
                "model": args.model,
                "tp": args.tp,
                "tokens": tokens,
                "prompts": [p["prompt_token_ids"] for p in prompts],
                "logprobs": [
                    [
                        {str(token): item.logprob for token, item in position.items()}
                        for position in result.outputs[0].logprobs
                    ]
                    for result in results
                ],
                "scope": "structural_load_generate_only",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
