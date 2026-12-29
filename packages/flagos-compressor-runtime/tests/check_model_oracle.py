"""CPU dequantization oracle for tiny fixtures, outside the runtime path."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM

from flagos_compressor.calibration.moe import linearize_fused_experts
from flagos_compressor_runtime.contract import parse_config
from flagos_compressor_runtime.packing import unpack_rows, unpack_columns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("inference")
    parser.add_argument("--output", required=True)
    parser.add_argument("--dequantized-output", help="Export a tiny CPU oracle fixture for a stock BF16 runtime control")
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = Path(args.model)
    config = AutoConfig.from_pretrained(root)
    specs = parse_config(config.quantization_config)
    del config.quantization_config
    model = AutoModelForCausalLM.from_config(config).to(torch.bfloat16).eval()
    linearize_fused_experts(model)
    state = {}
    for file in root.glob("*.safetensors"):
        state.update(load_file(file))
    for name, scheme in specs.items():
        codes = unpack_rows(state.pop(name + ".qweight"), scheme.bits)
        zeros = (unpack_columns(state.pop(name + ".qzeros"), scheme.bits) + 1) & (
            (1 << scheme.bits) - 1
        )
        scales = state.pop(name + ".scales").to(torch.bfloat16).float()
        groups = state.pop(name + ".g_idx").long()
        state[name + ".weight"] = (
            ((codes - zeros[groups]).float() * scales[groups])
            .t()
            .to(torch.bfloat16)
            .contiguous()
        )
    model.load_state_dict(state, strict=True)
    if args.dequantized_output:
        destination = Path(args.dequantized_output)
        if destination.exists():
            raise FileExistsError(destination)
        model.save_pretrained(destination, safe_serialization=True)
    inference = json.loads(Path(args.inference).read_text())
    errors = []
    with torch.no_grad():
        for prompt, generated, logprobs in zip(
            inference["prompts"], inference["tokens"], inference["logprobs"]
        ):
            # A full causal forward gives each autoregressive next-token distribution.
            ids = torch.tensor([prompt + generated])
            logits = model(ids, use_cache=False).logits[0].float()
            for index, scores in enumerate(logprobs):
                reference = logits[len(prompt) - 1 + index].log_softmax(-1)
                errors += [
                    abs(float(reference[int(token)]) - score)
                    for token, score in scores.items()
                ]
    maximum = max(errors)
    report = {
        "scope": "tiny structural numerical oracle",
        "model": args.model,
        "max_logprob_error": maximum,
        "compared_logprobs": len(errors),
        "threshold": 0.15,
        "passed": maximum < 0.15,
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    assert report["passed"], report


if __name__ == "__main__":
    main()
