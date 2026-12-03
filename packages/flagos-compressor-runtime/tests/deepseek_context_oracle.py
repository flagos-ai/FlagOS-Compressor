"""NPU API versus original Transformers oracle; random structural fixture only."""

from pathlib import Path
import argparse, concurrent.futures, json, time, urllib.request
import torch
from transformers import AutoConfig, AutoModelForCausalLM

parser = argparse.ArgumentParser(__doc__)
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--base-url", default="http://127.0.0.1:19463")
parser.add_argument("--served-model-name", default="compressor-tiny-deepseek-context")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument(
    "--quantized",
    action="store_true",
    help="CPU-only dequantization oracle for a tiny mixed fixture",
)
args = parser.parse_args()
end = time.monotonic() + 1200
while True:
    try:
        with urllib.request.urlopen(args.base_url + "/health", timeout=2):
            break
    except (OSError, TimeoutError):
        if time.monotonic() > end:
            raise TimeoutError("Tiny DeepSeek service startup")
        time.sleep(5)
torch.set_num_threads(8)
if args.quantized:
    from safetensors.torch import load_file
    from flagos_compressor.calibration.moe import linearize_fused_experts
    from flagos_compressor_runtime.contract import parse_config
    from flagos_compressor_runtime.packing import unpack_rows, unpack_columns

    config = AutoConfig.from_pretrained(args.model)
    specs = parse_config(config.quantization_config)
    del config.quantization_config
    model = AutoModelForCausalLM.from_config(config)
    linearize_fused_experts(model)
    state = {}
    for file in args.model.glob("*.safetensors"):
        state.update(load_file(file))
    for name, scheme in specs.items():
        codes = unpack_rows(state.pop(name + ".qweight"), scheme.bits)
        zeros = (unpack_columns(state.pop(name + ".qzeros"), scheme.bits) + 1) & (
            (1 << scheme.bits) - 1
        )
        scales = state.pop(name + ".scales").bfloat16().float()
        groups = state.pop(name + ".g_idx").long()
        state[name + ".weight"] = (
            ((codes - zeros[groups]).float() * scales[groups])
            .t()
            .bfloat16()
            .contiguous()
        )
    model.load_state_dict(state, strict=True)
else:
    model, info = AutoModelForCausalLM.from_pretrained(
        args.model, dtype="auto", output_loading_info=True
    )
    assert (
        not info.get("missing_keys")
        and not info.get("unexpected_keys")
        and not info.get("mismatched_keys")
    ), info
# The pinned Transformers model keeps norm weights in FP32; its CPU BF16
# path promotes activations before BF16 Linear and raises a dtype mismatch.
# Use a full FP32 independent oracle for the same stored random weights.
model.float().eval()
generator = torch.Generator().manual_seed(42)
prompts = [
    torch.randint(1, 128, (n,), generator=generator).tolist()
    for n in [17, 129, 513, 2053, 4088]
]


def request(prompt):
    payload = {
        "model": args.served_model_name,
        "prompt": prompt,
        "temperature": 0,
        "seed": 42,
        "max_tokens": 4,
        "min_tokens": 4,
        "ignore_eos": True,
        "logprobs": 20,
        "return_tokens_as_token_ids": True,
    }
    req = urllib.request.Request(
        args.base_url + "/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=1200) as response:
        result = json.load(response)
    assert result["usage"]["completion_tokens"] == 4 and result["usage"][
        "prompt_tokens"
    ] == len(prompt)
    print("API completed", len(prompt), flush=True)
    return result


with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    responses = list(pool.map(request, prompts))
records = []
with torch.no_grad():
    for prompt, response in zip(prompts, responses):
        choice = response["choices"][0]
        tokens = [
            int(s.removeprefix("token_id:")) for s in choice["logprobs"]["tokens"]
        ]
        logits = (
            model(torch.tensor([prompt + tokens]), use_cache=False).logits[0].float()
        )
        errors = []
        for i, scores in enumerate(choice["logprobs"]["top_logprobs"]):
            ref = logits[len(prompt) - 1 + i].log_softmax(-1)
            errors.extend(
                abs(float(ref[int(k.removeprefix("token_id:"))]) - v)
                for k, v in scores.items()
            )
        record = {
            "input_tokens": len(prompt),
            "decoded_token_ids": tokens,
            "compared_logprobs": len(errors),
            "max_abs_logprob_error": max(errors),
        }
        records.append(record)
        print(json.dumps(record), flush=True)
report = {
    "scope": "random three-layer DeepSeek fixture; SWA/C4A/C128A, mixed concurrent requests and prefill/decode; not release-model accuracy",
    "reference": (
        "CPU dequantized tiny fixture in FP32; dequantization is outside the runtime"
        if args.quantized
        else "original Transformers on CPU in FP32, same stored weights"
    ),
    "samples": records,
    "threshold": 0.15,
    "passed": all(x["max_abs_logprob_error"] < 0.15 for x in records),
    "release_pass": False,
    "raw_responses": responses,
}
args.output.write_text(json.dumps(report, indent=2) + "\n")
assert report["passed"], report
