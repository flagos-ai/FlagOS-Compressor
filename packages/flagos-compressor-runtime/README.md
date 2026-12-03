# Compressor runtime for Ascend and NVIDIA

An optional Python package for running Compressor GPTQ-ABI checkpoints with the
unchanged official `vllm-plugin-FL` installation. Compressor owns this extension;
installation does not require changes to either inference plugin repository.
The plugin is enabled explicitly with `VLLM_PLUGINS=fl,flagos_compressor`.

The validated text-only scope is Qwen3.6-27B, Qwen3.6-35B-A3B and
DeepSeek-V4-Flash: W4A16/W8A16 and module-level mixed weight bit widths.
[Validation results](docs/validation.md) cover 20 hardware combinations with
complete fixed smoke and full MMLU/ mixed-policy acceptance. Overall V2 release
performance and compression qualification remain separate.

## Environment and installation

Use Python 3.11+ in the pinned official runtime environment. Exact image digests
and package versions are in [Ascend](environment-lock.json) and
[NVIDIA](environment-cuda-lock.json). The official FL source is pinned to
`4856534d270b96117c96d309a95ed9050417b9f5` (wheel version
`0.5.0.dev0+g4856534`); keep its installed files unchanged. These profiles target
vLLM `0.32.0+empty` on Ascend and `0.32.0+cu129` on NVIDIA. They are not a claim
of compatibility with arbitrary vLLM or FL versions.

From the repository root, using the official environment's Python:

```sh
python -m pip install --no-deps --no-build-isolation . ./packages/flagos-compressor-runtime
flagos-compressor-runtime doctor --fl-wheel /wheels/vllm_plugin_fl-0.5.0.dev0+g4856534-py3-none-any.whl
```

The accompanying [core quantization/export fixes (#18)](https://github.com/flagos-ai/FlagOS-Compressor/pull/18) are required for the producer
profiles and uniform GPTQ `provider=flagos-compressor` metadata. Installing the
runtime alone does not convert third-party checkpoints into Compressor artifacts.

## Supported artifact contract

GPTQ, AWQ and native AutoRound retain their algorithm provenance but export the
same GPTQ tensor ABI: `qweight`, `qzeros`, `scales`, `g_idx`. Select `format: gptq`
for AWQ/AutoRound. The loader requires symmetric weights, group_size128,
`desc_act=false`, a Compressor provider marker, explicit selected modules and
matching calibration coverage. RTN fallback is rejected. Native AutoRound scales
may be negative; their signs are preserved, with zero/non-finite scales rejected.

Mixed recipes select INT8 attention/shared experts and INT4 routed experts in
the same calibrated quantization run; explicitly excluded sensitive modules stay
floating point. Submodules merged into one fused runtime projection must use the
same scheme, or all remain floating point. Structural `qwen3_5*` identifiers used
by Qwen3.6 are supported without adding Qwen3.5 to the validation scope.

## Quantize and inspect

[release-matrix.json](release-matrix.json) defines ten production cases; every
case is validated separately on NPU and NVIDIA. It is a recipe catalog, not a
replacement for the per-artifact acceptance results. Profiles and frozen corpus
preparation settings are under [profiles](profiles/).

```sh
python packages/flagos-compressor-runtime/scripts/run_case.py \
  qwen3.6-35b-a3b-gptq-mixed \
  --input /models/Qwen3.6-35B-A3B --output /models/qwen35-mixed \
  --calibration-data /datasets/calibration.jsonl --device npu:0 --dry-run
# Remove --dry-run to quantize, validate and inspect; use a new output directory.
# CUDA calibration uses --device cuda:0.
flagos-compressor-runtime inspect /models/qwen35-mixed \
  --output /models/qwen35-mixed/runtime-artifact.json
```

The corpus SHA guard and unobserved-module rejection remain enabled. The public
recipes are reusable defaults; accepted artifacts have their own configuration,
calibration block counts and identity in the validation archive. In particular,
Qwen35 AWQ/AutoRound have distinct accepted NPU and CUDA artifacts.

## Serve Qwen

Use the selected platform's pinned environment and a fresh report directory.
The example uses TP2, context4096, KV4GiB/rank, eager mode and no CPU offload.
Run it in the same container as the smoke client, keeping the shell's API PID.

```sh
MODEL=/models/qwen35-mixed
REPORTS=/reports/qwen35-mixed-new
mkdir -p "$REPORTS/audit"
export VLLM_PLUGINS=fl,flagos_compressor
export VLLM_USE_V2_MODEL_RUNNER=1
export FLAGOS_COMPRESSOR_AUDIT_DIR="$REPORTS/audit"
export USE_FLAGGEMS=1
```

Ascend:

```sh
export VLLM_FL_PLATFORM=ascend
export USE_C_EXTENSION=0
export GLOO_SOCKET_IFNAME=lo
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
vllm serve "$MODEL" --host 127.0.0.1 --port 8000 --served-model-name candidate \
  --quantization flagos_compressor_npu --dtype bfloat16 --tensor-parallel-size 2 \
  --max-model-len 4096 --max-num-batched-tokens 4096 --max-num-seqs 4 \
  --kv-cache-memory-bytes 4294967296 --enforce-eager --language-model-only \
  --generation-config vllm --no-enable-chunked-prefill --no-async-scheduling \
  --no-enable-prefix-caching > "$REPORTS/serve.log" 2>&1 &
API_PID=$!
```

NVIDIA (use a fresh shell with the shared variables above):

```sh
unset VLLM_FL_PLATFORM
export GEMS_VENDOR=nvidia
export USE_FLAGTUNE=0
vllm serve "$MODEL" --host 127.0.0.1 --port 8000 --served-model-name candidate \
  --quantization flagos_compressor_cuda \
  --kernel-config '{"linear_backend":"marlin","moe_backend":"marlin"}' \
  --dtype bfloat16 --tensor-parallel-size 2 --max-model-len 4096 \
  --max-num-batched-tokens 4096 --max-num-seqs 4 --kv-cache-memory-bytes 4294967296 \
  --enforce-eager --language-model-only --generation-config vllm \
  --no-enable-chunked-prefill --no-async-scheduling --no-enable-prefix-caching \
  > "$REPORTS/serve.log" 2>&1 &
API_PID=$!
```

DeepSeek requires separate architectures, TP8 and different offload/GEMS settings;
use [the matched DeepSeek commands](examples/deepseek-serving.md). Its BF16
baseline must use the same external architecture and core execution profile.

## Fixed smoke and full accuracy

Wait for `/health`, then run all 12 fixed requests. S1/S2 are Chinese/English
short prompts, S3 requires exactly16 decode tokens, S4 uses frozen2048 input
tokens, and S5 runs two rounds of four concurrent requests. The runner checks
service/worker identity and actual packed/native execution as well as responses.
A mixed case must execute both INT4 and INT8; observed MoE hits do not prove every
expert has executed. Smoke does not grade task accuracy or performance.

```sh
python packages/flagos-compressor-runtime/scripts/run_smoke.py run \
  --url http://127.0.0.1:8000 --model candidate --model-dir "$MODEL" \
  --inputs packages/flagos-compressor-runtime/examples/smoke-inputs/qwen36-35b-inputs.json \
  --audit-dir "$REPORTS/audit" --server-log "$REPORTS/serve.log" \
  --api-pid "$API_PID" --tp 2 --platform npu --output "$REPORTS/smoke"
```

For NVIDIA use `--platform cuda`; for Qwen27/DeepSeek select the matching input
file, with TP8 for DeepSeek. Tokenizer digests must match. Prepare a new frozen
input suite with `run_smoke.py prepare` when validating a different tokenizer;
do not relabel it as the existing validated input.

After smoke passes, evaluate matched BF16 and quantized services on the complete
MMLU test set (14,042 questions,57 subjects,5-shot):

```sh
python packages/flagos-compressor-runtime/scripts/prepare_mmlu.py \
  --source /datasets/mmlu --output /datasets/mmlu-5shot.jsonl
python packages/flagos-compressor-runtime/scripts/evaluate_choices.py \
  --url http://127.0.0.1:8000 --model candidate --tokenizer "$MODEL" \
  --dataset /datasets/mmlu-5shot.jsonl --artifact-sha256 "$ARTIFACT_SHA256" \
  --concurrency 4 --timeout 1800 --run-config /reports/current-run-config.json \
  --execution-profile /reports/current-execution-profile.json \
  --samples-output "$REPORTS/choices-samples.jsonl" --output "$REPORTS/choices.json"
```

Supply observed run-config/profile records from the actual service, not example
identities. Keep raw per-question journals, metadata, driver/package digests and
both sides' parameters. Scoring uses the first-step log probabilities of four
single-token answer continuations, not generated-text exact match. INT8 may lose
at most1pp, INT4 at most3pp; mixed requires task/sensitivity/retention review.
See [acceptance-policy.json](acceptance-policy.json) and
[the validation summary](docs/validation.md). Full-release assessors also require
separate compression/performance evidence; a smoke pass is never a release pass.

## Development and boundaries

```sh
python -m pytest -q tests packages/flagos-compressor-runtime/tests
python -m pip wheel --no-deps --no-build-isolation \
  --wheel-dir /tmp/compressor-wheels ./packages/flagos-compressor-runtime
```

CPU tests exercise contracts, artifact inspection, journals, matching controls,
CLI entry points and the fixed HTTP suite. Tests requiring actual Ascend hardware
are skipped without that device; local unit tests do not replace hardware proof.

Optional GDN fast/FP32/host-solve and grouped-MoE experiments remain off by default
and are outside this 20-case qualification. Their code is retained unchanged to
preserve the reviewed source snapshot; the host-solve experiment additionally
requires its separately verified native library. Do not enable these flags with
these validation claims. The explicit expert-offload compatibility path is used
by the documented DeepSeek NPU profile. Graph, EP, LoRA, vision and SGLang are
outside this adapter's validated scope. Historical scheduling/recovery controllers
and full raw evidence are maintained separately from this installable package.
