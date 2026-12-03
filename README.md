# FlagOS-Compressor

FlagOS-Compressor converts and quantizes local Hugging Face `safetensors`
checkpoints. It provides a shared CLI and YAML policy system for source-format
inspection, BF16 conversion, selected-module quantization, calibration, export,
and artifact validation. An optional runtime package connects its calibrated
checkpoints to the unchanged official FlagOS vLLM plugin on Ascend and NVIDIA.

## Capabilities

| Workflow | What it does | Output |
| --- | --- | --- |
| BF16 conversion | Decode recognized MXFP4, block-FP8, MXFP8 and NVFP4 source layouts | Hugging Face BF16 checkpoint |
| MSE quantization | Weight-only scale search without calibration data; groupwise INT4/INT8, channelwise INT8, or dynamic per-token W8A8 | `compressed-tensors` checkpoint |
| GPTQ | Sequential calibration with Hessian-based error compensation; groupwise W4A16/W8A16 | GPTQ tensor ABI |
| AWQ | Activation-aware scaling and clipping; W4A16 GEMM or groupwise W4A16/W8A16 with GPTQ-compatible packing | AWQ GEMM or GPTQ tensor ABI |
| Native AutoRound | Optimize rounding and optional min/max parameters using captured activations; groupwise W4A16/W8A16 | GPTQ tensor ABI with AutoRound provenance |
| Module mixed precision | Assign different settings to attention, routed/shared experts, MLPs or named weights; retain excluded modules in floating point | Per-module settings in the exported artifact |

GPTQ, AWQ and native AutoRound support INT4/INT8 module mixtures **within the
same calibration run**. The quantization algorithm and checkpoint ABI are
separate: exporting AWQ or AutoRound in GPTQ format does not change its algorithm.

Input checkpoints can be single-file `model.safetensors` or indexed shards.
Float weights in BF16, FP16 and FP32 are supported directly. Low-precision inputs
must have recognized dtypes, scale layouts and shapes; unknown layouts and
unsupported online source transforms are rejected. Calibration stages recognized
FP4/FP8 sources as BF16 before Transformers model loading, requiring temporary
storage for that decoded checkpoint.

## Install

The core package requires Python 3.10+ and a suitable PyTorch installation.
Install the device's PyTorch extension before selecting an accelerator backend.
From a source checkout:

```bash
python -m pip install -e .
```

Transformers (`>=5.5,<6`), safetensors, PyYAML and huggingface-hub are declared
core dependencies. Actual calibrated-model support also depends on the installed
Transformers model definition. Local calibration files need no dataset extra;
Hugging Face dataset loading uses:

```bash
python -m pip install -e '.[datasets]'
```

Native AutoRound is included in Compressor. The `official-autoround` extra is
only needed to execute the optional upstream reference implementation. Compatible
upstream AutoRound JSON settings can be imported with `--autoround-config`; the
normal Compressor CLI still runs the native implementation.

## Quick start

Run these examples from the repository root. Use a new output directory for each
artifact, separate from the source checkpoint.

Inspect formats, logical shapes and selectable weight groups:

```bash
flagos-compressor inspect --input /models/source --json
```

For a recognized FP4/FP8 source, inspect the BF16 conversion plan first:

```bash
flagos-compressor convert \
  --input /models/source --output /models/source-bf16 \
  --backend cuda --device cuda:0 --dry-run
```

Remove `--dry-run` to write the artifact. A float-only source does not need this
conversion step. A BF16 checkpoint decoded from quantized weights is a converted
reference, not recovered original training weights.

For calibration-free INT8 weight quantization:

```bash
flagos-compressor quantize \
  --input /models/source --output /models/source-int8 \
  --method mse --select linear --bits 8 --activation-bits 16 \
  --strategy group --group-size 128 \
  --backend cuda --device cuda:0 --dry-run
```

For dynamic per-token W8A8, use `--bits 8 --activation-bits 8 --strategy channel`
and omit `--group-size`. This is a core `compressed-tensors` export workflow;
it is outside the W4A16/W8A16 runtime qualification described below.

After generation, validate the checkpoint:

```bash
flagos-compressor validate --input /models/source-int8 --json
```

Validation checks stored tensors, index sizes, configuration, packing metadata
and manifests. It does not execute a model or establish task accuracy.

## Calibrated quantization and mixed precision

For uniform GPTQ INT4, provide local calibration text and a supported model:

```bash
flagos-compressor quantize \
  --input /models/source --output /models/source-gptq-int4 \
  --method gptq --format gptq --select linear \
  --bits 4 --activation-bits 16 --strategy group --group-size 128 \
  --calibration-data /datasets/calibration.jsonl \
  --calibration-samples 128 --calibration-seq-length 2048 \
  --no-desc-act --backend cuda --device cuda:0 --dry-run
```

Local data can be TXT, JSON or JSONL; JSONL accepts one string or
`{"text": "calibration text"}` per line. The actual packed token blocks and
module input coverage are recorded during calibration. The requested text count
is not necessarily the number of resulting token blocks.

Ready-to-use [recipes](examples/recipes/) include GPTQ, AWQ, native AutoRound,
MSE per-selector schemes, and calibrated mixed attention/MoE profiles. For
attention INT8, routed experts INT4 and shared experts INT8:

```bash
flagos-compressor quantize \
  --input /models/source --output /models/source-mixed \
  --recipe examples/recipes/calibrated-mixed-attention8-routed4-shared8.yaml \
  --calibration-data /datasets/calibration.jsonl \
  --backend npu --device npu:0 --dry-run
```

The recipe's ordered selectors are `attention → INT8`, `moe → INT4`, then
`moe.shared → INT8`. The last matching rule wins, and global exclusions take
precedence. It uses `group_size=128`, symmetric weights and `desc_act=false`.
Remove `--dry-run` after reviewing the selection to run calibration and export.

- Select by `linear`, `attention`, `mlp`, `moe`, `moe.routed`, `moe.shared`, or a
  `--select-name` regex. Built-in selectors cover recognized projection names,
  not every arbitrary tensor. Use exclusions for sensitive modules.
- Selector-local rules own bit width and granularity. Do not combine them with
  global `--bits`/`--group-size` or legacy selectors. CLI scalar settings override
  YAML; selector rules are appended in order.
- Switch the mixed recipe to AWQ with `--method awq`, or native AutoRound with
  `--method autoround`. Calibrated mixtures require groupwise W4A16/W8A16 and
  GPTQ packing. AWQ W8 is symmetric; use `awq.zero_point: false` when symmetric
  W4 is also required. The supplied mixed recipe already does this.
- AWQ additionally offers `--awq-scale-mode power_of_two` (YAML
  `awq.scale_mode: power_of_two`) for representable BF16 scale search. The
  default remains `continuous`; the option retains activation-aware search and
  scaling checks, and does not itself guarantee accuracy.
- A calibrated dry-run inspects checkpoint tensors/banks. Live-module selection,
  fused-projection consistency and the final calibration plan are checked after
  Transformers loading, before calibration. Partial or incompatible fused
  QKV/expert schemes are rejected.
- Unobserved selected experts fail by default. Explicit
  `--calibration-unobserved-policy rtn` is a separate fallback mode recorded in
  provenance; it is not accepted as calibrated-algorithm evidence by the runtime
  package. Excluded modules stay floating point, although AWQ may rescale
  floating consumers to preserve the surrounding computation.

For MSE workflows, unselected source low-precision weights are converted to BF16
by default. The optional `unselected: {strategy: preserve}` policy retains their
source representation and requires a matching runtime contract. Calibrated
methods reject that preservation policy because they materialize source weights
for model execution.

## Backends and parallel execution

`--backend` selects a PyTorch device backend; `--device` selects one device.
Built-in backend names are `cpu`, `cuda`, `npu`, `mlu` and `musa`; the latter
three load `torch_npu`, `torch_mlu` and `torch_musa`. Other registered PyTorch
devices can use the common backend interface. Backend construction alone is not
model/kernel qualification.

Conversion and MSE quantization can distribute independent source shards across
multiple devices:

```bash
flagos-compressor quantize \
  --input /models/source --output /models/source-w8a8 \
  --method mse --select linear --bits 8 --activation-bits 8 --strategy channel \
  --backend cuda --devices 0,1 --dry-run
```

This is checkpoint-shard parallelism: one source shard, including a fused expert
bank, is handled by one worker. It does not split a calibrated layer across cards.
GPTQ/AWQ/AutoRound use sequential calibration and require `--device`, not
`--devices`. Parallel execution rejects unavailable devices. The single-device
conversion/MSE backend can record CPU fallback; calibrated execution requires an
available selected backend. Check actual backend/fallback events in reports.

## Optional inference runtime

[flagos-compressor-runtime](packages/flagos-compressor-runtime/) is a separate
Python 3.11+ package. Use the pinned [Ascend environment](packages/flagos-compressor-runtime/environment-lock.json)
or [NVIDIA environment](packages/flagos-compressor-runtime/environment-cuda-lock.json),
keep the official FL installation unchanged, and install the two local packages
with that environment's Python:

```bash
python -m pip install --no-deps --no-build-isolation . ./packages/flagos-compressor-runtime
export VLLM_PLUGINS=fl,flagos_compressor
flagos-compressor-runtime doctor --fl-wheel /wheels/vllm_plugin_fl-0.5.0.dev0+g4856534-py3-none-any.whl
```

The pinned FL commit is `4856534d270b96117c96d309a95ed9050417b9f5`;
vLLM versions are `0.32.0+empty` on Ascend and `0.32.0+cu129` on NVIDIA.
Installation alone does not enable the runtime plugin. This package is distinct
from the core's model-specific `flagos_source_formats` integration for preserved
source-format/Engram checkpoints; the two entry points have different contracts.

The runtime requires Compressor GPTQ-ABI artifacts with
`provider=flagos-compressor`, explicit module selection, symmetric W4A16/W8A16,
`group_size=128` and `desc_act=false`. AWQ must use `format: gptq`, not AutoAWQ GEMM.
Native AutoRound scale signs are preserved. The narrower runtime contract is not
an acceptance claim for every format the core exporter can produce.

The [production case catalog](packages/flagos-compressor-runtime/release-matrix.json)
and [profiles](packages/flagos-compressor-runtime/profiles/) cover:

| Text model | Quantization cases | Hardware coverage |
| --- | --- | --- |
| Qwen3.6-27B | GPTQ/AWQ/native AutoRound INT4; GPTQ INT8 | NPU and NVIDIA: 8 combinations |
| Qwen3.6-35B-A3B | The four cases above; GPTQ module mixed precision | NPU and NVIDIA: 10 combinations |
| DeepSeek-V4-Flash | GPTQ module mixed precision | NPU and NVIDIA: 2 combinations |

The frozen V2 validation completed fixed smoke and full accuracy/mixed-policy
review for all 20 combinations on Ascend 910C, NVIDIA H20 (Qwen) and H100
(DeepSeek), using recorded artifact and software identities. These results do
not establish support for arbitrary model revisions, drivers or runtime versions.
Qwen3.5 is outside this validation scope, even when Qwen3.6 uses `qwen3_5*`
structural identifiers. Raw logs, responses and scores remain in the separate
validation archive referenced by [the runtime PR](https://github.com/flagos-ai/FlagOS-Compressor/pull/19).

For a runtime-compatible Qwen artifact, use its catalog profile rather than
assuming the core CLI defaults satisfy this narrower contract:

```bash
python packages/flagos-compressor-runtime/scripts/run_case.py \
  qwen3.6-35b-a3b-gptq-mixed \
  --input /models/Qwen3.6-35B-A3B --output /models/qwen35-mixed \
  --calibration-data /datasets/calibration.jsonl --device npu:0 --dry-run
```

Use the corpus preparation settings and digest specified by the case; the frozen
corpus check is intentional. Without `--dry-run`, the wrapper quantizes,
validates and writes `runtime-artifact.json`. Existing artifacts can be inspected
with `flagos-compressor-runtime inspect MODEL --output MODEL/runtime-artifact.json`.
The runtime profiles retain Qwen's `in_proj_a/b/ba` weights in floating point;
DeepSeek additionally retains the grouped `o_a_proj` projection in BF16. The
uniform AWQ profile selects `power_of_two` scaling explicitly.

A Qwen Ascend serving example, in a fresh report directory:

```bash
MODEL=/models/qwen35-mixed
RUN=/reports/qwen35-mixed-new
mkdir "$RUN" "$RUN/audit"
export VLLM_FL_PLATFORM=ascend VLLM_USE_V2_MODEL_RUNNER=1 USE_FLAGGEMS=1 USE_C_EXTENSION=0
export GLOO_SOCKET_IFNAME=lo HCCL_NPU_SOCKET_PORT_RANGE=auto
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 FLAGOS_COMPRESSOR_AUDIT_DIR="$RUN/audit"
vllm serve "$MODEL" --host 127.0.0.1 --port 8000 --served-model-name candidate \
  --quantization flagos_compressor_npu --dtype bfloat16 --tensor-parallel-size 2 \
  --max-model-len 4096 --max-num-batched-tokens 4096 --max-num-seqs 4 \
  --kv-cache-memory-bytes 4294967296 --enforce-eager --language-model-only \
  --generation-config vllm --no-enable-chunked-prefill --no-async-scheduling \
  --no-enable-prefix-caching > "$RUN/serve.log" 2>&1 &
API_PID=$!
```

For Qwen NVIDIA, use its pinned environment, unset `VLLM_FL_PLATFORM`, set
`GEMS_VENDOR=nvidia` and `USE_FLAGTUNE=0`, select
`--quantization flagos_compressor_cuda`, and add
`--kernel-config '{"linear_backend":"marlin","moe_backend":"marlin"}'`.
Keep the matching TP/context/KV/eager settings and use available devices.

DeepSeek uses TP8 and separate architectures via `--hf-overrides`:
`CompressorDeepseekV4ForCausalLM` on NPU and
`CompressorDeepseekV4CUDAForCausalLM` on NVIDIA. Both use `USE_FLAGGEMS=0`,
a context length of 4096, a 4 GiB KV cache per rank and eager execution. The validated NPU configuration
also uses `--cpu-offload-gb 24 --cpu-offload-params experts`,
`VLLM_WEIGHT_OFFLOADING_DISABLE_UVA=1` and
`FLAGOS_COMPRESSOR_NPU_OFFLOAD_SWAP=1`, with sufficient host memory; the H100
configuration uses no CPU offload. Match the BF16 reference to the same platform,
architecture and execution settings. DeepSeek's BF16 reference was converted
from supplied FP4/FP8 weights, not original training BF16.

Optional GDN and grouped-MoE experiments stay disabled in the recorded profiles.
Graph, expert parallelism, LoRA, vision and SGLang are outside this runtime
qualification.

## Validation and reproducibility

Keep artifact validity, inference availability and measured quality separate.

1. **Artifact checks:** record source revision, recipe, calibration coverage,
   module widths, retained tensors and exported file digests; run `validate` and
   the runtime inspector where applicable.
2. **Fixed smoke:** verify service health, Chinese/English prompts, exact
   16-token decode, frozen 2048-token input, and two rounds of four concurrent
   requests. The 12-request runner also binds worker identity, packed weights
   and native execution; mixed cases require INT4 and INT8 execution. Observed
   routed-expert hits do not prove every expert was executed.
3. **Quality and performance:** compare complete tasks against a matched BF16
   reference on each hardware. Record actual compression and performance under
   matching conditions; smoke success is not full release acceptance.

After the serving example's `/health` endpoint is ready, run smoke in the same
container/PID namespace:

```bash
python packages/flagos-compressor-runtime/scripts/run_smoke.py run \
  --url http://127.0.0.1:8000 --model candidate --model-dir "$MODEL" \
  --inputs packages/flagos-compressor-runtime/examples/smoke-inputs/qwen36-35b-inputs.json \
  --audit-dir "$RUN/audit" --server-log "$RUN/serve.log" \
  --api-pid "$API_PID" --tp 2 --platform npu --output "$RUN/smoke"
```

Use `--platform cuda` on NVIDIA, the matching frozen tokenizer/input file for
each model, and TP8 for DeepSeek. The input files preserve identical token IDs
across hardware; do not replace a long-input test with a short prompt.

The recorded accuracy evaluation uses full MMLU: 14,042 questions, 57 subjects,
5-shot, scored from the first-step log probabilities of the four answer tokens.
[prepare_mmlu.py](packages/flagos-compressor-runtime/scripts/prepare_mmlu.py) and
[evaluate_choices.py](packages/flagos-compressor-runtime/scripts/evaluate_choices.py)
prepare and score the data; keep raw journals, metadata, serving profiles and
both sides' source/driver identities. The recorded criteria allow at most 1pp
loss for INT8 and 3pp for INT4. Mixed schemes use complete paired scores,
measured module sensitivity, retention reasons and actual file composition,
without an invented numeric threshold. The DeepSeek NPU mixed aggregate drop
was 0.227888pp; individual subject drops reached 4.901961pp and remain part of
the accepted tradeoff. Full V2 performance/compression qualification is separate.

For those comparisons, [prepare_performance.py](packages/flagos-compressor-runtime/scripts/prepare_performance.py)
and [measure_performance.py](packages/flagos-compressor-runtime/scripts/measure_performance.py)
collect fixed-workload throughput, TTFT, latency and device memory. Keep devices,
TP, concurrency, context, token lengths, eager mode and KV budget matched; the
[acceptance policy](packages/flagos-compressor-runtime/acceptance-policy.json)
requests before/after comparisons without a numeric performance threshold.
[compare_checkpoint_scope.py](packages/flagos-compressor-runtime/scripts/compare_checkpoint_scope.py)
checks actual BF16/candidate file scope before reporting compression. The uniform
targets are at least 40% file-size reduction for INT8 and 60% for INT4; mixed
precision has no fixed compression or accuracy cutoff.

Useful output files depend on the workflow:

| Workflow | Reports and metadata |
| --- | --- |
| Conversion / MSE | `conversion_report.json` or `quantization_report.json`; MSE adds `quantization_manifest.json` |
| Calibrated methods | `calibration_report.json`; mixed rules add `calibration_plan.json`; AWQ adds `awq_scaling_report.json` |
| Native export | Patched `config.json`, shard/index metadata, and `quantize_config.json` (GPTQ ABI) or `quant_config.json` (AWQ GEMM) |
| Runtime validation | Artifact identity, execution audit, fixed inputs/responses, smoke report and per-question accuracy journals |

## Repository layout and development

| Location | Responsibility |
| --- | --- |
| [src/flagos_compressor/cli](src/flagos_compressor/cli/) | Inspect, convert, quantize and validate commands; YAML/CLI policy parsing |
| [core](src/flagos_compressor/core/) and [io](src/flagos_compressor/io/) | Selection/planning, shard execution, reporting and safetensors I/O |
| [inspect](src/flagos_compressor/inspect/) and [formats](src/flagos_compressor/formats/) | Source-layout recognition, BF16 decoding and exported formats |
| [calibration](src/flagos_compressor/calibration/) and [quantizers](src/flagos_compressor/quantizers/) | Model inputs/coverage, sequential calibration and quantization algorithms |
| [packing](src/flagos_compressor/packing/) and [backends](src/flagos_compressor/backends/) | Checkpoint ABIs and PyTorch device execution |
| [integrations](src/flagos_compressor/integrations/) | Optional AutoRound reference/config helpers and model-specific vLLM integrations |
| [packages/flagos-compressor-runtime](packages/flagos-compressor-runtime/) | Optional Ascend/NVIDIA inference package, profiles, smoke and acceptance tools |
| [tests](tests/) and [runtime tests](packages/flagos-compressor-runtime/tests/) | Unit, small-model and device-dependent regression checks |

```bash
python -m pip install pytest
python -m pytest -q tests
python -m pytest -q tests packages/flagos-compressor-runtime/tests
```

Device/dependency tests may skip when their environment is absent; local tests
are not replacements for the recorded hardware validation. The independent
runtime package can be built with:

```bash
python -m pip wheel --no-deps --no-build-isolation \
  ./packages/flagos-compressor-runtime --wheel-dir /tmp/compressor-wheels
```

Further reference material is organized in the [documentation portal](docs/source/index.md),
including [installation](docs/source/how-to/install.md),
[selectors](docs/source/reference/selectors.md),
[calibration](docs/source/how-to/calibrate-models.md),
[formats](docs/source/reference/formats.md),
[architecture](docs/source/explanation/architecture.md), and
[troubleshooting](docs/source/how-to/troubleshoot.md). The project uses the
[Apache-2.0 license](LICENSE).
