# Calibrate models

Use calibration data for GPTQ, AWQ, AutoRound, or another method that needs representative activations. Calibrated execution uses the original Transformers model definition and requires `transformers>=5.5,<6` plus an available selected backend. Unlike the non-calibrated path, it does not silently use CPU fallback when a requested accelerator is unavailable.

## Prerequisites

Before calibration, prepare:

- a tokenizer-compatible source model directory
- a local `.txt`, `.text`, JSON, or JSONL calibration file, or a Hugging Face dataset name
- an appropriate text column for structured data
- the optional `datasets` extra for a Hugging Face dataset name
- a sample count and sequence length that fit available memory
- an available backend and device
- `--trust-remote-code` only when the Transformers model or tokenizer requires it and you have reviewed that requirement

The `--trust-remote-code` flag applies to model and tokenizer loading. It does not pass a trust setting to Hugging Face dataset loading.

The optional `datasets` dependency is loaded only for Hugging Face dataset names. Local files do not require that extra. Local text files contain one non-empty sample per line. JSONL accepts a string per line or an object with a text field. JSON accepts a top-level list, `{"data": [...]}`, or `{"text": [...]}` (and an object whose selected text column contains the records). A list or tuple of text strings is also accepted by the policy interface. Empty and over-length examples are skipped.

Ready-made calibration recipes are available under `examples/recipes/`. Use
them as starting points, then review the model selectors, backend, and
calibration inputs for the target checkpoint.

The default calibration policy is:

| Setting | Default |
|---------|---------|
| Maximum valid samples | `128` |
| Sequence length | `512` |
| Seed | `42` |
| Dataset split | `train` |
| Text column | `text` |
| Trust remote code | `false` |

## Prepare representative data

Calibration packs tokenized text into fixed-size 512-token blocks by default. The packer does not split a single source sample across unrelated examples. Select data that represents the target workload. By default each MoE expert sees only the tokens routed to it.

Record the source, split, number of valid samples, sequence length, seed, model revision, and backend for every run. See the [recipe reference](../reference/recipes.md) for repeatable configuration.

## Calibrate all MoE experts

For GPTQ, AWQ or AutoRound, add `--calibrate-all-experts` to the quantization
command or enable it in a recipe.

```yaml
calibration:
  calibrate_all_experts: true
  unobserved_policy: error
```

This follows the [llm-compressor expert forward](https://github.com/vllm-project/llm-compressor/blob/0e2edf5748d53c87477e31e0180eb344db063ab9/src/llmcompressor/modeling/moe/linear_experts.py#L546-L586).
Every expert in a selected bank runs on the full calibration batch, including
experts already reached by the router. Only the original Top-K assignments
and their weights contribute to the layer output. Shared experts keep their
normal inputs. The option requires fused expert banks converted to
`LinearExperts2D`. Other selected routed layouts raise a configuration error.

The extra forwards reuse the calibration data and can substantially increase
compute and memory use, especially for AWQ feature caching. Start with a small
sample count and check task accuracy before scaling up. The default
`unobserved_policy: error` stops calibration if a selected routed projection
still receives no input. Set it to `rtn` to explicitly allow RTN fallback.

With this option, compare `input_rows` with `routed_rows` for each expert
projection in `calibration_report.json`. The first counts rows seen by the
projection and the second counts original Top-K assignments in the same pass.
AutoRound also records `optimization_input_rows` and `optimization_routed_rows`
for optimizer batches. An expert with zero assignments in every optimizer
batch gets no gradient from the block loss. Its rounding and range parameters
can stay at their initial values even when every input row was observed.

### DeepSeek V4.1

Use a Transformers build that provides `DeepseekV41DecoderLayer` and keep
Engram lookups synchronous during calibration. The runner captures the
gathered rows once per sample and passes each layer its own rows, residual
streams, mixing coefficients, token mask and shared attention state. This
applies with either expert calibration setting. When using
`--calibration-devices`, V4.1 distributes experts across devices and replays
one sample at a time to keep the shared attention state separate.

## Run a local-file calibration

```bash
flagos-compressor quantize \
  --input "$MODEL" \
  --output "$OUTPUT" \
  --select linear \
  --bits 4 \
  --strategy group \
  --group-size 32 \
  --method gptq \
  --calibration-data /data/calibration/prompts.jsonl \
  --calibration-text-column text \
  --calibration-samples 128 \
  --calibration-seq-length 512 \
  --calibration-seed 42 \
  --backend cuda \
  --device cuda:0 \
  --dry-run
```

The calibration dry-run prints the plan and does not write weights. It does not replace a completed calibration or runtime test.

## Run a dataset calibration

```bash
flagos-compressor quantize \
  --input "$MODEL" \
  --output "$OUTPUT" \
  --select linear \
  --bits 4 \
  --strategy group \
  --group-size 32 \
  --method awq \
  --calibration-data wikitext \
  --calibration-split train \
  --calibration-text-column text \
  --calibration-samples 128 \
  --calibration-seq-length 512 \
  --backend cuda \
  --device cuda:0 \
  --dry-run
```

Use `--trust-remote-code` only for model loading when the model or tokenizer requires custom code. Review the code before enabling it.

## Run calibrated quantization

After the dry-run is correct, remove `--dry-run`:

```bash
flagos-compressor quantize \
  --input "$MODEL" \
  --output "$OUTPUT" \
  --select linear \
  --bits 4 \
  --strategy group \
  --group-size 32 \
  --method gptq \
  --calibration-data /data/calibration/prompts.jsonl \
  --calibration-text-column text \
  --calibration-samples 128 \
  --calibration-seq-length 512 \
  --calibration-seed 42 \
  --backend cuda \
  --device cuda:0
```

Source FP4 or FP8 weights are staged as BF16 before Transformers loads the calibration model. In Transformers-v5 scenarios, fused experts may be temporarily exposed as per-expert `nn.Linear` modules for calibration.

GPTQ, AWQ, and AutoRound can also calibrate groupwise W4A16/W8A16 in one
checkpoint. See [per-selector quantization](per-selector-quantization.md#calibrate-mixed-int4-and-int8-weights)
for shared CLI settings, export formats, and AWQ symmetry constraints.

## Control sampling

Use these options to make calibration reproducible:

| Option | Purpose |
|--------|---------|
| `--calibration-samples` | Maximum number of valid samples |
| `--calibration-seq-length` | Maximum token sequence length |
| `--calibration-seed` | Sampling seed |
| `--calibration-split` | Dataset split |
| `--calibration-text-column` | Text field for structured local data or dataset rows |

## Validate the result

Run structural validation first:

```bash
flagos-compressor validate --input "$OUTPUT"
```

Native GPTQ, AWQ, and AutoRound exports are checked through their native configuration and tensors. They do not use the compressed-tensors manifest/report contract in the same way. Then run runtime loading and task-level quality checks in the target inference framework.

## Fallbacks

If calibration fails:

- reduce `--calibration-samples` or `--calibration-seq-length` to fit memory
- verify that `--calibration-text-column` exists in structured data
- use a small local JSONL file to separate data issues from dataset access issues
- confirm that the selected backend is available instead of expecting calibrated CPU fallback
- check whether the model or tokenizer requires `--trust-remote-code`
- archive the calibration command before rerunning with changed inputs
