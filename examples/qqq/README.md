# QQQ-style W4A8 projection calibration

Run the CPU example from a source checkout with the package installed. It
uses synthetic data and prints the shape of both packed projections.

```bash
python examples/qqq/quantize.py
```

The Python API combines a symmetric OS+ scale search with activation-aware
GPTQ. It reuses FlagOS AutoGPTQ packing. Model adapters supply calibration
rows, choose which projections share scales, and implement the input
transform in their graph. This example covers the projection API only.

## Choose the folding group

Create a `QQQProjection` for each weight matrix with BF16 weights of shape
`[out_features, K]` and BF16 calibration inputs of shape `[rows, K]` on the
same device. Both weight dimensions must be multiples of eight. Supply at
least 16 training rows per member. Keep evaluation examples and proxy rows
for unobserved experts out of scale selection.

For gate and up projections that consume the same activation, pass both to
`search_qqq_scale`. Pass the resulting scale to each `quantize_qqq` call.
A single projection can use `quantize_qqq(projection)` directly.

For a positive scale vector `s`, the transform preserves the floating-point
linear operator before rounding because
`(x / s) @ (W * s).T = x @ W.T`. The packed weights already include the
column multiplier. Divide the input by `s` **once**, either explicitly or by
folding into a compatible producer. Account for every branch sharing that
producer, including any branch that stays in floating point. If the graph
requires an identity transform or the tensors were already folded, pass
`smooth=torch.ones(K, device=weight.device)`.

## Match the runtime

- The default INT4 group size is 128. Each K partition must contain whole
  groups. Use `input_partitions=(1,)` for a full input and `(1, 2)` when
  calibrating for both full and two-way sharded inputs.
- Each partition rounds scaled inputs to BF16, then uses its own dynamic
  symmetric INT8 scale per token. The Gram matrix gives each distinct
  partition layout equal weight.
- The OS+ grid includes identity. All training rows determine channel peaks.
  The first 128 rows per member determine relative squared output error by
  default. For each bank, errors and reference energies are summed across
  members before taking the worst partition layout. The search minimizes
  the mean of those bank losses. The optional `output` callback can apply a
  gated activation or routing weights to the reference and candidate outputs.
- The search uses a rounded INT4 proxy. Final weights always come from GPTQ
  with error feedback, 1% damping by default and no activation reordering.
  A non-positive-definite Hessian triggers one recomputation from the same
  INT8 calibration inputs in FP64. Damping stays fixed. Other errors and a
  failed second factorization propagate to the caller.

## Consume the result

`QQQResult.packed` holds CPU tensors `qweight`, `qzeros`, `scales` (BF16) and
`g_idx`. Retain `smooth`, `input_partitions` and the group size alongside
the packed weights. The result reports the actual `hessian_dtype` for
auditing. A loader must implement the chosen activation quantization and
folding semantics. This API leaves the CLI and default checkpoint formats
unchanged.
