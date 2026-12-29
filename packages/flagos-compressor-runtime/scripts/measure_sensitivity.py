"""Paired GPTQ module reconstruction errors on independent calibration blocks.

This diagnostic uses original BF16 activations throughout the model. It does
not export weights or replace full-model task evaluation. Even blocks collect
GPTQ inputs; odd blocks measure reconstruction. Routed experts are sampled at
three occupancy levels, and every measured module is recorded explicitly.
"""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import torch

from flagos_compressor.backends.registry import build_backend
from flagos_compressor.calibration.data import build_calibration_batches
from flagos_compressor.calibration.inputs import prepare_calibration_inputs
from flagos_compressor.calibration.modeling import (
    decoder_layers, forward_layer_samples, load_transformers_model,
)
from flagos_compressor.calibration.runner import selected_linears
from flagos_compressor.cli.helpers import build_quantization_policy
from flagos_compressor.cli.main import build_parser
from flagos_compressor.inspect.tensor_classifier import classify_weight
from flagos_compressor.quantizers.gptq import GPTQQuantizer


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--layer-indices", default="0,3,20,39")
    parser.add_argument("--rows-per-split", type=int, default=256)
    options, remaining = parser.parse_known_args()
    args = build_parser().parse_args(["quantize", *remaining])
    if args.method != "gptq" or options.rows_per_split < 2:
        parser.error("Use GPTQ and at least two captured rows per split")
    target_indices = {int(value) for value in options.layer_indices.split(",")}
    policy = build_quantization_policy(args)
    device = build_backend(args.backend, args.device).device
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    model, tokenizer = load_transformers_model(args.input)
    layers = decoder_layers(model)
    if not target_indices or min(target_indices) < 0 or max(target_indices) >= len(layers):
        raise ValueError("Sensitivity layer index outside model")
    batches = build_calibration_batches(tokenizer, policy.calibration)
    if len(batches) < 4:
        raise ValueError("At least four token blocks are required for paired sensitivity")
    samples, layer_kwargs = prepare_calibration_inputs(model, layers, batches, device=device)
    if layer_kwargs is not None:
        raise ValueError("This release sensitivity probe expects shared layer kwargs")
    report = {
        "state": "running", "scope": "paired module reconstruction diagnostic; no release accuracy claim",
        "model": args.input, "dataset_sha256": hashlib.sha256(Path(args.calibration_data).read_bytes()).hexdigest(),
        "sample_count": len(batches), "input_tokens": sum(b["input_ids"].numel() for b in batches),
        "block_token_sha256": [hashlib.sha256(b["input_ids"].numpy().tobytes()).hexdigest() for b in batches],
        "split": "even block indices calibrate; odd block indices measure; original BF16 model propagated",
        "rows_per_split_target": options.rows_per_split,
        "layer_indices": sorted(target_indices), "modules": [], "layers": [],
        "observations": [], "release_pass": False,
    }
    destination = output / "sensitivity.json"

    def save():
        destination.write_text(json.dumps(report, indent=2) + "\n")

    save()
    quota = math.ceil(options.rows_per_split / (len(batches) // 2))
    with torch.no_grad():
        for index, (layer_name, layer) in enumerate(layers):
            if index > max(target_indices):
                break
            print(f"[{index + 1}/{len(layers)}] BF16 propagation {layer_name}", flush=True)
            if index not in target_indices:
                samples = forward_layer_samples(layer, samples, device=device)
                layer.cpu()
                continue
            linears = selected_linears(layer_name, layer, policy)
            captured = defaultdict(lambda: [[], []])
            counts = defaultdict(lambda: [0, 0])
            current_block = [0]

            def capture(_module, inputs, *, name):
                values = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
                split = current_block[0] % 2
                counts[name][split] += len(values)
                if len(values):
                    positions = torch.linspace(0, len(values) - 1, min(quota, len(values)), device=values.device).long()
                    captured[name][split].append(values.index_select(0, positions).cpu())

            handles = [module.register_forward_pre_hook(
                lambda module, inputs, name=name: capture(module, inputs, name=name)
            ) for name, module in linears.items()]
            next_samples = []
            try:
                for block_index, sample in enumerate(samples):
                    current_block[0] = block_index
                    next_samples.extend(forward_layer_samples(layer, [sample], device=device))
            finally:
                for handle in handles:
                    handle.remove()
            samples = next_samples
            groups = defaultdict(list)
            for name in linears:
                _, tags = classify_weight(f"{layer_name}.{name}.weight")
                group = next((tag for tag in ("attention", "moe.shared", "moe.routed", "mlp") if tag in tags), "other")
                groups[group].append(name)
            selected = []
            for group, names in sorted(groups.items()):
                eligible = [name for name in names if min(counts[name]) > 0]
                if group == "moe.routed":
                    # Choose low/median/high occupancy complete experts, retaining
                    # their gate/up/down projections as one measured unit.
                    experts = defaultdict(list)
                    for name in names:
                        experts[name.rsplit(".", 1)[0]].append(name)
                    eligible_experts = [names for names in experts.values() if all(name in eligible for name in names)]
                    eligible_experts.sort(key=lambda names: (min(min(counts[name]) for name in names), names[0]))
                    positions = sorted({0, len(eligible_experts) // 2, len(eligible_experts) - 1}) if eligible_experts else []
                    chosen = [name for pos in positions for name in eligible_experts[pos]]
                else:
                    chosen = eligible
                if not chosen:
                    raise ValueError(f"No independently observed inputs for {layer_name}.{group}")
                report["layers"].append({"layer": layer_name, "group": group,
                    "total_modules": len(names), "observed_both_splits": len(eligible),
                    "measured_modules": chosen,
                    "selection": "low/median/high occupancy experts" if group == "moe.routed" else "all observed selected modules"})
                selected.extend((group, name) for name in chosen)
            for group, name in selected:
                linear = linears[name]
                calibration, evaluation = [torch.cat(values).to(device) for values in captured[name]]
                expected = torch.nn.functional.linear(evaluation, linear.weight, linear.bias).float()
                energy = expected.square().sum().item()
                if energy <= 0:
                    raise ValueError(f"Zero-energy measured output: {layer_name}.{name}")
                record = {"name": f"{layer_name}.{name}", "group": group,
                          "calibration_rows": len(calibration), "evaluation_rows": len(evaluation),
                          "observed_rows": counts[name], "output_energy": energy,
                          "k": linear.in_features, "n": linear.out_features}
                for bits in (4, 8):
                    quantizer = GPTQQuantizer(linear.weight, bits=bits, symmetric=True)
                    quantizer.add_batch(calibration.unsqueeze(0))
                    result = quantizer.quantize(group_size=128, desc_act=False)
                    observed = torch.nn.functional.linear(evaluation, result.weight.to(linear.weight.dtype), linear.bias).float()
                    squared_error = (observed - expected).square().sum().item()
                    if not math.isfinite(squared_error):
                        raise ValueError("Nonfinite reconstruction error")
                    record[f"squared_error_int{bits}"] = squared_error
                    record[f"relative_mse_int{bits}"] = squared_error / energy
                    del quantizer, result, observed
                report["modules"].append(record)
                print(json.dumps(record), flush=True)
                save()
            del captured, calibration, evaluation, expected
            layer.cpu()
    for group in sorted({record["group"] for record in report["modules"]}):
        records = [record for record in report["modules"] if record["group"] == group]
        energy = sum(record["output_energy"] for record in records)
        report["observations"].append({"group": group, "module_count": len(records),
            **{f"relative_mse_int{bits}": sum(record[f"squared_error_int{bits}"] for record in records) / energy for bits in (4, 8)}})
    report["state"] = "completed"
    save()


if __name__ == "__main__":
    main()
