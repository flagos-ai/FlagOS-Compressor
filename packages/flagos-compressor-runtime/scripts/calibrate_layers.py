"""Diagnose calibration on leading layers of a real model; never export a model.

The resulting report is partial calibration evidence and cannot qualify a
release artifact. The ordinary quantize CLI remains the full-model entry point.
"""

import argparse
import hashlib
import json
import logging
from pathlib import Path

from flagos_compressor.backends.registry import build_backend
from flagos_compressor.calibration.data import build_calibration_batches
from flagos_compressor.calibration.inputs import prepare_calibration_inputs
from flagos_compressor.calibration.modeling import decoder_layers, load_transformers_model
from flagos_compressor.calibration.runner import quantize_model_sequential
from flagos_compressor.cli.helpers import build_quantization_policy
from flagos_compressor.cli.main import build_parser


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--layers", type=int, default=1)
    options, remaining = parser.parse_known_args()
    if options.layers < 1:
        parser.error("--layers must be positive")
    args = build_parser().parse_args(["quantize", *remaining])
    policy = build_quantization_policy(args)
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO)
    backend = build_backend(args.backend, args.device)
    model, tokenizer = load_transformers_model(args.input)
    all_layers = decoder_layers(model)
    layers = all_layers[:options.layers]
    batches = build_calibration_batches(tokenizer, policy.calibration)
    scope = {
        "scope": "partial real-model calibration diagnostic; no model exported",
        "model": args.input, "method": policy.method,
        "config_sha256": hashlib.sha256((Path(args.input) / "config.json").read_bytes()).hexdigest(),
        "total_layers": len(all_layers), "tested_layers": [name for name, _ in layers],
        "sample_blocks": len(batches), "input_tokens": sum(b["input_ids"].numel() for b in batches),
        "release_pass": False,
    }
    (output / "diagnostic-scope.json").write_text(json.dumps(scope, indent=2) + "\n")
    print(json.dumps(scope), flush=True)
    samples, kwargs = prepare_calibration_inputs(model, layers, batches, device=backend.device)
    results = quantize_model_sequential(
        layers, samples, policy, device=backend.device, layer_kwargs=kwargs,
        awq_report_path=output / "awq_scaling_report.json" if policy.method == "awq" else None,
        report_path=output / "calibration_report.json",
    )
    scope.update(calibration_completed=True, quantized_modules=len(results))
    (output / "diagnostic-scope.json").write_text(json.dumps(scope, indent=2) + "\n")
    print(json.dumps(scope), flush=True)


if __name__ == "__main__":
    main()
