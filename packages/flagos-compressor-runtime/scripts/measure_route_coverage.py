"""Count real routed inputs by training-data domain before full calibration.

The original BF16 model propagates every block. This diagnostic neither
quantizes weights nor proves coverage after preceding layers are quantized.
"""

import argparse
from dataclasses import replace
import hashlib
import inspect
import json
from pathlib import Path

import torch

from flagos_compressor.backends.registry import build_backend
from flagos_compressor.calibration.data import build_calibration_batches
from flagos_compressor.calibration.inputs import prepare_calibration_inputs
from flagos_compressor.calibration.modeling import (
    decoder_layers,
    forward_layer_samples,
    load_transformers_model,
)
from flagos_compressor.calibration.runner import selected_linears
from flagos_compressor.cli.helpers import build_quantization_policy
from flagos_compressor.cli.main import build_parser


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--datasets-manifest", type=Path, required=True)
    parser.add_argument("--last-layer", type=int, default=3)
    options, remaining = parser.parse_known_args()
    args = build_parser().parse_args(["quantize", *remaining])
    policy = build_quantization_policy(args)
    device = build_backend(args.backend, args.device).device
    manifest_raw = options.datasets_manifest.read_bytes()
    manifest = json.loads(manifest_raw)
    domains = manifest["domains"]
    names = [domain["domain"] for domain in domains]
    if not names or len(set(names)) != len(names) or options.last_layer < 0:
        parser.error("Use unique domains and a nonnegative last layer")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "state": "loading",
        "scope": "BF16 routed-input diagnosis on the specified layer prefix",
        "release_pass": False,
        "full_calibration_coverage_proven": False,
        "model_source": args.input,
        "source_config_sha256": hashlib.sha256(
            (Path(args.input) / "config.json").read_bytes()
        ).hexdigest(),
        "datasets_manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "last_layer": options.last_layer,
        "device": str(device),
        "domains": [],
        "layers": [],
        "implementation_sha256": {
            function.__name__: hashlib.sha256(
                Path(inspect.getfile(function)).read_bytes()
            ).hexdigest()
            for function in (
                load_transformers_model,
                forward_layer_samples,
                selected_linears,
                build_calibration_batches,
            )
        },
    }

    def save():
        temporary = output / "coverage.json.tmp"
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(output / "coverage.json")

    save()
    model, tokenizer = load_transformers_model(args.input)
    layers = decoder_layers(model)
    if options.last_layer >= len(layers):
        raise ValueError("Requested layer exceeds the original model")
    report["total_model_layers"] = len(layers)
    samples, sample_domains = [], []
    for domain in domains:
        path = Path(domain["output_file"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != domain["output_sha256"]:
            raise ValueError("Prepared domain file changed")
        batches = build_calibration_batches(
            tokenizer,
            replace(
                policy.calibration,
                data=str(path),
                samples=domain["source_documents"],
            ),
        )
        hashes = [
            hashlib.sha256(batch["input_ids"].numpy().tobytes()).hexdigest()
            for batch in batches
        ]
        if not hashes or hashes != domain["block_token_sha256"]:
            raise ValueError("Tokenized blocks differ from the frozen domain manifest")
        captured, layer_kwargs = prepare_calibration_inputs(
            model, layers, batches, device=device
        )
        if layer_kwargs is not None or len(captured) != len(batches):
            raise ValueError("Expected shared kwargs and one capture per token block")
        samples.extend(captured)
        sample_domains.extend([domain["domain"]] * len(captured))
        report["domains"].append(
            {
                "domain": domain["domain"],
                "blocks": len(batches),
                "tokens": sum(batch["input_ids"].numel() for batch in batches),
                "dataset_sha256": domain["output_sha256"],
            }
        )
    del batches, captured
    report["state"] = "running"
    save()
    with torch.no_grad():
        for index, (layer_name, layer) in enumerate(layers):
            if index > options.last_layer:
                break
            linears = selected_linears(layer_name, layer, policy)
            if not linears:
                raise ValueError("No selected Linear modules in " + layer_name)
            counts = {name: {domain: 0 for domain in names} for name in linears}
            current_domain = [None]

            def capture(_module, inputs, *, name):
                values = inputs[0]
                counts[name][current_domain[0]] += values.numel() // values.shape[-1]

            handles = [
                module.register_forward_pre_hook(
                    lambda module, inputs, name=name: capture(module, inputs, name=name)
                )
                for name, module in linears.items()
            ]
            following = []
            print(
                f"[{index + 1}/{len(layers)}] BF16 route coverage {layer_name}",
                flush=True,
            )
            try:
                for block, (sample, domain) in enumerate(zip(samples, sample_domains)):
                    current_domain[0] = domain
                    following.extend(
                        forward_layer_samples(layer, [sample], device=device)
                    )
                    if (block + 1) % 16 == 0:
                        print(
                            json.dumps({"layer": index, "completed_blocks": block + 1}),
                            flush=True,
                        )
            finally:
                for handle in handles:
                    handle.remove()
            samples = following
            layer.cpu()
            missing = [
                name
                for name, by_domain in counts.items()
                if not sum(by_domain.values())
            ]
            report["layers"].append(
                {
                    "layer": layer_name,
                    "selected_modules": len(linears),
                    "observed_modules": len(linears) - len(missing),
                    "unobserved_modules": missing,
                    "input_rows_by_domain": counts,
                }
            )
            print(
                json.dumps({"layer": layer_name, "unobserved_modules": missing}),
                flush=True,
            )
            save()
    report["state"] = "completed"
    report["all_tested_modules_observed"] = all(
        not layer["unobserved_modules"] for layer in report["layers"]
    )
    save()


if __name__ == "__main__":
    main()
