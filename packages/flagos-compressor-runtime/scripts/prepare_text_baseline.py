"""Export an unquantized language-model baseline matching calibrated export scope.

Uses original Transformers loading, preserves FP32 exceptions, and retains
source weights unchanged. It does not linearize MoE experts or quantize them.
"""

import argparse
import json
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer

from flagos_compressor.calibration.modeling import _restore_source_fp32
from flagos_compressor_runtime.contract import checkpoint_identity


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.input / "config.json").read_text())
    if config.get("quantization_config"):
        raise ValueError("This baseline exporter requires a source without quantization_config")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    marker = args.output / "_INCOMPLETE"
    marker.write_text("Baseline export in progress\n")
    model = AutoModelForCausalLM.from_pretrained(
        args.input, dtype="auto", low_cpu_mem_usage=False,
    ).eval()
    _restore_source_fp32(model, args.input)
    model.save_pretrained(args.output, safe_serialization=True, max_shard_size="5GB")
    AutoTokenizer.from_pretrained(args.input).save_pretrained(args.output)
    # Match native_quantized._patch_config: retain the outer config and
    # explicitly name the actual text model whose weights were serialized.
    config["architectures"] = [model.__class__.__name__]
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    state = model.state_dict()
    report = {
        "scope": "language model; vision tower omitted consistently with calibrated export",
        "source": str(args.input),
        "source_identity": checkpoint_identity(args.input),
        "tensor_count": len(state),
        "tensor_payload_bytes": sum(t.numel() * t.element_size() for t in state.values()),
        "identity": checkpoint_identity(args.output),
        "inference_verified": False,
    }
    (args.output / "baseline-scope.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output / "baseline-identity.json").write_text(json.dumps(report["identity"], indent=2) + "\n")
    marker.unlink()
    print(json.dumps({key: value for key, value in report.items() if key not in {"source_identity"}}))


if __name__ == "__main__":
    main()
