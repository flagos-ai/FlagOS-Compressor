"""Verify the BF16/packed tensor scope against complete actual file hashes."""

import argparse
import hashlib
import json
from pathlib import Path

from flagos_compressor_runtime.scope import compare_checkpoint_scope


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in (
        "baseline",
        "candidate",
        "baseline-report",
        "artifact-report",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--baseline-prefix",
        nargs=2,
        metavar=("SOURCE", "DESTINATION"),
        help="Explicit official loader prefix mapping, e.g. model.language_model. model.",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.baseline_prefix and not args.baseline_prefix[0]:
        parser.error("A baseline prefix source cannot be empty")
    raw_base, raw_quant = (
        args.baseline_report.read_bytes(),
        args.artifact_report.read_bytes(),
    )
    result = compare_checkpoint_scope(
        args.baseline,
        args.candidate,
        json.loads(raw_base),
        json.loads(raw_quant),
        args.baseline_prefix,
    )
    result["report_sha256"] = {
        str(args.baseline_report): hashlib.sha256(raw_base).hexdigest(),
        str(args.artifact_report): hashlib.sha256(raw_quant).hexdigest(),
    }
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
