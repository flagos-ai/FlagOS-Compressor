"""Run only the selected quantization case; no inference repository mutations."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--calibration-data", required=True)
    parser.add_argument("--device", default="npu:0",
                        help="Calibration device, for example npu:0 or cuda:0; selects the matching backend")
    parser.add_argument("--calibration-samples", type=int,
                        help="Override the case's source-text count; actual token blocks are recorded by the producer")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    backend, separator, index = args.device.partition(":")
    if backend not in {"npu", "cuda"} or (separator and not index.isdecimal()):
        parser.error("Release calibration requires npu[:INDEX] or cuda[:INDEX]")
    package = Path(__file__).resolve().parents[1]
    cases = json.loads((package / "release-matrix.json").read_text())["cases"]
    case = next((c for c in cases if c["id"] == args.case), None)
    if case is None:
        parser.error("Unknown case; see release-matrix.json")
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new output directory for each release case")
    expected_data = case.get("calibration_data_sha256")
    if expected_data:
        dataset = Path(args.calibration_data)
        if (
            not dataset.is_file()
            or hashlib.sha256(dataset.read_bytes()).hexdigest() != expected_data
        ):
            raise ValueError("Calibration data differs from this case's frozen SHA256")
    command = [
        sys.executable,
        "-m",
        "flagos_compressor.cli.main",
        "quantize",
        "--input",
        args.input,
        "--output",
        args.output,
        "--recipe",
        str(package / "profiles" / case["profile"]),
        "--method",
        case["algorithm"],
        "--backend",
        backend,
        "--device",
        args.device,
        "--calibration-data",
        args.calibration_data,
    ]
    if "bits" in case:
        command += ["--bits", str(case["bits"])]
    samples = args.calibration_samples if args.calibration_samples is not None else case.get("calibration_samples")
    if samples is not None:
        if samples <= 0:
            parser.error("--calibration-samples must be positive")
        command += ["--calibration-samples", str(samples)]
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    output.mkdir(parents=True)
    with (output / "quantize.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "flagos_compressor.cli.main",
            "validate",
            "--input",
            args.output,
            "--json",
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "flagos_compressor_runtime.cli",
            "inspect",
            args.output,
            "--output",
            str(output / "runtime-artifact.json"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
