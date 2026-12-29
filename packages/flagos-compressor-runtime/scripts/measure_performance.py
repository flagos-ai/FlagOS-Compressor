"""Run on the serving host to collect isolated API timing and vendor HBM samples."""

import argparse
import json
from pathlib import Path
import re
import tempfile
import threading
from types import SimpleNamespace
import urllib.request

from flagos_compressor_runtime.cli import benchmark, write_report
from flagos_compressor_runtime.memory import process_tree, sample_memory
from flagos_compressor_runtime.execution_profile import validate_execution_profile


def validate_token_counts(samples, expected_inputs, output_tokens):
    # The serving host may run Python 3.9, which lacks zip(strict=True).
    if len(samples) != len(expected_inputs):
        raise ValueError("Serving result count does not match the performance workload")
    if any(s["output_tokens"] != output_tokens or not s["input_tokens"]
           or (expected is not None and s["input_tokens"] != expected)
           for s, expected in zip(samples, expected_inputs)):
        raise ValueError("Serving token counts do not match the fixed performance workload")


def require_idle_server(url):
    with urllib.request.urlopen(url.rstrip("/") + "/metrics", timeout=10) as response:
        text = response.read().decode()
    counts = {}
    for name in ("running", "waiting"):
        values = re.findall(r"^vllm:num_requests_" + name + r"(?:\{[^\n]*\})?\s+([0-9.eE+-]+)\s*$", text, re.MULTILINE)
        if not values:
            raise ValueError("Serving metrics do not expose request queue counts")
        counts[name] = sum(float(value) for value in values)
    if any(value != 0 for value in counts.values()):
        raise ValueError(f"Serving endpoint has another workload: {counts}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("url", "model", "dataset", "artifact-sha256", "output", "samples-output", "run-config"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--platform", choices=("npu", "cuda"), required=True)
    parser.add_argument("--server-pid", type=int, required=True, help="Host PID of the API server; all workers must be descendants")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--memory-interval", type=float, default=1)
    parser.add_argument("--warmup-requests", type=int, default=4)
    parser.add_argument("--execution-profile", help="Frozen serving image, package hashes and runtime overrides; use the same profile as accuracy evaluation")
    args = parser.parse_args()
    if args.memory_interval <= 0 or args.warmup_requests < 1 or args.max_tokens < 1:
        parser.error("Sampling interval, warmup requests and token count must be positive")
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    memory_path = Path(args.output + ".memory.jsonl")
    if memory_path.exists():
        raise FileExistsError(memory_path)
    run_config = json.loads(Path(args.run_config).read_text())
    profile = json.loads(Path(args.execution_profile).read_text()) if args.execution_profile else None
    if profile is not None:
        validate_execution_profile(profile)
    device_ids = run_config["device_ids"]
    allowed = process_tree(args.server_pid)
    first = sample_memory(args.platform, device_ids, allowed)
    idle_before = require_idle_server(args.url)
    args.fixed_output_tokens = True
    rows = Path(args.dataset).read_bytes().splitlines()
    with tempfile.NamedTemporaryFile(suffix=".jsonl") as warmup:
        warmup.write(b"\n".join(rows[:args.warmup_requests]) + b"\n")
        warmup.flush()
        warm_args = SimpleNamespace(**{**vars(args), "dataset": warmup.name, "samples_output": None})
        benchmark(warm_args)
    samples, errors, stop = [], [], threading.Event()
    with memory_path.open("x") as journal:
        def collect():
            sample = sample_memory(args.platform, device_ids, allowed)
            samples.append(sample)
            journal.write(json.dumps(sample) + "\n")
            journal.flush()

        def monitor():
            while not stop.wait(args.memory_interval):
                try:
                    collect()
                except Exception as exc:
                    errors.append(exc)
                    return

        collect()
        worker = threading.Thread(target=monitor, daemon=True)
        worker.start()
        try:
            result = benchmark(args)
        finally:
            stop.set()
            worker.join()
        if errors:
            raise RuntimeError("Memory sampling failed; performance is not qualified") from errors[0]
        collect()
    expected_inputs = [json.loads(row).get("input_tokens") for row in rows if row.strip()]
    validate_token_counts(result["samples"], expected_inputs, args.max_tokens)
    result.update(run_config=run_config, performance_qualified=True,
                  peak_device_memory_bytes=max(s["sum_used_bytes"] for s in samples))
    if profile is not None:
        result["execution_profile"] = profile
    result["memory_measurement"] = {
        "method": "vendor_sampled_device_total", "unit": "bytes",
        "scope": "Sum across selected TP devices, including driver overhead; observed peak, not an allocator high-water mark",
        "physical_device_ids": device_ids, "allowed_host_pids": sorted(allowed),
        "requested_interval_s": args.memory_interval, "sample_count": len(samples),
        "peak_bytes_by_device": {i: max(s["devices"][i]["used_bytes"] for s in samples) for i in device_ids},
        "journal": str(memory_path), "before_warmup": first,
    }
    result["scope"] = "Isolated fixed-length generation workload; core accuracy must be evaluated separately"
    result["request_isolation"] = {"idle_before_warmup": idle_before,
                                   "requirement": "Use a dedicated endpoint; do not submit concurrent evaluation or unrelated requests"}
    write_report(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k not in {"samples", "memory_measurement"}}), flush=True)


if __name__ == "__main__":
    main()
