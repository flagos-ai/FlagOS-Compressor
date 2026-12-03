"""Check a running candidate's API and artifact-bound native execution audit.

This short decode check does not qualify task accuracy, maximum context, or
performance. Run the complete evaluation and load profiles separately.
"""

import argparse
import json
from pathlib import Path
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ready-timeout", type=int, default=2400)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    deadline = time.monotonic() + args.ready_timeout
    while True:
        try:
            with urllib.request.urlopen(args.url.rstrip("/") + "/health", timeout=2):
                break
        except (OSError, TimeoutError):
            if time.monotonic() > deadline:
                raise TimeoutError("Candidate API readiness timeout")
            time.sleep(3)
    request = urllib.request.Request(
        args.url.rstrip("/") + "/v1/completions",
        data=json.dumps(
            dict(
                model=args.model,
                prompt="The capital of France is",
                temperature=0,
                seed=42,
                max_tokens=16,
                min_tokens=16,
                ignore_eos=True,
            )
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=1800) as response:
        decode = json.load(response)
    if decode["usage"]["completion_tokens"] != 16 or not decode["choices"]:
        raise ValueError("Candidate did not complete the requested decode")
    artifact = json.loads(args.artifact.read_text())
    events = [
        json.loads(line)
        for file in args.audit_dir.glob("runtime-*.jsonl")
        for line in file.read_text().splitlines()
    ]
    loaded = {(e["pid"], e["module"]): e for e in events if e.get("event") == "loaded"}
    executed = {(e["pid"], e["module"]) for e in events if e.get("event") == "executed"}
    identities = {e["artifact_sha256"] for e in events if e.get("event") == "artifact"}
    sources = {name for e in loaded.values() for name in e.get("source_modules", [])}
    expected = {module["name"] for module in artifact["modules"]}
    if identities != {artifact["artifact_sha256"]}:
        raise ValueError("Audit belongs to another artifact or lacks an identity")
    if not loaded or not set(loaded) <= executed or sources != expected:
        raise ValueError("Incomplete native module loading/execution coverage")
    if not all(
        e.get("float_weight_resident") is False
        and e.get("resident_bytes", 0) > 0
        and e.get("kernel")
        for e in loaded.values()
    ):
        raise ValueError("Missing native kernel or packed-resident-weight evidence")
    report = dict(
        artifact_sha256=artifact["artifact_sha256"],
        scope="API prefill/16-token decode and native module execution; complete accuracy/context/performance validation still required",
        release_pass=False,
        loaded_runtime_modules_across_ranks=len(loaded),
        executed_runtime_modules_across_ranks=len(executed),
        selected_source_modules=len(expected),
        covered_source_modules=len(sources),
        all_loaded_executed=True,
        exact_source_coverage=True,
        float_weight_resident=False,
        kernels=sorted({e["kernel"] for e in loaded.values()}),
        packed_weight_and_scale_resident_bytes_across_ranks=sum(
            e["resident_bytes"] for e in loaded.values()
        ),
        decode_probe=decode,
        raw_audit=str(args.audit_dir),
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "decode_probe"}))


if __name__ == "__main__":
    main()
