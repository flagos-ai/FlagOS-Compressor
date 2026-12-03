"""Start a local candidate API, check prefill/decode, and stop only this server."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--output", required=True)
    parser.add_argument("--port", type=int, default=19252)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    output = Path(args.output)
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        args.model,
        "--served-model-name",
        "candidate",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--quantization",
        "flagos_compressor_npu",
        "--dtype",
        "bfloat16",
        "--tensor-parallel-size",
        str(args.tp),
        "--max-model-len",
        "128",
        "--max-num-batched-tokens",
        "128",
        "--max-num-seqs",
        "2",
        "--gpu-memory-utilization",
        "0.4",
        "--enforce-eager",
        "--no-enable-chunked-prefill",
        "--no-async-scheduling",
        "--no-enable-prefix-caching",
        "--language-model-only",
    ]
    url = f"http://127.0.0.1:{args.port}"
    with output.with_suffix(".log").open("w") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            deadline = time.monotonic() + args.timeout
            while True:
                if process.poll() is not None:
                    raise RuntimeError("Candidate API exited; inspect its log")
                try:
                    with urllib.request.urlopen(url + "/health", timeout=2):
                        break
                except (urllib.error.URLError, TimeoutError):
                    if time.monotonic() > deadline:
                        raise TimeoutError("Candidate API readiness timeout")
                    time.sleep(2)
            request = urllib.request.Request(
                url + "/v1/completions",
                headers={"Content-Type": "application/json"},
                data=json.dumps(
                    {
                        "model": "candidate",
                        "prompt": "The capital of France is",
                        "temperature": 0,
                        "max_tokens": 8,
                    }
                ).encode(),
            )
            with urllib.request.urlopen(request, timeout=300) as response:
                result = json.load(response)
            assert result["choices"][0]["text"]
            assert result["usage"]["completion_tokens"] > 0
            output.write_text(
                json.dumps(
                    {
                        "scope": "real model HTTP load/prefill/decode only; no accuracy/performance qualification",
                        "command": command,
                        "response": result,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n"
            )
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=10)


if __name__ == "__main__":
    main()
