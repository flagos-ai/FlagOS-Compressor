import json
import os
from pathlib import Path
import time


NATIVE_KERNELS = {
    "npu": {
        "npu_weight_quant_batchmatmul",
        "npu_weight_quant_batchmatmul_per_expert",
        "npu_grouped_matmul_int4",
        "npu_grouped_matmul_int8_k_groups",
    },
    "cuda": {"marlin_gemm", "moe_wna16_marlin_gemm"},
}


def emit(event, **fields):
    directory = os.getenv("FLAGOS_COMPRESSOR_AUDIT_DIR")
    if directory:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        with (path / f"runtime-{os.getpid()}.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    {"event": event, "pid": os.getpid(), "time": time.time(), **fields}
                )
                + "\n"
            )


def _module_key(event):
    pid, module = event.get("pid"), event.get("module")
    if type(pid) is not int or pid < 1 or not isinstance(module, str) or not module:
        raise ValueError("Invalid native worker PID or module name")
    return pid, module


def validate_native_modules(
    modules, loaded, executed, tp, *, platform=None, require_execution=True
):
    """Verify packed weights and their execution separately on every TP worker."""
    if type(tp) is not int or tp < 1:
        raise ValueError("Expected a positive run_config.tensor_parallel_size")
    expected = {m["name"]: m["bits"] for m in modules}
    if (
        not expected
        or len(expected) != len(modules)
        or any(
            type(bits) is not int or bits not in (4, 8) for bits in expected.values()
        )
    ):
        raise ValueError("Invalid artifact modules or bit widths")
    allowed = (
        NATIVE_KERNELS[platform]
        if platform is not None
        else set().union(*NATIVE_KERNELS.values())
    )
    coverage = {}
    paths = {}
    for event in loaded:
        key = _module_key(event)
        if key in paths:
            raise ValueError(f"Duplicate native load for {key}")
        kernel, bits = event.get("kernel"), event.get("bits")
        if not isinstance(kernel, str) or kernel not in allowed:
            raise ValueError(f"Unqualified native kernel for {key}")
        resident = event.get("resident_bytes")
        if (
            event.get("float_weight_resident") is not False
            or type(resident) is not int
            or resident <= 0
        ):
            raise ValueError(f"Missing packed resident weight evidence for {key}")
        sources = event.get("source_modules")
        if (
            not isinstance(sources, list)
            or not sources
            or type(bits) is not int
            or any(not isinstance(n, str) or expected.get(n) != bits for n in sources)
        ):
            raise ValueError(
                f"Loaded sources or bit width differ from artifact for {key}"
            )
        coverage.setdefault(key[0], set()).update(sources)
        paths[key] = (bits, kernel)

    if len(coverage) != tp:
        raise ValueError(
            f"Native worker count differs from TP: {len(coverage)} != {tp}"
        )
    for pid, names in coverage.items():
        if names != expected.keys():
            raise ValueError(f"Incomplete source module loading on TP worker {pid}")

    # Match by runtime wrapper: one fused wrapper can cover multiple source modules.
    for event in executed:
        key = _module_key(event)
        bits = event.get("bits")
        if type(bits) is not int or paths.pop(key, None) != (bits, event.get("kernel")):
            raise ValueError(f"Unmatched or changed native execution path for {key}")
    if require_execution and paths:
        raise ValueError(f"Incomplete native wrapper execution for {next(iter(paths))}")
    return set(coverage)
