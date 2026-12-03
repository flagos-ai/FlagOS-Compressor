"""Verify process-visible NPU order against physical IDs before model startup.

CANN 9 exposes separate user, container-logical and physical device IDs.
The locked library's physical-query entry point consumes process user IDs,
despite its name/documentation: applying the visible mask twice is invalid.
This checks the observed mappings and a small operation; it does not prove HCCL or
multi-rank model execution. Never reset devices used by other processes.
"""

import argparse
import ctypes
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--expected-physical", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    expected = [int(value) for value in args.expected_physical.split(",")]
    if not expected or min(expected) < 0 or len(set(expected)) != len(expected):
        parser.error("Expected physical IDs must be distinct nonnegative integers")
    if args.output.exists():
        raise FileExistsError(args.output)

    import torch
    import torch_npu  # noqa: F401 - register the NPU backend

    library = ctypes.CDLL("libascendcl.so")
    functions = {}
    for name in ("aclrtGetLogicDevIdByUserDevId", "aclrtGetPhyDevIdByLogicDevId"):
        function = getattr(library, name)
        function.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)]
        function.restype = ctypes.c_int32
        functions[name] = function

    def convert(name, source):
        target = ctypes.c_int32(-1)
        code = functions[name](source, ctypes.byref(target))
        if code != 0:
            raise RuntimeError(f"{name}({source}) failed: {code}")
        return target.value

    count = torch.npu.device_count()
    if count != len(expected):
        raise ValueError(f"Expected {len(expected)} visible devices, found {count}")
    mappings = []
    for user in range(count):
        logical = convert("aclrtGetLogicDevIdByUserDevId", user)
        # Locked CANN 9 native probe: mask=1 gives user0 -> logical1/physical5.
        # Passing logical1 to this entry point fails with 107001; user0 succeeds.
        # Verify the complete expected physical order before doing any work.
        physical = convert("aclrtGetPhyDevIdByLogicDevId", user)
        mappings.append(dict(user=user, logical=logical, physical=physical))
    actual = [row["physical"] for row in mappings]
    if actual != expected:
        raise ValueError(f"Physical device order differs: {actual} != {expected}")
    # Validate the complete mapping before allocating on any device.
    for row in mappings:
        device = row["user"]
        with torch.npu.device(device):
            value = torch.arange(16, dtype=torch.float32, device=f"npu:{device}")
            result = float(value.sum().item())
            if result != 120:
                raise ValueError(f"NPU {row['physical']} sum mismatch: {result}")
            row["observed_sum"] = result
            del value
    report = dict(
        scope="Process-visible device mapping and tiny native operation; no HCCL or release pass",
        release_pass=False,
        verified=True,
        ASCEND_VISIBLE_DEVICES=os.environ.get("ASCEND_VISIBLE_DEVICES"),
        ASCEND_RT_VISIBLE_DEVICES=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        physical_query_argument="process user ID; verified locked-library behavior",
        mappings=mappings,
        versions={name: metadata.version(name) for name in ("torch", "torch-npu")},
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        references=[
            "https://www.hiascend.com/doc_center/source/zh/canncommercial/900/API/runtimeapi/aclcppdevg_03_2057.html",
            "https://www.hiascend.com/doc_center/source/zh/canncommercial/900/API/runtimeapi/aclcppdevg_03_2060.html",
        ],
    )
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
