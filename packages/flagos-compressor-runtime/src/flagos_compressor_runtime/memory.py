"""Read vendor-reported memory on the host; keep process isolation auditable."""

import csv
import io
from pathlib import Path
import re
import subprocess
import time

MIB = 1024 * 1024


def parse_npu_smi(output):
    devices, mapping, processes = {}, {}, []
    board = None
    process_columns = None
    for line in output.splitlines():
        cells = [part.strip() for part in line.split("|")[1:-1]]
        if "Process id" in cells:
            if (len(cells) not in (4, 5) or cells[1] != "Process id"
                    or cells[3] != "Process memory(MB)"
                    or (len(cells) == 5 and cells[4] != "Process id in container")):
                raise ValueError("Unsupported NPU process table columns")
            process_columns = len(cells)
            continue
        if process_columns is not None and cells:
            pair = re.fullmatch(r"(\d+)\s+(\d+)", cells[0])
            if pair:
                if (len(cells) != process_columns or not cells[1].isdigit()
                        or not cells[3].isdigit()):
                    raise ValueError("Malformed NPU process row")
                key = tuple(map(int, pair.groups()))
                if key not in mapping:
                    raise ValueError("NPU process table has an unknown device")
                processes.append({"device_id": mapping[key], "pid": int(cells[1]),
                                  "used_bytes": int(cells[3]) * MIB})
            continue
        if len(cells) == 3:
            name = re.fullmatch(r"(\d+)\s+Ascend\w+", cells[0])
            if name:
                board = int(name[1])
            pair = re.fullmatch(r"(\d+)\s+(\d+)", cells[0])
            memory = re.search(r"(\d+)\s*/\s*(\d+)\s*$", cells[2])
            if pair and memory and re.fullmatch(r"[0-9a-fA-F:.]+", cells[1]):
                chip, physical = map(int, pair.groups())
                if board is None or physical in devices:
                    raise ValueError("Ambiguous NPU memory table")
                mapping[board, chip] = physical
                devices[physical] = {"used_bytes": int(memory[1]) * MIB,
                                     "total_bytes": int(memory[2]) * MIB}
    if not devices:
        raise ValueError("No exact HBM memory values in npu-smi output")
    if process_columns is None:
        raise ValueError("Missing NPU process table")
    return devices, processes


def parse_nvidia_smi(gpus, apps):
    devices, uuids, processes = {}, {}, []
    for row in csv.reader(io.StringIO(gpus)):
        if not row:
            continue
        index, uuid, used, total = [x.strip() for x in row]
        index = int(index)
        devices[index] = {"used_bytes": int(used) * MIB, "total_bytes": int(total) * MIB}
        uuids[uuid] = index
    for row in csv.reader(io.StringIO(apps)):
        if not row:
            continue
        pid, uuid, used = [x.strip() for x in row]
        processes.append({"device_id": uuids[uuid], "pid": int(pid),
                          "used_bytes": int(used) * MIB})
    if not devices:
        raise ValueError("No GPU memory values in nvidia-smi output")
    return devices, processes


def process_tree(root_pid):
    if not Path(f"/proc/{root_pid}/stat").exists():
        raise ValueError("Serving PID is not running on this host")
    parents = {}
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        try:
            fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
            parents[int(path.name)] = int(fields[1])
        except (OSError, IndexError, ValueError):
            continue
    allowed = {root_pid}
    while True:
        children = {pid for pid, parent in parents.items() if parent in allowed}
        if children <= allowed:
            return allowed
        allowed |= children


def sample_memory(platform, device_ids, allowed_pids):
    def run(*command):
        return subprocess.check_output(command, text=True, timeout=30)

    started = time.time()
    if platform == "npu":
        raw = {"npu-smi": run("npu-smi", "info")}
        devices, processes = parse_npu_smi(raw["npu-smi"])
    elif platform == "cuda":
        raw = {"gpus": run("nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total",
                           "--format=csv,noheader,nounits"),
               "processes": run("nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
                                "--format=csv,noheader,nounits")}
        devices, processes = parse_nvidia_smi(raw["gpus"], raw["processes"])
    else:
        raise ValueError("Unknown device platform")
    if set(device_ids) - devices.keys():
        raise ValueError("Requested physical device is absent from vendor memory report")
    selected = [p for p in processes if p["device_id"] in device_ids]
    unexpected = [p for p in selected if p["pid"] not in allowed_pids]
    if unexpected:
        raise ValueError(f"Other device processes would contaminate performance evidence: {unexpected}")
    if {p["device_id"] for p in selected} != set(device_ids):
        raise ValueError("Serving processes are not visible on every selected device")
    devices = {i: devices[i] for i in device_ids}
    return {"started_at_unix": started, "completed_at_unix": time.time(),
            "devices": devices, "processes": selected,
            "sum_used_bytes": sum(d["used_bytes"] for d in devices.values()), "raw": raw}
