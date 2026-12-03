from pathlib import Path

import pytest

from flagos_compressor_runtime.memory import MIB, parse_npu_smi, parse_nvidia_smi, sample_memory

NPU = """
| 1 Ascend910 | OK | 160.0 43 0 / 0 |
| 0 2 | 0000:99:00.0 | 0 0 / 0 44895/ 65536 |
| 1 Ascend910 | OK | - 41 0 / 0 |
| 1 3 | 0000:9B:00.0 | 0 0 / 0 44341/ 65536 |
| NPU Chip | Process id | Process name | Process memory(MB) |
| 1 0 | 100 | VLLMWorker_TP | 32271 |
| 1 0 | 200 | VLLMWorker_TP | 9252 |
| 1 1 | 101 | VLLMWorker_TP | 32271 |
"""


def test_npu_physical_id_mapping_and_exact_total_memory():
    devices, processes = parse_npu_smi(NPU)
    assert devices[2]["used_bytes"] == 44895 * MIB
    assert devices[3]["total_bytes"] == 65536 * MIB
    assert [(p["device_id"], p["pid"]) for p in processes] == [(2, 100), (2, 200), (3, 101)]
    with pytest.raises(ValueError, match="exact HBM"):
        parse_npu_smi("HBM Usage Rate(%): 54")  # Rounded percentages are insufficient.


def test_nvidia_process_mapping_uses_uuid_not_row_order():
    devices, processes = parse_nvidia_smi("6, GPU-A, 24000, 140000\n7, GPU-B, 25000, 140000\n",
                                          "101, GPU-B, 24000\n100, GPU-A, 23000\n")
    assert devices[7]["used_bytes"] == 25000 * MIB
    assert [p["device_id"] for p in processes] == [7, 6]


def test_memory_sampling_rejects_other_service_and_missing_worker(monkeypatch):
    monkeypatch.setattr("subprocess.check_output", lambda *a, **kw: NPU)
    with pytest.raises(ValueError, match="contaminate"):
        sample_memory("npu", [2, 3], {100, 101})
    sample = sample_memory("npu", [2, 3], {100, 101, 200})
    assert sample["sum_used_bytes"] == (44895 + 44341) * MIB
    monkeypatch.setattr("subprocess.check_output", lambda *a, **kw: NPU.replace("| 1 1 | 101 | VLLMWorker_TP | 32271 |", ""))
    with pytest.raises(ValueError, match="every selected device"):
        sample_memory("npu", [2, 3], {100, 101, 200})


NPU_26 = NPU.replace(
    "| Process memory(MB) |", "| Process memory(MB) | Process id in container |"
).replace("| 32271 |", "| 32271 | 359 |"
).replace("| 9252 |", "| 9252 | NA |")


def test_npu_26_uses_host_pids_and_detects_foreign_process(monkeypatch):
    devices, processes = parse_npu_smi(NPU_26)
    assert (devices, processes) == parse_npu_smi(NPU)
    monkeypatch.setattr("subprocess.check_output", lambda *a, **kw: NPU_26)
    with pytest.raises(ValueError, match="contaminate"):
        sample_memory("npu", [2, 3], {100, 101})
    sample_memory("npu", [2, 3], {100, 101, 200})


@pytest.mark.parametrize("output, message", [
    (NPU.split("| NPU Chip")[0], "Missing NPU process table"),
    (NPU_26.replace("Process id in container", "Unknown column"), "Unsupported"),
    (NPU_26.replace("| 9252 | NA |", "| 9252 |"), "Malformed"),
    (NPU_26.replace("| 9252 | NA |", "| N/A | NA |"), "Malformed"),
    (NPU_26.replace("| 1 0 | 200 |", "| 2 0 | 200 |"), "unknown device"),
])
def test_incomplete_or_unrecognized_npu_process_table_is_not_idle(output, message):
    with pytest.raises(ValueError, match=message):
        parse_npu_smi(output)


def test_npu_26_native_table_keeps_all_19_host_process_rows():
    output = (Path(__file__).parent / "fixtures/npu-smi-26.2-host110.txt").read_text()
    devices, processes = parse_npu_smi(output)
    assert len(devices) == 16
    assert len(processes) == 19
    assert {p["device_id"] for p in processes} == set(range(16))
    assert processes[0] == {"device_id": 0, "pid": 76778, "used_bytes": 33491 * MIB}
    assert processes[1] == {"device_id": 1, "pid": 3187365, "used_bytes": 103 * MIB}
