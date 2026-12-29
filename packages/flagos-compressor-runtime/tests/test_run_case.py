"""Exercise the release CLI without loading a model or claiming device support."""

from pathlib import Path
import shlex
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_case.py"


def invoke(tmp_path, *extra, case="qwen3.6-27b-gptq-w4"):
    return subprocess.run(
        [
            sys.executable, str(SCRIPT), case,
            "--input", str(tmp_path / "model"),
            "--output", str(tmp_path / "output"),
            "--calibration-data", str(tmp_path / "data.jsonl"),
            "--dry-run", *extra,
        ],
        text=True, capture_output=True,
    )


@pytest.mark.parametrize("device,backend", [(None, "npu"), ("cuda:1", "cuda")])
def test_dry_run_selects_device_backend_without_creating_output(tmp_path, device, backend):
    result = invoke(tmp_path, *(["--device", device] if device else []))
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout)
    assert command[command.index("--backend") + 1] == backend
    assert command[command.index("--device") + 1] == (device or "npu:0")
    assert command[command.index("--method") + 1] == "gptq"
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("device", ["cuda:", "cuda:-1", "cuda:0:1", "unknown:0"])
def test_invalid_release_device_fails_before_output_creation(tmp_path, device):
    result = invoke(tmp_path, "--device", device)
    assert result.returncode != 0
    assert "npu[:INDEX] or cuda[:INDEX]" in result.stderr
    assert not (tmp_path / "output").exists()


def test_cuda_keeps_frozen_calibration_data_guard(tmp_path):
    (tmp_path / "data.jsonl").write_text('{"text":"unapproved replacement corpus"}\n')
    result = invoke(tmp_path, "--device", "cuda:0", case="qwen3.6-35b-a3b-awq-w4")
    assert result.returncode != 0
    assert "frozen SHA256" in result.stderr
    assert not (tmp_path / "output").exists()
