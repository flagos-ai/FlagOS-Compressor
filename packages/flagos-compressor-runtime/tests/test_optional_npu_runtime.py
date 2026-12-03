"""Optional hooks must be selected explicitly and reject unverified native code."""

import hashlib
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import flagos_compressor_runtime
from flagos_compressor_runtime import gdn_host
from flagos_compressor_runtime.offload_swap import swap_parameter_storage


FLAGS = (
    "FLAGOS_COMPRESSOR_NPU_FAST_GDN",
    "FLAGOS_COMPRESSOR_NPU_GDN_FP32_SOLVE",
    "FLAGOS_COMPRESSOR_NPU_GDN_HOST_SOLVE",
    "FLAGOS_COMPRESSOR_NPU_OFFLOAD_SWAP",
)


@pytest.fixture
def registration(monkeypatch):
    for flag in FLAGS:
        monkeypatch.delenv(flag, raising=False)
    monkeypatch.setenv("VLLM_PLUGINS", "fl,flagos_compressor")
    monkeypatch.setenv("VLLM_FL_PLATFORM", "ascend")
    platform = SimpleNamespace(device_type="npu")
    vllm = ModuleType("vllm")
    vllm.ModelRegistry = SimpleNamespace(register_model=Mock())
    platforms = ModuleType("vllm.platforms")
    platforms.current_platform = platform
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
    calls = {}
    for module, function in [
        ("vllm", "register_config"),
        ("cuda", "register_config"),
        ("gdn", "enable_fast_prefill"),
        ("gdn_fp32", "enable_fp32_prefill_solve"),
        ("offload_swap", "enable"),
    ]:
        fake = ModuleType("flagos_compressor_runtime." + module)
        calls[module] = Mock()
        setattr(fake, function, calls[module])
        monkeypatch.setitem(sys.modules, fake.__name__, fake)
    calls["gdn_host"] = Mock()
    monkeypatch.setattr(gdn_host, "enable_host_prefill_solve", calls["gdn_host"])
    return platform, calls


@pytest.mark.parametrize("plugins", ["", "fl", "another_plugin"])
def test_unselected_package_does_not_enable_hooks(registration, monkeypatch, plugins):
    _, calls = registration
    monkeypatch.setenv("VLLM_PLUGINS", plugins)
    for flag in FLAGS:
        monkeypatch.setenv(flag, "1")
    flagos_compressor_runtime.register()
    assert not any(call.called for call in calls.values())


@pytest.mark.parametrize(
    "host,swap", [(False, False), (True, False), (False, True), (True, True)]
)
def test_only_selected_npu_hooks_are_enabled(registration, monkeypatch, host, swap):
    _, calls = registration
    monkeypatch.setenv(FLAGS[2], str(int(host)))
    monkeypatch.setenv(FLAGS[3], str(int(swap)))
    flagos_compressor_runtime.register()
    calls["vllm"].assert_called_once_with()
    assert calls["gdn_host"].call_count == int(host)
    assert calls["offload_swap"].call_count == int(swap)
    assert not any(calls[k].called for k in ["cuda", "gdn", "gdn_fp32"])


@pytest.mark.parametrize("enabled", [(0, 1), (0, 2), (1, 2), (0, 1, 2)])
def test_conflicting_gdn_flags_fail_before_enabling_hooks(
    registration, monkeypatch, enabled
):
    _, calls = registration
    for index in (*enabled, 3):
        monkeypatch.setenv(FLAGS[index], "1")
    with pytest.raises(RuntimeError, match="only one optional GDN"):
        flagos_compressor_runtime.register()
    assert not any(call.called for call in calls.values())


def test_cuda_does_not_load_npu_extensions(registration, monkeypatch):
    platform, calls = registration
    platform.device_type = "cuda"
    for flag in FLAGS:
        monkeypatch.setenv(flag, "1")
    flagos_compressor_runtime.register()
    calls["cuda"].assert_called_once_with()
    assert not any(call.called for name, call in calls.items() if name != "cuda")
    sys.modules["vllm"].ModelRegistry.register_model.assert_called_once_with(
        "CompressorDeepseekV4CUDAForCausalLM",
        "flagos_compressor_runtime.deepseek_cuda:CompressorDeepseekV4CUDAForCausalLM",
    )
    assert "flagos_compressor_runtime.deepseek_cuda" not in sys.modules


@pytest.fixture
def native_loader(monkeypatch):
    monkeypatch.setattr(gdn_host, "_LIBRARY", None)
    monkeypatch.setattr(gdn_host, "_LIBRARY_PATH", None)
    loader = Mock(return_value=SimpleNamespace(lower_solve=Mock()))
    monkeypatch.setattr(gdn_host.ctypes, "CDLL", loader)
    return loader


@pytest.mark.parametrize("exists", [False, True])
def test_missing_or_modified_library_is_rejected_before_load(
    tmp_path, monkeypatch, native_loader, exists
):
    path = tmp_path / "solver.so"
    if exists:
        path.write_bytes(b"unverified replacement")
    monkeypatch.setenv("FLAGOS_COMPRESSOR_NPU_GDN_HOST_LIBRARY", str(path))
    with pytest.raises(RuntimeError, match="differs from|Build the pinned"):
        gdn_host.library()
    native_loader.assert_not_called()


def test_explicit_library_path_is_verified_then_cached(
    tmp_path, monkeypatch, native_loader
):
    path = tmp_path / "solver.so"
    path.write_bytes(b"test fixture; native math is checked separately on NPU")
    monkeypatch.setenv("FLAGOS_COMPRESSOR_NPU_GDN_HOST_LIBRARY", str(path))
    monkeypatch.setattr(
        gdn_host, "LIBRARY_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()
    )
    assert gdn_host.library() is native_loader.return_value
    assert gdn_host.library() is native_loader.return_value
    native_loader.assert_called_once_with(str(path.resolve()))
    assert gdn_host._LIBRARY_PATH == str(path.resolve())


def test_native_solver_cannot_accept_cpu_inputs():
    with pytest.raises(ValueError, match="native FP32"):
        gdn_host._HostSolve().__torch_function__(
            torch.linalg.solve_triangular,
            (),
            (torch.eye(64), torch.ones(64, 128)),
            {"upper": False, "unitriangular": True},
        )


def test_offload_swap_rejects_unrelated_cpu_transfers():
    parameter = torch.nn.Parameter(torch.ones(8), requires_grad=False)
    with pytest.raises(ValueError, match="CPU/NPU"):
        swap_parameter_storage(parameter, torch.zeros_like(parameter))
