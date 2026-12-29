"""Check the packaged host solver against the pinned reference on actual NPU."""

import os
import subprocess
import sys

import pytest
import torch

pytest.importorskip("torch_npu")
if not torch.npu.is_available():
    pytest.skip("No available NPU", allow_module_level=True)

from flagos_compressor_runtime.gdn_host import reference_host_solve
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule


@pytest.mark.parametrize("heads", [8, 24])
@pytest.mark.parametrize("length", [129, 2048, 4096])
@pytest.mark.parametrize("initial", [False, True])
def test_output_and_final_state_are_bitwise_equal(heads, length, initial):
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.manual_seed(1000 + heads + length + initial)
    values = [
        torch.randn((1, length, heads, 128), device="npu", dtype=torch.bfloat16)
        for _ in range(3)
    ]
    values += [
        -torch.rand((1, length, heads), device="npu"),
        torch.rand((1, length, heads), device="npu", dtype=torch.bfloat16),
    ]
    state = torch.randn((1, heads, 128, 128), device="npu") if initial else None
    kwargs = dict(output_final_state=True, use_qk_l2norm_in_kernel=True)
    expected = torch_chunk_gated_delta_rule(
        *values, initial_state=state.clone() if initial else None, **kwargs
    )
    observed = reference_host_solve(
        *values, initial_state=state.clone() if initial else None, **kwargs
    )
    torch.npu.synchronize()
    for a, b in zip(expected, observed):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(a, b)


def test_native_inputs_with_unsupported_chunk_size_are_rejected():
    q = torch.zeros(1, 8, 24, 128, device="npu", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="64-token chunks"):
        reference_host_solve(q, q, q, q[..., 0], q[..., 0], chunk_size=32)


@pytest.mark.parametrize("order", ["fl,flagos_compressor", "flagos_compressor,fl"])
def test_both_plugin_orders_select_the_guarded_hook(order):
    environment = dict(os.environ)
    environment.update(
        VLLM_PLUGINS="fl,flagos_compressor",
        VLLM_FL_PLATFORM="ascend",
        FLAGOS_COMPRESSOR_NPU_FAST_GDN="0",
        FLAGOS_COMPRESSOR_NPU_GDN_FP32_SOLVE="0",
        FLAGOS_COMPRESSOR_NPU_GDN_HOST_SOLVE="1",
        FLAGOS_COMPRESSOR_NPU_OFFLOAD_SWAP="1",
        VLLM_WEIGHT_OFFLOADING_DISABLE_UVA="1",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from importlib.metadata import entry_points
plugins = {p.name: p for p in entry_points(group='vllm.general_plugins')}
for name in sys.argv[1].split(','):
    plugins[name].load()()
from vllm_fl.dispatch.backends.vendor.ascend.impl import gdn_reference
from vllm.model_executor.offloader.uva import UVAOffloader
from flagos_compressor_runtime.gdn_host import reference_host_solve
from flagos_compressor_runtime.offload_swap import _SOURCE_SHA, _LOADING_SHA
assert gdn_reference.torch_chunk_gated_delta_rule is reference_host_solve
assert UVAOffloader._maybe_offload_to_cpu._compressor_offload_swap_sha == (_SOURCE_SHA, _LOADING_SHA)
# Repeated registration must leave the selected implementation intact.
plugins['flagos_compressor'].load()()
assert gdn_reference.torch_chunk_gated_delta_rule is reference_host_solve
print('guarded_plugin_order_passed')
""",
            order,
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "guarded_plugin_order_passed" in result.stdout
