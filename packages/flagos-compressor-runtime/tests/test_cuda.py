"""Native CUDA oracle and registration checks in the pinned official image."""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("No available NVIDIA GPU", allow_module_level=True)
pytest.importorskip("vllm")

from flagos_compressor_runtime.contract import Scheme
from flagos_compressor_runtime.cuda import CompressorCUDALinearMethod, CompressorCUDAMoEMethod, native_config
from test_contract import packed


@pytest.mark.parametrize("order", ["fl,flagos_compressor", "flagos_compressor,fl"])
def test_cuda_registration_preserves_stock_gptq(order):
    code = """
from importlib.metadata import entry_points
from vllm.model_executor.layers.quantization import get_quantization_config
stock = get_quantization_config('gptq')
plugins = {e.name: e for e in entry_points(group='vllm.general_plugins')}
import sys
for name in sys.argv[1].split(','):
    plugins[name].load()()
from vllm.platforms import current_platform
assert type(current_platform).__module__.startswith('vllm_fl.')
assert get_quantization_config('gptq') is stock
assert get_quantization_config('flagos_compressor_cuda').__module__.startswith('flagos_compressor_runtime.')
"""
    subprocess.run([sys.executable, "-c", code, order], check=True, timeout=120,
                   env={**os.environ, "VLLM_PLUGINS": order})


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("signed_scales", [False, True])
@pytest.mark.parametrize("tokens", [1, 17])
def test_native_marlin_matches_independent_float_oracle(bits, dtype, signed_scales, tokens, monkeypatch):
    # Supply a single-rank context without starting a distributed server.
    # The quantizer, repacker and GEMM execute on the actual NVIDIA device.
    import vllm.config
    import vllm.model_executor.parameter as parameter
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 1)
    config = SimpleNamespace(kernel_config=SimpleNamespace(
        linear_backend="marlin", linear_backend_per_quant=None))
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: config)
    method = CompressorCUDALinearMethod(Scheme(bits, 128), "test.linear")
    method.source_modules = ["test.linear"]
    layer = torch.nn.Module()
    with torch.device("cuda"):
        method.create_weights(layer, 256, [256], 256, 256, dtype,
                              weight_loader=lambda *args: None)
    value, expected = packed(bits, k=256, n=256, signed_scales=signed_scales)
    for name in ("qweight", "qzeros", "scales"):
        getattr(layer, name).data.copy_(getattr(value, name))
    method.process_weights_after_loading(layer)
    inputs = torch.randn(tokens, 256, device="cuda", dtype=dtype)
    actual = method.apply(layer, inputs).float()
    reference = inputs.float() @ expected.to("cuda").t()
    assert (actual - reference).norm() / reference.norm() < .012
    assert layer.qweight.dtype == torch.int32


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("hidden,intermediate", [(256, 128), (128, 256), (256, 256)])
def test_native_moe_group_boundary_matches_float_oracle(bits, hidden, intermediate):
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
    from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import WNA16MoEBackend

    # Exercise the actual weight preparation and fused GEMMs without starting
    # a model server. Kernel scheduler construction is irrelevant to this oracle;
    # full TP loading and scheduling are covered by smoke_model.py.
    method = object.__new__(CompressorCUDAMoEMethod)
    method.quant_config = native_config(Scheme(bits, 128))
    method.input_dtype = None
    method.wna16_moe_backend = WNA16MoEBackend.MARLIN
    method._init_audit(Scheme(bits, 128), "oracle.experts")
    method.source_modules = ["oracle.experts"]
    method._setup_kernel = lambda layer: None
    layer = torch.nn.Module()
    layer.hidden_size = hidden
    layer.intermediate_size_per_partition = intermediate
    layer._loaded_expert_biases = set()
    reference_weights = {}
    for stem, k, n in (("w13", hidden, 2 * intermediate), ("w2", intermediate, hidden)):
        experts = [packed(bits, k=k, n=n, seed=1000 * e + bits) for e in range(4)]
        for suffix in ("qweight", "qzeros", "scales"):
            value = torch.stack([getattr(p, suffix) for p, _ in experts]).cuda()
            if suffix == "scales":
                value = value.to(torch.bfloat16)
            layer.register_parameter(stem + "_" + suffix,
                                     torch.nn.Parameter(value, requires_grad=False))
        reference_weights[stem] = [weight.cuda() for _, weight in experts]
    method.process_weights_after_loading(layer)
    torch.manual_seed(100)
    inputs = torch.randn(7, hidden, device="cuda", dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3], [3, 2]],
                       device="cuda", dtype=torch.int32)
    weights = torch.rand(7, 2, device="cuda")
    weights /= weights.sum(-1, keepdim=True)
    actual = fused_marlin_moe(inputs, layer.w13_qweight, layer.w2_qweight,
                              None, None, layer.w13_scales, layer.w2_scales,
                              weights, ids, method.quant_config.quant_type.id).float()
    expected = torch.zeros_like(inputs, dtype=torch.float32)
    for row in range(len(inputs)):
        for slot in range(2):
            expert = int(ids[row, slot])
            gate, up = (inputs[row].float() @ reference_weights["w13"][expert].t()).chunk(2)
            value = (torch.nn.functional.silu(gate) * up).to(inputs.dtype).float()
            expected[row] += (value @ reference_weights["w2"][expert].t()) * weights[row, slot]
    assert (actual - expected).norm() / expected.norm() < .025
