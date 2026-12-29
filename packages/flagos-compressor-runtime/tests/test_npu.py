"""Run inside the locked image; compares real native kernels to float oracles."""

from types import SimpleNamespace
import os
import subprocess
import sys
import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
if not torch.npu.is_available():
    pytest.skip("No available NPU", allow_module_level=True)

from flagos_compressor_runtime.packing import repack, weight_matmul  # noqa: E402
from test_contract import packed  # noqa: E402


@pytest.mark.parametrize("order", ["fl,flagos_compressor", "flagos_compressor,fl"])
def test_plugin_order_preserves_stock_quantization(order):
    code = """
from importlib.metadata import entry_points
from vllm.model_executor.layers.quantization import get_quantization_config
stock = get_quantization_config('gptq')
plugins = {e.name: e for e in entry_points(group='vllm.general_plugins')}
import sys
for name in sys.argv[1].split(','):
    plugins[name].load()()
from vllm.platforms import current_platform
assert current_platform.__module__.startswith('vllm_fl.')
assert get_quantization_config('gptq') is stock
assert get_quantization_config('flagos_compressor_npu').__module__.startswith('flagos_compressor_runtime.')
import os
if os.getenv('FLAGOS_COMPRESSOR_NPU_FAST_GDN') == '1':
    from vllm_fl.dispatch.backends.vendor.ascend.impl import gdn_reference
    from flagos_compressor_runtime.gdn import single_sequence_chunk
    assert gdn_reference.torch_chunk_gated_delta_rule is single_sequence_chunk
if os.getenv('FLAGOS_COMPRESSOR_NPU_GDN_FP32_SOLVE') == '1':
    from vllm_fl.dispatch.backends.vendor.ascend.impl import gdn_reference
    from flagos_compressor_runtime.gdn_fp32 import reference_fp32_solve
    assert gdn_reference.torch_chunk_gated_delta_rule is reference_fp32_solve
"""
    subprocess.run(
        [sys.executable, "-c", code, order],
        check=True,
        timeout=120,
        env={**os.environ, "VLLM_PLUGINS": order, "VLLM_FL_PLATFORM": "ascend"},
    )


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("tokens", [1, 17])
@pytest.mark.parametrize("k", [128, 256])
def test_native_repacked_matmul_agrees_with_checkpoint(bits, dtype, tokens, k):
    value, expected = packed(bits, k=k, n=256)
    weight, scales = repack(value.qweight, value.qzeros, value.scales.to(dtype), bits)
    x = torch.randn(tokens, k).to(dtype)
    y = weight_matmul(x.npu(), weight.npu(), scales.npu()).cpu().float()
    reference = x.float() @ expected.t()
    assert (y - reference).norm() / reference.norm() < 0.012


@pytest.mark.parametrize("bits", [4, 8])
def test_native_autoround_signed_scales(bits):
    value, expected = packed(bits, k=256, n=256, signed_scales=True)
    weight, scales = repack(value.qweight, value.qzeros, value.scales, bits)
    x = torch.randn(17, 256).to(torch.bfloat16)
    actual = (
        weight_matmul(x.npu(), weight.npu(), scales.to(x.dtype).npu()).cpu().float()
    )
    reference = x.float() @ expected.t()
    assert (actual - reference).norm() / reference.norm() < 0.012


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("input_weighted", [False, True])
@pytest.mark.parametrize("cpu_offload", [False, True])
@pytest.mark.parametrize("grouped", [False, True])
def test_moe_routing_accumulation_matches_independent_oracle(
    bits, input_weighted, cpu_offload, grouped, monkeypatch
):
    from flagos_compressor_runtime.moe import CompressorNPUMoEMethod
    from flagos_compressor_runtime.contract import Scheme

    monkeypatch.setenv("FLAGOS_COMPRESSOR_NPU_GROUPED_MOE", str(int(grouped)))
    config = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(use_ep=False),
        has_bias=False,
        activation=SimpleNamespace(value="silu"),
        w13_num_shards=2,
        swiglu_limit=None,
    )
    method = CompressorNPUMoEMethod(Scheme(bits, 128), config, "test.experts")
    assert method.grouped_int4 == (grouped and bits == 4)
    assert method.grouped_int8 == (grouped and bits == 8)
    method.source_modules = ["test.experts"]
    layer = torch.nn.Module()
    layer.expert_map = None
    layer.apply_router_weight_on_input = input_weighted
    if cpu_offload:
        layer._compressor_cpu_qweight_stems = {"w13", "w2"}
    reference_weights = {}
    for stem, k, n in (("w13", 256, 512), ("w2", 256, 256)):
        experts = [packed(bits, k, n, seed=bits + 1000 * expert) for expert in range(4)]
        for suffix in ("qweight", "qzeros", "scales"):
            tensor = torch.stack([getattr(value, suffix) for value, _ in experts])
            if suffix == "scales":
                tensor = tensor.to(torch.bfloat16)
            layer.register_parameter(
                stem + "_" + suffix,
                torch.nn.Parameter(tensor.npu(), requires_grad=False),
            )
        reference_weights[stem] = [original for _, original in experts]
    method.process_weights_after_loading(layer)
    assert all(w.storage_offset() == 0 for w in layer.w13_qweight)
    x = torch.randn(7, 256).to(torch.bfloat16)
    ids = torch.tensor(
        [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3], [3, 2]], dtype=torch.int32
    )
    weights = torch.rand(7, 2)
    weights /= weights.sum(-1, keepdim=True)
    if cpu_offload:
        assert all(p.device.type == "cpu" for p in layer.w13_qweight)
        layer.forward = lambda x, w, ids: method.apply(layer, x, w, ids)
        staged = {name: value.npu() for name, value in layer.state_dict().items()}
        actual = (
            torch.func.functional_call(
                layer, staged, (x.npu(), weights.npu(), ids.npu()), tie_weights=False
            )
            .cpu()
            .float()
        )
        assert all(p.device.type == "cpu" for p in layer.w13_qweight)
    else:
        actual = method.apply(layer, x.npu(), weights.npu(), ids.npu()).cpu().float()
    oracle = torch.zeros_like(x, dtype=torch.float32)
    for row in range(len(x)):
        for slot in range(2):
            expert = int(ids[row, slot])
            value = x[row].float()
            route = weights[row, slot]
            if input_weighted:
                value = (value * route).to(x.dtype).float()
            gate, up = (value @ reference_weights["w13"][expert].t()).chunk(2)
            hidden = (torch.nn.functional.silu(gate) * up).to(x.dtype).float()
            out = hidden @ reference_weights["w2"][expert].t()
            oracle[row] += out if input_weighted else out * route
    assert (actual - oracle).norm() / oracle.norm() < 0.025


@pytest.mark.parametrize(
    "activation,scale,error",
    [
        (1e6, 0.01, "activation exceeds"),
        (1.0, 1e6, "scale overflows"),
        (1.0, 1e-12, "scale overflows or underflows"),
        (1e4, 1.0, "product overflowed"),
    ],
)
def test_grouped_int8_moe_rejects_unrepresentable_intermediates(
    activation, scale, error
):
    from flagos_compressor_runtime.grouped_moe import _matmul

    x = torch.full((1, 128), activation, dtype=torch.bfloat16, device="npu")
    weights = [torch.full((128, 128), 127, dtype=torch.int8, device="npu")]
    scales = [torch.full((1, 128), scale, dtype=torch.bfloat16, device="npu")]
    counts = torch.ones(1, dtype=torch.int64, device="npu")
    with pytest.raises(ValueError, match=error):
        _matmul(x, weights, scales, counts)


def test_grouped_int8_moe_rejects_fp16_output_sum_overflow():
    from flagos_compressor_runtime.grouped_moe import _matmul

    # Each K-group product (48768) is representable; their sum is not FP16.
    x = torch.ones((1, 256), dtype=torch.float16, device="npu")
    weights = [torch.full((256, 128), 127, dtype=torch.int8, device="npu")]
    scales = [torch.full((2, 128), 3, dtype=torch.float16, device="npu")]
    counts = torch.ones(1, dtype=torch.int64, device="npu")
    with pytest.raises(ValueError, match="product overflowed"):
        _matmul(x, weights, scales, counts)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize(
    "tokens,experts,width,dtype,limit,padded",
    [
        (0, 4, 128, torch.bfloat16, None, False),
        (1, 4, 128, torch.bfloat16, None, False),
        (17, 6, 256, torch.float16, 0.1, False),
        (129, 131, 128, torch.bfloat16, 0.1, False),
        (3, 4, 128, torch.bfloat16, None, True),
    ],
)
def test_grouped_moe_signed_scales_clamp_and_large_expert_bank(
    bits, tokens, experts, width, dtype, limit, padded, monkeypatch
):
    from flagos_compressor_runtime.grouped_moe import grouped_moe

    torch.manual_seed(42)
    layer = SimpleNamespace(apply_router_weight_on_input=False)
    reference = {}
    for stem, n in (("w13", 2 * width), ("w2", width)):
        values = [
            packed(bits, width, n, signed_scales=True, seed=expert + 100)
            for expert in range(experts)
        ]
        converted = [
            repack(v.qweight, v.qzeros, v.scales.to(dtype), bits) for v, _ in values
        ]
        setattr(layer, stem + "_qweight", [w.npu() for w, _ in converted])
        setattr(layer, stem + "_scales", torch.stack([s for _, s in converted]).npu())
        reference[stem] = [original for _, original in values]
    x = torch.randn(tokens, width).to(dtype)
    # Two unused experts plus 129 active experts exercise the native list limit.
    active = min(experts - 2, max(2, tokens))
    ids = torch.stack(
        (torch.arange(tokens) % active, (torch.arange(tokens) + 1) % active), dim=1
    ).int()
    routes = torch.rand(tokens, 2)
    routes /= routes.sum(-1, keepdim=True)
    if padded:
        ids[0] = -1
        x[0] = float("nan")
        ids[1, 0] = -1
    calls = []
    native = torch_npu.npu_grouped_matmul

    def observed(inputs, weights, **kwargs):
        assert all(
            w.dtype == (torch.int32 if bits == 4 else torch.int8) for w in weights
        )
        if bits == 4:
            assert all(w.storage_offset() == 0 for w in weights)
        calls.append(len(weights))
        return native(inputs, weights, **kwargs)

    monkeypatch.setattr(torch_npu, "npu_grouped_matmul", observed)
    actual = grouped_moe(layer, x.npu(), routes.npu(), ids.npu(), limit).cpu().float()
    oracle = torch.zeros(tokens, width)
    for row in range(tokens):
        for slot in range(2):
            expert = int(ids[row, slot])
            if expert < 0:
                continue
            gate, up = (x[row].float() @ reference["w13"][expert].t()).chunk(2)
            if limit is not None:
                gate = gate.clamp(max=limit)
                up = up.clamp(-limit, limit)
            hidden = (torch.nn.functional.silu(gate) * up).to(dtype).float()
            oracle[row] += (hidden @ reference["w2"][expert].t()) * routes[row, slot]
    if tokens:
        assert (actual - oracle).norm() / oracle.norm() < 0.025
        expected_groups = 2 * ((len(ids.clamp(min=0).unique()) + 127) // 128)
        if bits == 8:
            expected_groups *= width // 128
        assert len(calls) == expected_groups and max(calls) <= 128
    else:
        assert actual.shape == (0, width) and not calls
