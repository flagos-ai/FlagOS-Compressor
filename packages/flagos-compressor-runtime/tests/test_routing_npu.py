"""Real NPU coverage with the same global FlagGems dispatch as full serving."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")
if not torch.npu.is_available():
    pytest.skip("No available NPU", allow_module_level=True)

import flag_gems
from flagos_compressor_runtime.contract import Scheme
from flagos_compressor_runtime.moe import CompressorNPUMoEMethod, expert_routes
from test_contract import packed


@pytest.mark.parametrize("tokens", [1, 17, 256, 4096])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_routes_preserve_every_row_slot_with_gems(tokens, dtype):
    # Strided inputs, inactive experts and duplicate routes must preserve the
    # original row-major positions rather than coalescing repeated expert IDs.
    host = (torch.arange(tokens * 16).reshape(tokens, 16) % 256).to(dtype)
    host[:, 14] = host[:, 0]
    reference = {}
    for row, values in enumerate(host[:, ::2].tolist()):
        for slot, expert in enumerate(values):
            reference.setdefault(expert, []).append([row, slot])
    device = host.npu()[:, ::2]
    with flag_gems.use_gems():
        result = list(expert_routes(device))
        torch.npu.synchronize()
    assert [expert for expert, _ in result] == sorted(reference)
    for expert, positions in result:
        assert positions.device.type == "npu" and positions.dtype == torch.int64
        assert positions.T.cpu().tolist() == reference[expert]


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("grouped", [False, True])
def test_large_moe_gems_matches_independent_float_oracle(bits, grouped, monkeypatch):
    monkeypatch.setenv("FLAGOS_COMPRESSOR_NPU_GROUPED_MOE", str(int(grouped)))
    torch.manual_seed(179)
    config = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(use_ep=False),
        has_bias=False,
        activation=SimpleNamespace(value="silu"),
        w13_num_shards=2,
        swiglu_limit=None,
    )
    method = CompressorNPUMoEMethod(Scheme(bits, 128), config, "routing.large")
    method.source_modules = ["routing.large"]
    layer = torch.nn.Module()
    layer.expert_map = None
    layer.apply_router_weight_on_input = False
    reference = {}
    for stem, k, n in (("w13", 256, 512), ("w2", 256, 256)):
        values = [packed(bits, k, n, seed=37 + i, signed_scales=True) for i in range(4)]
        reference[stem] = [v[1] for v in values]
        for suffix in ("qweight", "qzeros", "scales"):
            tensor = torch.stack([getattr(v[0], suffix) for v in values])
            if suffix == "scales":
                tensor = tensor.to(torch.bfloat16)
            layer.register_parameter(
                stem + "_" + suffix,
                torch.nn.Parameter(tensor.npu(), requires_grad=False),
            )
    method.process_weights_after_loading(layer)
    x = (torch.randn(4096, 256) * 0.01).to(torch.bfloat16)
    ids = torch.randint(0, 4, (4096, 8), dtype=torch.int32)
    routes = torch.rand(4096, 8)
    routes /= routes.sum(-1, keepdim=True)
    x_device, routes_device, ids_device = x.npu(), routes.npu(), ids.npu()
    with flag_gems.use_gems():
        actual = method.apply(layer, x_device, routes_device, ids_device).cpu().float()
    oracle = torch.zeros_like(x, dtype=torch.float32)
    for slot in range(8):
        for expert in range(4):
            selected = ids[:, slot] == expert
            gate, up = (x[selected].float() @ reference["w13"][expert].T).chunk(2, -1)
            hidden = (torch.nn.functional.silu(gate) * up).to(x.dtype).float()
            oracle[selected] += (hidden @ reference["w2"][expert].T) * routes[
                selected, slot, None
            ]
    error = (actual - oracle).norm() / oracle.norm()
    assert torch.isfinite(actual).all() and error < 0.025
    assert all(
        p.dtype == (torch.int32 if bits == 4 else torch.int8) for p in layer.w13_qweight
    )
