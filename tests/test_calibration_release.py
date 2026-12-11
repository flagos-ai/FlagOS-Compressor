import copy
import json
import os

import pytest
import torch
from torch import nn

from flagos_compressor.calibration.runner import quantize_model_sequential
from flagos_compressor.core.policy import AWQPolicy, QuantizationPolicy
from flagos_compressor.formats.native_quantized import _state_for_export


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(8, 8, bias=True)
        self.auxiliary = nn.Linear(8, 8, bias=True)

    def forward(self, hidden_states):
        return self.q_proj(hidden_states) + self.auxiliary(hidden_states)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(8)
        self.self_attn = Attention()

    def forward(self, hidden_states):
        return self.self_attn(self.input_layernorm(hidden_states))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bits", [4, 8])
@torch.no_grad()
def test_release_preserves_following_layer_quantization_and_export(
    tmp_path, dtype, bits
):
    device_name = os.environ.get("FLAGOS_RELEASE_TEST_DEVICE", "cpu")
    if device_name.startswith("npu"):
        import torch_npu  # noqa: F401
    device = torch.device(device_name)
    torch.manual_seed(129)
    source = nn.Module()
    source.layers = nn.ModuleList([Block(), Block()])
    source.to(dtype).eval()
    samples = [((torch.randn(1, 12, 8, dtype=dtype),), {}) for _ in range(3)]
    policy = QuantizationPolicy(
        selections=(),
        include_names=(r"self_attn\.q_proj\.weight$",),
        method="awq",
        format="gptq",
        group_size=8,
        num_bits=bits,
        awq=AWQPolicy(n_grid=2, zero_point=False, scale_mode="power_of_two"),
    )
    exported = []
    reports = []
    for release in [False, True]:
        model = copy.deepcopy(source)
        path = tmp_path / str(release)
        path.mkdir()
        quantized = quantize_model_sequential(
            [(f"layers.{i}", layer) for i, layer in enumerate(model.layers)],
            copy.deepcopy(samples),
            policy,
            device=device,
            report_path=path / "calibration.json",
            awq_report_path=path / "scaling.json",
            release_finished=release,
        )
        exported.append(_state_for_export(model, quantized))
        reports.append(
            [
                json.loads((path / name).read_text())
                for name in ["calibration.json", "scaling.json"]
            ]
        )
        for layer in model.layers:
            assert (layer.self_attn.q_proj.weight.device.type == "meta") == release
            assert layer.self_attn.q_proj.bias.device.type == "cpu"
            assert layer.self_attn.auxiliary.weight.device.type == "cpu"
            assert layer.input_layernorm.weight.device.type == "cpu"
    assert exported[0].keys() == exported[1].keys()
    for name in exported[0]:
        torch.testing.assert_close(exported[0][name], exported[1][name], rtol=0, atol=0)
    # Wall-clock duration differs between runs; coverage, scales, clipping,
    # fallback decisions, and all exported tensors must remain identical.
    for run_reports in reports:
        for layer_report in run_reports[0]["layers"]:
            layer_report.pop("elapsed_seconds")
    assert reports[0] == reports[1]
