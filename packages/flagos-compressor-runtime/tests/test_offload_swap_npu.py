"""Preserve native Parameter identity, loader metadata and CPU/NPU storage."""

import contextlib
from unittest.mock import patch

import pytest
import torch

pytest.importorskip("torch_npu")
if not torch.npu.is_available():
    pytest.skip("No available NPU", allow_module_level=True)

from vllm.model_executor.parameter import BasevLLMParameter, ModelWeightParameter
from flagos_compressor_runtime.offload_swap import swap_parameter_storage


CASES = [
    (cls, dtype, grad, inference, default_device)
    for cls in (torch.nn.Parameter, BasevLLMParameter, ModelWeightParameter)
    for dtype in (torch.bfloat16, torch.int32)
    for grad in (
        (False, True)
        if cls is torch.nn.Parameter and dtype.is_floating_point
        else (False,)
    )
    for inference in (False, True)
    for default_device in (False, True)
]


@pytest.mark.parametrize("cls,dtype,grad,inference,default_device", CASES)
def test_native_storage_roundtrip(cls, dtype, grad, inference, default_device):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    with (
        torch.inference_mode(inference),
        torch.device("npu") if default_device else contextlib.nullcontext(),
    ):
        data = torch.full((8, 8), 3, dtype=dtype, device="npu")

        def loader(tensor, value):
            tensor.data.copy_(value)

        with (
            patch(
                "vllm.model_executor.parameter.get_tensor_model_parallel_rank",
                return_value=0,
            ),
            patch(
                "vllm.model_executor.parameter.get_tensor_model_parallel_world_size",
                return_value=1,
            ),
        ):
            if cls is torch.nn.Parameter:
                parameter = cls(data, requires_grad=grad)
                parameter.weight_loader = loader
            elif cls is BasevLLMParameter:
                parameter = cls(data=data, weight_loader=loader)
            else:
                parameter = cls(
                    data=data, weight_loader=loader, input_dim=1, output_dim=0
                )
        identity, metadata = id(parameter), dict(parameter.__dict__)
        cpu_data = parameter.data.to("cpu").pin_memory()
        swap_parameter_storage(parameter, cpu_data)
        assert torch.equal(parameter.detach(), cpu_data)
        parameter.weight_loader(parameter, torch.full_like(cpu_data, 7))
        assert parameter.detach().sum().item() == 448
        reloaded = parameter.detach().to("npu")
        assert torch.equal(reloaded.cpu(), parameter.detach())
        for target in (reloaded, cpu_data):
            swap_parameter_storage(parameter, target)
            assert id(parameter) == identity and type(parameter) is cls
            assert parameter.device == target.device
            assert parameter.data_ptr() == target.data_ptr()
            assert parameter.requires_grad == grad
            assert torch.is_inference(parameter) == inference
            assert parameter.detach().sum().item() == 448
            assert parameter.__dict__.keys() == metadata.keys()
            assert all(
                parameter.__dict__[key] is value for key, value in metadata.items()
            )
