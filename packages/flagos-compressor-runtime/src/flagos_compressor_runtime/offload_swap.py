"""Experimental process-local workaround for the pinned NPU CPU offloader."""

from contextlib import contextmanager
import hashlib
import inspect
import torch
from torch.overrides import TorchFunctionMode

_LOADING_SHA = "be5e73f00b32e143fb336f36ffd5965c6f2e972200dcd6ba73eea09d7a059926"
_SOURCE_SHA = "05c166cd88ac9365cf81725839782ce84607b530e84aba9b95fe3808e1a5183d"
_ERROR = "Attempted to call `variable.set_data(tensor)`, but `variable` and `tensor` have incompatible tensor type."


def swap_parameter_storage(parameter, target_data):
    """Preserve the original Parameter object and loader metadata, using target storage."""
    if not isinstance(parameter, torch.nn.Parameter):
        raise TypeError("Offload swap requires a Parameter")
    if {parameter.device.type, target_data.device.type} != {"cpu", "npu"}:
        raise ValueError("Offload swap is limited to CPU/NPU transfers")
    if parameter.dtype != target_data.dtype or parameter.shape != target_data.shape:
        raise ValueError("Offload swap cannot change dtype or shape")
    identity = id(parameter)
    cls = type(parameter)
    metadata = dict(parameter.__dict__)
    requires_grad = parameter.requires_grad
    inference = torch.is_inference(parameter)
    with torch.inference_mode(inference):
        replacement = torch.Tensor._make_subclass(cls, target_data, requires_grad)
    replacement.__dict__.update(metadata)
    torch.utils.swap_tensors(parameter, replacement)
    assert id(parameter) == identity and type(parameter) is cls
    assert (
        parameter.device == target_data.device and parameter.dtype == target_data.dtype
    )
    assert (
        parameter.shape == target_data.shape
        and parameter.stride() == target_data.stride()
    )
    assert parameter.data_ptr() == target_data.data_ptr()
    assert parameter.requires_grad == requires_grad
    assert torch.is_inference(parameter) == inference
    assert parameter.__dict__.keys() == metadata.keys()
    assert all(parameter.__dict__[key] is value for key, value in metadata.items())
    assert parameter.is_pinned() == target_data.is_pinned()


class _TransferMode(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        try:
            return func(*args, **kwargs)
        except RuntimeError as error:
            if not (
                str(error) == _ERROR
                and getattr(func, "__name__", None) == "__set__"
                and getattr(func, "__self__", None) is torch.Tensor.data
                and len(args) == 2
                and isinstance(args[0], torch.nn.Parameter)
                and isinstance(args[1], torch.Tensor)
                and {args[0].device.type, args[1].device.type} == {"cpu", "npu"}
            ):
                raise
            parameter, target_data = args
            before = dict(
                source_device=str(parameter.device),
                target_device=str(target_data.device),
                type=type(parameter).__name__,
                shape=list(parameter.shape),
                dtype=str(parameter.dtype),
                requires_grad=parameter.requires_grad,
                inference=torch.is_inference(parameter),
                metadata_keys=sorted(parameter.__dict__),
            )
            swap_parameter_storage(parameter, target_data)
            from .audit import emit

            emit(
                "cpu_offload_storage_swap",
                parameter=before,
                original_error=str(error),
                identity_and_metadata_preserved=True,
                official_method_source_sha256=_SOURCE_SHA,
            )
            return None


def enable():
    from vllm.model_executor.offloader.uva import UVAOffloader
    from vllm.model_executor.model_loader import utils as loading_utils

    original = UVAOffloader._maybe_offload_to_cpu
    if getattr(original, "_compressor_offload_swap_sha", None) == (
        _SOURCE_SHA,
        _LOADING_SHA,
    ):
        return
    actual = hashlib.sha256(inspect.getsource(original).encode()).hexdigest()
    if actual != _SOURCE_SHA:
        raise RuntimeError(
            "Experimental offload swap requires the pinned vLLM implementation"
        )

    loading_original = loading_utils.device_loading_context
    loading_actual = hashlib.sha256(
        inspect.getsource(loading_original).encode()
    ).hexdigest()
    if loading_actual != _LOADING_SHA:
        raise RuntimeError(
            "Experimental offload swap requires the pinned loading context"
        )

    @contextmanager
    def loading_wrapped(module, target_device):
        with _TransferMode(), loading_original(module, target_device) as loaded:
            yield loaded

    def wrapped(self, module, prefix=""):
        if self.uva_offloading:
            raise RuntimeError("Experimental NPU offload swap requires UVA disabled")
        with _TransferMode():
            return original(self, module, prefix)

    wrapped._compressor_offload_swap_sha = (_SOURCE_SHA, _LOADING_SHA)
    UVAOffloader._maybe_offload_to_cpu = wrapped
    loading_utils.device_loading_context = loading_wrapped
