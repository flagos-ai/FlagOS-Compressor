"""Release finished floating weights in an export-only calibration run."""

from __future__ import annotations

import ctypes
import gc
import torch
from torch import nn


def release_finished_weights(layer_name, layer, results):
    """Keep packed results and all floating exceptions required by export.

    Call only after this layer's outputs have been propagated. The resulting
    model is an export container and cannot be used for another float forward.
    """
    prefix = layer_name + "."
    released = 0
    for name in results:
        if not name.startswith(prefix):
            raise ValueError(f"Packed result {name} does not belong to {layer_name}")
        module = layer.get_submodule(name[len(prefix) :])
        weight = module.weight
        if weight.device.type == "meta":
            continue
        released += weight.numel() * weight.element_size()
        module.weight = nn.Parameter(
            torch.empty_like(weight, device="meta"), requires_grad=weight.requires_grad
        )
    return released


def reclaim_host_memory():
    """Collect dead tensors and return unused libc heap pages where supported."""
    collected = gc.collect()
    try:
        trim = ctypes.CDLL(None).malloc_trim
    except AttributeError:
        return collected
    trim.argtypes = [ctypes.c_size_t]
    trim.restype = ctypes.c_int
    trim(0)
    return collected
