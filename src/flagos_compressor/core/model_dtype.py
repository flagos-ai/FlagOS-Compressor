"""Infer a model's default floating-point dtype from config and parameters."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping

import torch
from torch import nn

from flagos_compressor.core.dtypes import dtype_name, parse_dtype


_MAIN_FLOAT_DTYPES = {torch.float16, torch.float32, torch.bfloat16}


def _active_model_config(config):
    if config is None:
        return None
    getter = getattr(config, "get_text_config", None)
    if not callable(getter):
        return config
    for kwargs in ({"decoder": True}, {}):
        try:
            active = getter(**kwargs)
        except (TypeError, ValueError):
            continue
        if active is not None:
            return active
    return config


def _config_dtype(config) -> torch.dtype | None:
    if config is None:
        return None
    for name in ("dtype", "torch_dtype"):
        if isinstance(config, Mapping):
            value = config.get(name)
        else:
            value = getattr(config, name, None)
        if value is None:
            continue
        try:
            dtype = parse_dtype(value)
        except (TypeError, ValueError):
            continue
        if dtype in _MAIN_FLOAT_DTYPES:
            return dtype
    return None


def _find_config_path(root, target) -> tuple[str | int, ...]:
    if root is target:
        return ()
    visited: set[int] = set()

    def visit(value, path):
        if value is target:
            return path
        if isinstance(value, (str, bytes, int, float, bool, type(None))):
            return None
        identity = id(value)
        if identity in visited:
            return None
        visited.add(identity)
        if isinstance(value, Mapping):
            for key, child in value.items():
                result = visit(child, path + (key,))
                if result is not None:
                    return result
            return None
        if isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                result = visit(child, path + (index,))
                if result is not None:
                    return result
            return None
        attributes = getattr(value, "__dict__", None)
        if not attributes:
            return None
        for key, child in attributes.items():
            if key.startswith("_"):
                continue
            result = visit(child, path + (key,))
            if result is not None:
                return result
        return None

    return visit(root, ()) or ()


def infer_model_dtype(model: nn.Module) -> tuple[torch.dtype, tuple[str | int, ...]]:
    """Return the default model dtype and its path in the root config.

    A supported dtype declared by the active text config is the model default.
    When no declaration is available, the dtype with the most floating-point
    parameter elements is used. Equal counts are rejected because they do not
    identify a default precision.
    """
    config = getattr(model, "config", None)
    active_config = _active_model_config(config)
    declared = _config_dtype(active_config) or _config_dtype(config)
    counts = Counter()
    for parameter in model.parameters():
        if parameter.is_floating_point() and parameter.dtype in _MAIN_FLOAT_DTYPES:
            counts[parameter.dtype] += parameter.numel()
    if declared is not None:
        dtype = declared
    elif counts:
        largest = max(counts.values())
        candidates = [dtype for dtype, count in counts.items() if count == largest]
        if len(candidates) != 1:
            observed = ", ".join(
                f"{dtype_name(dtype)}={count}" for dtype, count in counts.items()
            )
            raise ValueError(
                "Cannot infer the model's main floating-point dtype from mixed "
                f"parameters with equal counts: {observed}"
            )
        dtype = candidates[0]
    else:
        raise ValueError("Cannot infer the model's main floating-point dtype")
    return dtype, _find_config_path(config, active_config)


__all__ = ["infer_model_dtype"]
