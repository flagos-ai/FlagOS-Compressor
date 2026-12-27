"""Opt-in batched calibration and differentiable expert parallel execution."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import logging
from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .moe import LinearExperts2D
from ..quantizers.autoround import AutoRoundLinear, fake_quantize_symmetric
from ..quantizers.w8a8 import fake_quantize_input

logger = logging.getLogger(__name__)


def _merge(values, batch_sizes, path):
    first = values[0]
    if isinstance(first, torch.Tensor):
        if not all(
            isinstance(v, torch.Tensor) and v.dtype == first.dtype for v in values
        ):
            raise ValueError(f"Incompatible calibration tensors at {path}")
        # Cache positions are sequence axes, not batch axes.
        if path.endswith("cache_position"):
            if not all(torch.equal(first, v) for v in values[1:]):
                raise ValueError("Cannot batch different cache positions")
            return first
        if first.ndim and all(
            v.shape[0] == b and v.shape[1:] == first.shape[1:]
            for v, b in zip(values, batch_sizes)
        ):
            return torch.cat(values, dim=0)
        if all(torch.equal(first, v) for v in values[1:]):
            return first
        raise ValueError(f"Cannot identify calibration batch axis at {path}")
    if isinstance(first, dict):
        if not all(isinstance(v, dict) and v.keys() == first.keys() for v in values):
            raise ValueError(f"Different calibration kwargs at {path}")
        return {
            k: _merge([v[k] for v in values], batch_sizes, path + "." + k)
            for k in first
        }
    if isinstance(first, (tuple, list)):
        if not all(type(v) is type(first) and len(v) == len(first) for v in values):
            raise ValueError(f"Different calibration arguments at {path}")
        return type(first)(
            _merge([v[i] for v in values], batch_sizes, f"{path}.{i}")
            for i in range(len(first))
        )
    if first is None or isinstance(first, (bool, int, float, str)):
        if not all(v == first for v in values):
            raise ValueError(f"Different scalar calibration arguments at {path}")
        return first
    raise TypeError(
        f"Batched calibration needs an explicit adapter for {path}: {type(first).__name__}"
    )


def merge_samples(samples):
    """Concatenate independent equal-shape sequences without joining token axes."""
    sizes = []
    for args, kwargs in samples:
        hidden = args[0] if args else kwargs.get("hidden_states")
        if not isinstance(hidden, torch.Tensor) or hidden.ndim < 2:
            raise ValueError("Calibration samples need a batched hidden-state tensor")
        sizes.append(hidden.shape[0])
    args = _merge([s[0] for s in samples], sizes, "args")
    kwargs = _merge([s[1] for s in samples], sizes, "kwargs")
    return args, kwargs, sizes


def _pre_hooks(module, inputs):
    if module._backward_hooks:
        raise NotImplementedError(
            "Grouped calibration cannot bypass module backward hooks"
        )
    for key, hook in module._forward_pre_hooks.items():
        if key in module._forward_pre_hooks_with_kwargs:
            result = hook(module, (inputs,), {})
            # W8A8 replay may replace the single Linear input before the batched GEMM.
            if result is not None and isinstance(module, nn.Linear):
                args, kwargs = result
                if (
                    len(args) == 1 and not kwargs
                    and isinstance(args[0], torch.Tensor)
                    and args[0].shape == inputs.shape
                    and args[0].dtype == inputs.dtype
                    and args[0].device == inputs.device
                ):
                    inputs = args[0]
                    continue
        else:
            result = hook(module, (inputs,))
        if result is not None:
            raise NotImplementedError(
                "Grouped calibration requires observation-only forward hooks"
            )
    return inputs


def _post_hooks(module, inputs, output):
    for key, hook in module._forward_hooks.items():
        if key in module._forward_hooks_with_kwargs:
            result = hook(module, (inputs,), {}, output)
        else:
            result = hook(module, (inputs,), output)
        if result is not None:
            raise NotImplementedError(
                "Grouped calibration requires observation-only forward hooks"
            )


def _group_weight(modules):
    if all(type(m) is nn.Linear for m in modules):
        return torch.stack([m.weight for m in modules])
    if not all(isinstance(m, AutoRoundLinear) for m in modules):
        raise TypeError(
            "Grouped experts must have homogeneous Linear or AutoRound wrappers"
        )
    first = modules[0]
    if any(
        (m.bits, m.group_size, m.channel_scale_dtype)
        != (first.bits, first.group_size, first.channel_scale_dtype)
        for m in modules
    ):
        raise ValueError("A grouped expert chunk must use one quantization scheme")
    if first.channel_scale_dtype is not None:
        return torch.stack([m.channel_weight() for m in modules])
    shape = (len(modules), *first.linear.weight.shape)
    weight = torch.stack([m.linear.weight for m in modules]).flatten(0, 1)
    value = torch.stack([m.value for m in modules]).flatten(0, 1)
    minimum = torch.stack([m.min_scale for m in modules]).flatten(0, 1)
    maximum = torch.stack([m.max_scale for m in modules]).flatten(0, 1)
    weight_min = torch.stack([m.weight_min for m in modules]).flatten(0, 1)
    weight_max = torch.stack([m.weight_max for m in modules]).flatten(0, 1)
    return fake_quantize_symmetric(
        weight,
        bits=first.bits,
        group_size=first.group_size,
        value=value,
        min_scale=minimum,
        max_scale=maximum,
        weight_min=weight_min,
        weight_max=weight_max,
    ).weight.reshape(shape)


def _group_linear(modules, padded, counts):
    # Gate and up projections share the same rows, but may have different hooks.
    original = padded
    for i, (module, count) in enumerate(zip(modules, counts)):
        rows = original[i, :count]
        prepared = _pre_hooks(module, rows)
        if prepared is not rows:
            if padded is original:
                padded = original.clone()
            padded[i, :count] = prepared
        if isinstance(module, AutoRoundLinear):
            module.num_forwards += 1
            if torch.is_grad_enabled():
                module.num_optimization_rows += count
    first = modules[0]

    def multiply(inputs):
        weight = _group_weight(modules)
        if isinstance(first, AutoRoundLinear) and first.channel_scale_dtype is not None:
            inputs = fake_quantize_input(inputs)
        return torch.bmm(inputs, weight.transpose(1, 2))

    if isinstance(first, AutoRoundLinear) and first.low_memory and torch.is_grad_enabled():
        output = checkpoint(
            multiply, padded, use_reentrant=False, preserve_rng_state=False
        )
    else:
        output = multiply(padded)
    biases = [
        m.linear.bias if isinstance(m, AutoRoundLinear) else m.bias for m in modules
    ]
    if any(b is not None for b in biases):
        if not all(b is not None for b in biases):
            raise ValueError("Mixed expert bias presence is unsupported")
        output = output + torch.stack(biases).unsqueeze(1)
    for i, (module, count) in enumerate(zip(modules, counts)):
        _post_hooks(module, padded[i, :count], output[i, :count])
    return output


def _expert_chunk(experts, hidden, counts):
    """Pack variable routed token counts and execute three batched matmuls."""
    maximum = max(counts)
    device = hidden.device
    index = torch.cat(
        [torch.arange(n, device=device) + i * maximum for i, n in enumerate(counts)]
    )
    padded = hidden.new_zeros((len(experts) * maximum, hidden.shape[-1]))
    padded = padded.index_copy(0, index, hidden).reshape(len(experts), maximum, -1)
    offset = 0
    for expert, count in zip(experts, counts):
        _pre_hooks(expert, hidden[offset : offset + count])
        offset += count
    if not all(hasattr(e, "gate_proj") for e in experts):
        raise NotImplementedError(
            "Grouped calibration currently requires gated experts"
        )
    gate = _group_linear([e.gate_proj for e in experts], padded, counts)
    up = _group_linear([e.up_proj for e in experts], padded, counts)
    activated = experts[0].apply_gate(torch.cat((gate, up), dim=-1))
    output = _group_linear([e.down_proj for e in experts], activated, counts)
    selected = output.flatten(0, 1).index_select(0, index)
    offset = 0
    for expert, count in zip(experts, counts):
        _post_hooks(
            expert, hidden[offset : offset + count], selected[offset : offset + count]
        )
        offset += count
    return selected


@dataclass
class CalibrationExecution:
    devices: tuple[str, ...]
    batch_size: int = 8
    expert_chunk_size: int = 16
    _pool: Any = field(default=None, init=False, repr=False)

    def __post_init__(self):
        self.devices = tuple(str(torch.device(d)) for d in self.devices)
        if not self.devices or self.batch_size < 1 or self.expert_chunk_size < 1:
            raise ValueError(
                "Positive calibration batch/chunk sizes and at least one device are required"
            )
        if len(set(self.devices)) != len(self.devices):
            raise ValueError("Calibration devices must be distinct")
        self._pool = (
            ThreadPoolExecutor(max_workers=len(self.devices))
            if len(self.devices) > 1
            else None
        )

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def place(self, layer, primary):
        """Move nonexpert modules to primary without transiently copying all experts there."""
        layer._calibration_execution = self

        def visit(module):
            module._calibration_execution = self
            if isinstance(module, LinearExperts2D):
                module._calibration_execution = self
                width = (len(module) + len(self.devices) - 1) // len(self.devices)
                for i, expert in enumerate(module):
                    expert.to(self.devices[min(i // width, len(self.devices) - 1)])
                return
            for p in module.parameters(recurse=False):
                if p.device != primary:
                    p.data = p.data.to(primary)
            for name, b in module.named_buffers(recurse=False):
                module._buffers[name] = b.to(primary)
            for child in module.children():
                visit(child)

        visit(layer)

    def map_linears(self, items, function):
        """Run independent calibration work concurrently, one worker per device."""
        items = list(items)
        groups = {}
        for name, module in items:
            groups.setdefault(str(module.weight.device), []).append((name, module))

        def run(device_name, group):
            device = torch.device(device_name)
            if device.type != "cpu":
                torch.get_device_module(device).set_device(device)
            with torch.no_grad():
                return {name: function(name, module) for name, module in group}

        if self._pool is None:
            return {name: function(name, module) for name, module in items}
        futures = [
            self._pool.submit(run, device, group) for device, group in groups.items()
        ]
        results, errors = {}, []
        for future in futures:
            try:
                results.update(future.result())
            except Exception as error:
                errors.append(error)
        if errors:
            raise errors[0]
        return {name: results[name] for name, _ in items}

    def _shard(
        self, module, start, stop, hidden, route_weights, counts, enabled, destination
    ):
        device = torch.device(destination)
        if device.type != "cpu":
            torch.get_device_module(device).set_device(device)
        with torch.set_grad_enabled(enabled):
            hidden = hidden.to(device)
            route_weights = route_weights.to(device)
            outputs = []
            cursor = 0
            for begin in range(start, stop, self.expert_chunk_size):
                end = min(begin + self.expert_chunk_size, stop)
                active = [i for i in range(begin, end) if counts[i]]
                length = sum(counts[i] for i in active)
                if not length:
                    continue
                result = _expert_chunk(
                    [module[i] for i in active],
                    hidden[cursor : cursor + length],
                    [counts[i] for i in active],
                )
                outputs.append(result * route_weights[cursor : cursor + length, None])
                cursor += length
            if not outputs:
                return hidden.new_empty((0, hidden.shape[-1]))
            return torch.cat(outputs, dim=0)

    def experts(self, module, hidden, indices, weights):
        if indices.shape != weights.shape or indices.shape[0] != hidden.shape[0]:
            raise ValueError("Expert routing shape mismatch")
        tokens, topk = indices.shape
        flat = indices.reshape(-1)
        ordinal = torch.arange(flat.numel(), device=flat.device)
        # Match torch.where(expert_mask[E,K,T]): expert, top-k slot, token.
        sort_key = flat * flat.numel() + (ordinal % topk) * tokens + ordinal // topk
        order = torch.argsort(sort_key)
        counts = torch.bincount(flat, minlength=len(module)).cpu().tolist()
        sorted_hidden = hidden.index_select(0, order // topk)
        sorted_weights = weights.reshape(-1).index_select(0, order)
        width = (len(module) + len(self.devices) - 1) // len(self.devices)
        jobs = []
        offset = 0
        enabled = torch.is_grad_enabled()
        for rank, destination in enumerate(self.devices):
            start, stop = rank * width, min((rank + 1) * width, len(module))
            if start >= stop:
                continue
            count = sum(counts[start:stop])
            args = (
                module,
                start,
                stop,
                sorted_hidden[offset : offset + count],
                sorted_weights[offset : offset + count],
                counts,
                enabled,
                destination,
            )
            jobs.append(
                self._pool.submit(self._shard, *args)
                if self._pool
                else self._shard(*args)
            )
            offset += count
        chunks, errors = [], []
        for job in jobs:
            try:
                chunks.append(
                    (job.result() if self._pool else job)
                    .to(hidden.device)
                    .to(hidden.dtype)
                )
            except Exception as error:
                errors.append(error)
        if errors:
            raise errors[0]
        sorted_output = torch.cat(chunks, dim=0)
        inverse = torch.argsort(order)
        routed = sorted_output.index_select(0, inverse).reshape(
            tokens, topk, hidden.shape[-1]
        )
        expert_order = indices.argsort(dim=1).unsqueeze(-1).expand_as(routed)
        routed = routed.gather(1, expert_order)
        # Preserve the original ascending-expert accumulation order in BF16.
        result = torch.zeros_like(hidden)
        for slot in range(topk):
            result = result + routed[:, slot]
        return result


def place_layer(layer, device):
    execution = getattr(layer, "_calibration_execution", None)
    if execution is None:
        layer.to(device)
    else:
        execution.place(layer, device)


def is_oom(error):
    return (
        isinstance(error, torch.OutOfMemoryError)
        or "out of memory" in str(error).lower()
    )


def empty_devices(execution):
    for name in execution.devices:
        device = torch.device(name)
        if device.type != "cpu":
            with torch.get_device_module(device).device(device):
                torch.get_device_module(device).empty_cache()


def batched_loss(layer, input_samples, fp_outputs, indices, *, device, backward):
    from .modeling import move_to_device, prepare_forward_kwargs
    from .runner import _hidden_output

    execution = layer._calibration_execution
    accumulated = torch.zeros((), device=device, dtype=torch.float32)
    for start in range(0, len(indices), execution.batch_size):
        chunk = indices[start : start + execution.batch_size]
        args, kwargs, sizes = merge_samples([input_samples[i] for i in chunk])
        if len(set(sizes)) != 1:
            raise ValueError(
                "AutoRound minibatches require equal per-sample batch sizes"
            )
        predicted = _hidden_output(
            layer(
                *move_to_device(args, device),
                **prepare_forward_kwargs(layer, kwargs, device),
            )
        )
        target = torch.cat([fp_outputs[i][0][0] for i in chunk], dim=0).to(
            device, dtype=predicted.dtype
        )
        loss = (predicted.float() - target.float()).square().mean() * (
            len(chunk) / len(indices)
        )
        if backward:
            loss.backward()
        accumulated += loss.detach()
    return float(accumulated)


@torch.no_grad()
def batched_forward_samples(layer, samples, *, device, coverage=None):
    from .modeling import move_to_device, prepare_forward_kwargs
    from .runner import _hidden_output

    execution = layer._calibration_execution
    outputs = []
    start = 0
    while start < len(samples):
        chunk = samples[start : start + execution.batch_size]
        previous_coverage = dict(coverage) if coverage is not None else None
        retry = False
        try:
            args, kwargs, sizes = merge_samples(chunk)
            output = (
                _hidden_output(
                    layer(
                        *move_to_device(args, device),
                        **prepare_forward_kwargs(layer, kwargs, device),
                    )
                )
                .detach()
                .cpu()
            )
        except Exception as error:
            if not is_oom(error) or execution.batch_size <= 1:
                raise
            if coverage is not None:
                coverage.clear()
                coverage.update(previous_coverage)
            execution.batch_size = max(1, execution.batch_size // 2)
            logger.warning(
                "Calibration OOM: retry same samples with microbatch=%d",
                execution.batch_size,
            )
            retry = True
        # Leave the exception scope so failed graphs and worker tracebacks are released.
        if retry:
            empty_devices(execution)
            continue
        outputs.extend(
            ((part,), old[1]) for part, old in zip(output.split(sizes, dim=0), chunk)
        )
        start += len(chunk)
    return outputs
