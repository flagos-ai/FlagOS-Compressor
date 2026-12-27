"""Sequential Transformers runner for GPTQ, AWQ, and AutoRound calibration."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import time
from typing import Any

import torch
from torch import nn

from flagos_compressor.calibration.awq_inputs import AWQCall, AWQReplay
from flagos_compressor.calibration.awq_safety import (
    AWQConsumerDiscovery, AWQScalingCheck, AWQScaleTransaction,
)
from flagos_compressor.calibration.inputs import LayerKwargs, samples_with_layer_kwargs
from flagos_compressor.calibration.mappings import (
    _routed_expert_owners, gptq_sequential_groups,
    infer_awq_mappings,
)
from flagos_compressor.calibration.modeling import (
    forward_layer_samples,
    move_to_device,
    prepare_forward_kwargs,
)
from flagos_compressor.calibration.parallel import place_layer
from flagos_compressor.core.policy import QuantizationPolicy
from flagos_compressor.core.dtypes import parse_w8a8_scale_dtype
from flagos_compressor.inspect.tensor_classifier import classify_weight
from flagos_compressor.packing.autoawq import AutoAWQPacked, pack_autoawq_gemm
from flagos_compressor.packing.autogptq import AutoGPTQPacked, pack_autogptq
from flagos_compressor.quantizers.awq import (
    apply_awq_clip,
    apply_awq_scale,
    pseudo_quantize_awq,
    search_awq_clip,
    search_awq_scale,
    search_w8a8_clip,
    should_skip_awq_clip,
)
from flagos_compressor.quantizers.autoround import AutoRoundLinear, SignSGD
from flagos_compressor.quantizers.gptq import GPTQQuantizer
from flagos_compressor.quantizers.w8a8 import (
    NonFiniteError, quantize_channel_int8, quantized_linear_inputs,
)

logger = logging.getLogger(__name__)


def _observe_rows(
    coverage: dict[str, int] | None, name: str, inputs: torch.Tensor
) -> None:
    if coverage is not None:
        coverage[name] = coverage.get(name, 0) + inputs.numel() // inputs.shape[-1]


def _observe_gptq_batch(quantizer, inputs, coverage, name):
    _observe_rows(coverage, name, inputs)
    quantizer.add_batch(inputs)


@dataclass(frozen=True)
class W8A8ChannelWeights:
    """Signed INT8 weight [out, in] and per-channel scale [out, 1]."""

    weight: torch.Tensor
    weight_scale: torch.Tensor


@dataclass(frozen=True)
class NativeQuantizedLayer:
    """A quantized layer with independent algorithm and checkpoint packing."""

    algorithm: str
    packed: AutoGPTQPacked | AutoAWQPacked | W8A8ChannelWeights
    packing: str | None = None
    fallback_from: str | None = None
    fallback_reason: str | None = None
    num_bits: int | None = None
    group_size: int | None = None
    symmetric: bool | None = None

    def __post_init__(self) -> None:
        if self.packing is None:
            object.__setattr__(self, "packing", self.algorithm)

    @property
    def method(self) -> str:
        """Backward-compatible alias for callers written before packing split."""
        return self.algorithm


def _validate_fused_moe_selection(
    layer_name: str,
    layer: nn.Module,
    selected: set[str],
) -> None:
    """A native runtime quantizes a routed expert unit as one closed set."""
    from flagos_compressor.calibration.moe import LinearExperts2D

    for root, module in layer.named_modules():
        if not isinstance(module, LinearExperts2D):
            continue
        expert_linears = {
            f"{root}.{name}" if root else name
            for name, child in module.named_modules()
            if name and isinstance(child, nn.Linear)
        }
        chosen = expert_linears & selected
        if chosen and chosen != expert_linears:
            missing = sorted(expert_linears - chosen)
            raise ValueError(
                f"Routed experts {layer_name}.{root} are partially selected; "
                "Native calibrated runtimes require gate/up/down for every expert. "
                f"First missing modules: {missing[:3]}"
            )


def _routed_expert_linear_names(layer: nn.Module) -> set[str]:
    """Return native and linearized routed projections, excluding shared experts."""
    return set(_routed_expert_owners(layer))


def _require_routed_expert_coverage(
    layer: nn.Module,
    selected: set[str],
    observed: set[str],
    method: str,
    *,
    routed_names: set[str] | None = None,
    unobserved_policy: str = "error",
) -> set[str]:
    required = (
        _routed_expert_linear_names(layer) if routed_names is None else routed_names
    ) & selected
    missing = sorted(required - observed)
    if missing and unobserved_policy == "error":
        raise RuntimeError(
            f"{method} calibration did not route any tokens to "
            f"{len(missing)} selected expert projections. Increase calibration "
            "samples or use more representative data. First missing modules: "
            f"{missing[:3]}"
        )
    if missing:
        logger.warning(
            "%s: %d unobserved expert projections will use explicit RTN fallback: %s",
            method,
            len(missing),
            missing[:3],
        )
    return set(missing)


@torch.no_grad()
def _pack_awq_result(linear, result, policy):
    if policy.format == "awq":
        if result.zeros is None:
            raise ValueError("AutoAWQ GEMM packing requires zero points")
        return (
            pack_autoawq_gemm(
                result.weight,
                result.scales,
                result.zeros,
                bits=policy.num_bits,
                group_size=int(policy.group_size),
                scale_dtype=torch.float16,
            ),
            "awq",
        )
    # The AWQ algorithm is independent of serialization. GPTQ-compatible
    # packing supports per-module W4 and W8 overrides.
    zeros = (
        result.zeros
        if result.zeros is not None
        else torch.full_like(result.scales, 1 << (policy.num_bits - 1))
    )
    g_idx = torch.arange(
        linear.in_features, device=result.weight.device, dtype=torch.int32
    ) // int(policy.group_size)
    return (
        pack_autogptq(
            result.weight.cpu(),
            result.scales.cpu(),
            zeros.cpu(),
            g_idx.cpu(),
            bits=policy.num_bits,
            scale_dtype=linear.weight.dtype,
        ),
        "gptq",
    )


def _awq_zero_point(policy):
    # Native AWQ GEMM stores zero points for both W4 and W8.
    # GPTQ-compatible W8 packing uses symmetric weights.
    return policy.awq.zero_point and (policy.format == "awq" or policy.num_bits == 4)


@torch.no_grad()
def _rtn_fallback(linear, policy, name, coverage, *, reason):
    """Keep the requested packing ABI while exposing the actual RTN algorithm."""
    if policy.calibration.unobserved_policy != "rtn":
        raise RuntimeError("RTN fallback must be explicitly enabled")
    from flagos_compressor.quantizers.rtn import quantize_rtn

    if policy.method in {"gptq", "awq", "autoround"} and policy.is_w8a8:
        codes, scales = quantize_channel_int8(
            linear.weight, parse_w8a8_scale_dtype(policy.scale_dtype)
        )
        rounded = codes.float() * scales.float()
        packed = W8A8ChannelWeights(weight=codes.cpu(), weight_scale=scales.cpu())
        packing = "compressed-tensors"
    elif policy.method == "awq":
        result = pseudo_quantize_awq(
            linear.weight,
            bits=policy.num_bits,
            group_size=int(policy.group_size),
            zero_point=_awq_zero_point(policy),
        )
        packed, packing = _pack_awq_result(linear, result, policy)
        rounded = result.weight
    else:
        result = quantize_rtn(
            linear.weight,
            bits=policy.num_bits,
            group_size=int(policy.group_size),
            symmetric=policy.gptq.symmetric if policy.method == "gptq" else True,
        )
        packed = pack_autogptq(
            result.weight.cpu(),
            result.scales.cpu(),
            result.zeros.cpu(),
            result.g_idx.cpu(),
            bits=policy.num_bits,
            scale_dtype=linear.weight.dtype,
        )
        packing = "gptq"
        rounded = result.weight
    linear.weight.copy_(rounded)
    if hasattr(coverage, "fallbacks"):
        coverage.fallbacks[name] = {
            "method": "rtn",
            "requested_method": policy.method,
            "reason": reason,
        }
    return NativeQuantizedLayer(
        "rtn",
        packed,
        packing=packing,
        fallback_from=policy.method,
        fallback_reason=reason,
        num_bits=policy.num_bits,
        group_size=policy.group_size,
        symmetric=(
            not _awq_zero_point(policy)
            if policy.method == "awq"
            else policy.gptq.symmetric if policy.method == "gptq" else True
        ),
    )


def _validate_native_shapes(
    linears: dict[str, nn.Linear],
    policy: QuantizationPolicy,
) -> None:
    group_size = int(policy.group_size or -1)
    pack_factor = 32 // policy.num_bits
    for name, linear in linears.items():
        if group_size <= 0 or linear.in_features % group_size:
            raise ValueError(
                f"{name} in_features={linear.in_features} must be divisible by "
                f"group_size={group_size}"
            )
        if linear.out_features % pack_factor:
            raise ValueError(
                f"{name} out_features={linear.out_features} must be divisible by "
                f"native pack factor {pack_factor}"
            )
        if policy.format == "gptq" and linear.in_features % pack_factor:
            raise ValueError(
                f"{name} in_features={linear.in_features} must be divisible by "
                f"native pack factor {pack_factor}"
            )


def selected_linears(
    layer_name: str,
    layer: nn.Module,
    policy: QuantizationPolicy,
) -> dict[str, nn.Linear]:
    selected: dict[str, nn.Linear] = {}
    for relative_name, module in layer.named_modules():
        if not relative_name or not isinstance(module, nn.Linear):
            continue
        full_weight_name = f"{layer_name}.{relative_name}.weight"
        _, tags = classify_weight(full_weight_name)
        if policy.selects_name(full_weight_name, tags):
            selected[relative_name] = module
    return selected


def _linear_settings(layer_name, layer, linears, policy):
    settings = {}
    for name, linear in linears.items():
        _, tags = classify_weight(f"{layer_name}.{name}.weight")
        settings[name] = policy.settings_for_name(f"{layer_name}.{name}.weight", tags)
        if not settings[name].is_w8a8:
            _validate_native_shapes({name: linear}, settings[name])
    if policy.target_scheme_rules:
        from flagos_compressor.calibration.plan import validate_layer_schemes

        validate_layer_schemes(layer_name, layer, settings)
    _validate_fused_moe_selection(layer_name, layer, set(linears))
    return settings


@torch.no_grad()
def _validate_finite_weights(layer_name: str, linears: dict[str, nn.Linear]) -> None:
    # Experts can reside on different devices. Read back one batch per device.
    checks = defaultdict(dict)
    for name, linear in linears.items():
        weight = linear.weight
        checks[weight.device][name] = torch.isfinite(weight).all()
    for group in checks.values():
        for name, valid in zip(group, torch.stack(list(group.values())).tolist()):
            if not valid:
                raise ValueError(f"Cannot quantize {layer_name}.{name}.weight: non-finite weights")


@contextmanager
def _weight_context(module_name: str):
    try:
        yield
    except NonFiniteError as exc:
        raise ValueError(f"Cannot quantize {module_name}.weight: {exc}") from exc


@torch.no_grad()
def _run_samples(
    layer: nn.Module,
    samples: list[tuple[tuple[Any, ...], dict[str, Any]]],
    device: torch.device,
    *,
    before_forward=None,
    after_forward=None,
) -> None:
    place_layer(layer, device)
    for index, (args, kwargs) in enumerate(samples):
        moved_args = move_to_device(args, device)
        moved_kwargs = prepare_forward_kwargs(layer, kwargs, device)
        if before_forward is not None:
            before_forward(index)
        output = layer(*moved_args, **moved_kwargs)
        if after_forward is not None:
            after_forward(index, output, moved_kwargs)


def _capture_awq_input(
    _module: nn.Module,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    name: str,
    features: dict[str, list[torch.Tensor]],
) -> None:
    value = args[0] if args else kwargs.get("hidden_states")
    if not isinstance(value, torch.Tensor):
        value = next(
            (item for item in kwargs.values() if isinstance(item, torch.Tensor)),
            None,
        )
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"Could not capture canonical AWQ input for {name}")
    features[name].append(value.detach().cpu())


@torch.no_grad()
def quantize_layer_gptq(
    layer_name: str,
    layer: nn.Module,
    samples: list[tuple[tuple[Any, ...], dict[str, Any]]],
    policy: QuantizationPolicy,
    *,
    device: torch.device,
    coverage: dict[str, int] | None = None,
) -> dict[str, NativeQuantizedLayer]:
    linears = selected_linears(layer_name, layer, policy)
    if not linears:
        return {}
    settings = _linear_settings(layer_name, layer, linears, policy)
    groups = (
        gptq_sequential_groups(list(linears))
        if policy.gptq.true_sequential
        else [list(linears)]
    )
    results: dict[str, NativeQuantizedLayer] = {}
    place_layer(layer, device)
    if policy.is_w8a8:
        _validate_finite_weights(layer_name, linears)
    quantized_linears: list[nn.Linear] = []
    for group in groups:
        quantizers = {
            name: GPTQQuantizer(
                linears[name].weight,
                bits=settings[name].num_bits,
                symmetric=policy.gptq.symmetric,
            )
            for name in group
        }
        handles = [
            linears[name].register_forward_pre_hook(
                lambda _module, args, q=quantizers[
                    name
                ], name=name: _observe_gptq_batch(q, args[0], coverage, name)
            )
            for name in group
        ]
        try:
            # Only earlier groups should contribute A8 error to this group's Hessian.
            with quantized_linear_inputs(quantized_linears) if quantized_linears else nullcontext():
                _run_samples(layer, samples, device)
        finally:
            for handle in handles:
                handle.remove()
        missing = _require_routed_expert_coverage(
            layer,
            set(group),
            {
                name
                for name, quantizer in quantizers.items()
                if quantizer.num_samples > 0
            },
            "GPTQ",
            unobserved_policy=policy.calibration.unobserved_policy,
        )
        for name in group:
            linear = linears[name]
            with _weight_context(f"{layer_name}.{name}"):
                if name in missing:
                    results[f"{layer_name}.{name}"] = _rtn_fallback(
                        linear,
                        settings[name],
                        name,
                        coverage,
                        reason="no_calibration_input",
                    )
                    continue
                result = quantizers[name].quantize(
                    block_size=policy.gptq.block_size,
                    damp_percent=policy.gptq.damp_percent,
                    group_size=settings[name].group_size,
                    desc_act=policy.gptq.desc_act,
                    static_groups=policy.gptq.static_groups,
                    scale_dtype=parse_w8a8_scale_dtype(settings[name].scale_dtype),
                )
            if policy.is_w8a8:
                linear.weight.copy_(result.weight.float() * result.scales.float())
                results[f"{layer_name}.{name}"] = NativeQuantizedLayer(
                    "gptq",
                    W8A8ChannelWeights(
                        weight=result.weight.cpu(), weight_scale=result.scales.cpu(),
                    ),
                    packing="compressed-tensors", num_bits=8, symmetric=True,
                )
                continue
            linear.weight.data.copy_(result.weight)
            packed = pack_autogptq(
                result.weight,
                result.scales,
                result.zeros,
                result.g_idx,
                bits=settings[name].num_bits,
                scale_dtype=linear.weight.dtype,
            )
            results[f"{layer_name}.{name}"] = NativeQuantizedLayer(
                "gptq",
                packed,
                num_bits=settings[name].num_bits,
                group_size=settings[name].group_size,
            )
        if policy.is_w8a8:
            quantized_linears.extend(linears[name] for name in group)
    return results


def _hidden_output(output: Any) -> torch.Tensor:
    hidden = output[0] if isinstance(output, (tuple, list)) else output
    if hasattr(output, "last_hidden_state"):
        hidden = output.last_hidden_state
    if not isinstance(hidden, torch.Tensor):
        raise TypeError("Decoder layer did not return a hidden-state tensor")
    return hidden


def _sample_indices(
    count: int,
    requested: int,
    generator: torch.Generator,
) -> list[int]:
    if requested <= count:
        return torch.randperm(count, generator=generator)[:requested].tolist()
    return torch.randint(count, (requested,), generator=generator).tolist()


def _autoround_loss(
    layer: nn.Module,
    input_samples: list[tuple[tuple[Any, ...], dict[str, Any]]],
    fp_outputs: list[tuple[tuple[Any, ...], dict[str, Any]]],
    indices: list[int],
    *,
    device: torch.device,
    backward: bool,
) -> float:
    if getattr(layer, "_calibration_execution", None) is not None:
        from .parallel import batched_loss

        return batched_loss(
            layer, input_samples, fp_outputs, indices, device=device, backward=backward
        )
    loss_value = 0.0
    for sample_index in indices:
        args, kwargs = input_samples[sample_index]
        moved_args = move_to_device(args, device)
        moved_kwargs = prepare_forward_kwargs(layer, kwargs, device)
        predicted = _hidden_output(layer(*moved_args, **moved_kwargs))
        target = fp_outputs[sample_index][0][0].to(
            device=device,
            dtype=predicted.dtype,
        )
        sample_loss = torch.mean(
            (predicted.float() - target.float()).square()
        )
        if backward:
            (sample_loss / len(indices)).backward()
        loss_value += float(sample_loss.detach()) / len(indices)
    return loss_value


def _snapshot_autoround_parameters(
    wrappers: dict[str, AutoRoundLinear],
    *,
    on_device: bool = False,
) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    return {
        name: (
            wrapper.value.detach().to(
                wrapper.value.device if on_device else "cpu", copy=True
            ),
            wrapper.min_scale.detach().to(
                wrapper.min_scale.device if on_device else "cpu", copy=True
            ),
            wrapper.max_scale.detach().to(
                wrapper.max_scale.device if on_device else "cpu", copy=True
            ),
        )
        for name, wrapper in wrappers.items()
    }


def _restore_submodules(
    layer: nn.Module,
    linears: dict[str, nn.Linear],
) -> None:
    for name, linear in linears.items():
        layer.set_submodule(name, linear)


def _empty_device_cache(device: torch.device) -> None:
    if device.type == "cpu":
        return
    try:
        runtime = torch.get_device_module(device)
    except (AttributeError, RuntimeError):
        runtime = getattr(torch, device.type, None)
    empty_cache = getattr(runtime, "empty_cache", None)
    if callable(empty_cache):
        empty_cache()


def quantize_layer_autoround(
    layer_name: str,
    layer: nn.Module,
    fp_samples: list[tuple[tuple[Any, ...], dict[str, Any]]],
    quantized_samples: list[tuple[tuple[Any, ...], dict[str, Any]]],
    policy: QuantizationPolicy,
    *,
    device: torch.device,
    layer_index: int = 0,
    coverage: dict[str, int] | None = None,
) -> tuple[
    dict[str, NativeQuantizedLayer],
    list[tuple[tuple[Any, ...], dict[str, Any]]],
    list[tuple[tuple[Any, ...], dict[str, Any]]],
]:
    """Optimize one block and return its FP and quantized output streams."""
    if not fp_samples:
        raise ValueError("AutoRound requires at least one calibration sample")
    linears = selected_linears(layer_name, layer, policy)
    settings = _linear_settings(layer_name, layer, linears, policy)
    if policy.is_w8a8 and linears:
        place_layer(layer, device)
        _validate_finite_weights(layer_name, linears)
    # Count the existing full reference pass rather than repeated optimizer
    # minibatches, so coverage does not increase merely by raising iters.
    handles = (
        [
            linear.register_forward_pre_hook(
                lambda _module, args, name=name: _observe_rows(coverage, name, args[0])
            )
            for name, linear in linears.items()
        ]
        if coverage is not None
        else []
    )
    try:
        fp_outputs = forward_layer_samples(
            layer, fp_samples, device=device, coverage=coverage
        )
    finally:
        for handle in handles:
            handle.remove()
    input_samples = (
        quantized_samples
        if policy.autoround.enable_quantized_input
        else fp_samples
    )
    if not linears:
        quantized_outputs = forward_layer_samples(
            layer,
            input_samples,
            device=device,
        )
        return {}, fp_outputs, quantized_outputs

    # Preserve the routed set before AutoRound replaces the Linear modules.
    routed_expert_linears = _routed_expert_linear_names(layer)
    place_layer(layer, device)
    original_grad_state = [
        (parameter, parameter.requires_grad) for parameter in layer.parameters()
    ]
    for parameter, _ in original_grad_state:
        parameter.requires_grad_(False)

    wrappers = {
        name: AutoRoundLinear(
            linear,
            bits=settings[name].num_bits,
            group_size=linear.in_features if policy.is_w8a8 else int(settings[name].group_size),
            channel_scale_dtype=parse_w8a8_scale_dtype(policy.scale_dtype) if policy.is_w8a8 else None,
            enable_minmax_tuning=policy.autoround.enable_minmax_tuning,
            low_memory=policy.autoround.low_memory,
        )
        for name, linear in linears.items()
    }
    for name, wrapper in wrappers.items():
        layer.set_submodule(name, wrapper)

    rounding_parameters = [wrapper.value for wrapper in wrappers.values()]
    range_parameters = [
        parameter
        for wrapper in wrappers.values()
        for parameter in (wrapper.min_scale, wrapper.max_scale)
        if parameter.requires_grad
    ]
    learning_rate = policy.autoround.lr or (1.0 / policy.autoround.iters)
    minmax_learning_rate = policy.autoround.minmax_lr or learning_rate
    parameter_groups: list[dict[str, Any]] = [
        {"params": rounding_parameters, "lr": learning_rate}
    ]
    if range_parameters:
        parameter_groups.append(
            {"params": range_parameters, "lr": minmax_learning_rate}
        )
    optimizer = SignSGD(
        parameter_groups,
        lr=learning_rate,
        momentum=policy.autoround.momentum,
        offload_gradients=policy.autoround.low_memory,
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(policy.calibration.seed + layer_index)
    best_loss = float("inf")
    best_parameters: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    effective_batch_size = min(
        len(input_samples),
        policy.autoround.batch_size
        * policy.autoround.gradient_accumulate_steps,
    )
    last_indices: list[int] = []
    execution = getattr(layer, "_calibration_execution", None)
    optimization_started = time.monotonic()

    try:
        with torch.enable_grad():
            for iteration in range(policy.autoround.iters):
                optimizer.zero_grad(set_to_none=True)
                indices = _sample_indices(
                    len(input_samples),
                    effective_batch_size,
                    generator,
                )
                last_indices = indices
                while True:
                    counts_before = {
                        name: (w.num_forwards, w.num_optimization_rows)
                        for name, w in wrappers.items()
                    }
                    try:
                        loss_value = _autoround_loss(
                            layer,
                            input_samples,
                            fp_outputs,
                            indices,
                            device=device,
                            backward=True,
                        )
                        break
                    except Exception as error:
                        from .parallel import is_oom, empty_devices

                        if (
                            execution is None
                            or not is_oom(error)
                            or execution.batch_size <= 1
                        ):
                            raise
                        optimizer.zero_grad(set_to_none=True)
                        for name, w in wrappers.items():
                            w.num_forwards, w.num_optimization_rows = counts_before[
                                name
                            ]
                        execution.batch_size = max(1, execution.batch_size // 2)
                        logger.warning(
                            "%s iteration %d OOM: retry unchanged samples with microbatch=%d",
                            layer_name,
                            iteration + 1,
                            execution.batch_size,
                        )
                    empty_devices(execution)

                if loss_value < best_loss:
                    best_loss = loss_value
                    best_parameters = _snapshot_autoround_parameters(
                        wrappers, on_device=execution is not None
                    )
                remaining = 1.0 - (iteration / policy.autoround.iters)
                optimizer.param_groups[0]["lr"] = learning_rate * remaining
                if len(optimizer.param_groups) > 1:
                    optimizer.param_groups[1]["lr"] = (
                        minmax_learning_rate * remaining
                    )
                optimizer.step()
                with torch.no_grad():
                    for wrapper in wrappers.values():
                        wrapper.min_scale.clamp_(0, 1)
                        wrapper.max_scale.clamp_(0, 1)
                if execution is not None and (
                    iteration == 0 or (iteration + 1) % 10 == 0
                ):
                    logger.info(
                        "%s AutoRound iteration %d/%d loss=%.8g elapsed=%.1fs microbatch=%d devices=%s",
                        layer_name,
                        iteration + 1,
                        policy.autoround.iters,
                        loss_value,
                        time.monotonic() - optimization_started,
                        execution.batch_size,
                        execution.devices,
                    )

        # The loss measured inside the loop belongs to the parameters before
        # ``optimizer.step``. Evaluate the final update explicitly so it can be
        # selected as the best state instead of being silently discarded.
        with torch.no_grad():
            final_loss = _autoround_loss(
                layer,
                input_samples,
                fp_outputs,
                last_indices,
                device=device,
                backward=False,
            )
        if final_loss < best_loss:
            best_loss = final_loss
            best_parameters = _snapshot_autoround_parameters(
                wrappers, on_device=execution is not None
            )
        if policy.is_w8a8 and not best_parameters:
            raise ValueError(f"AutoRound found no finite calibration loss for {layer_name}")

        if hasattr(coverage, "optimization_input_rows"):
            coverage.optimization_input_rows = {
                name: wrapper.num_optimization_rows
                for name, wrapper in wrappers.items()
            }
        missing = _require_routed_expert_coverage(
            layer,
            set(linears),
            {
                name
                for name, wrapper in wrappers.items()
                if wrapper.num_optimization_rows > 0
            },
            "AutoRound",
            routed_names=routed_expert_linears,
            unobserved_policy=policy.calibration.unobserved_policy,
        )

        results: dict[str, NativeQuantizedLayer] = {}
        with torch.no_grad():
            for name, wrapper in wrappers.items():
                if name in missing:
                    with _weight_context(f"{layer_name}.{name}"):
                        results[f"{layer_name}.{name}"] = _rtn_fallback(
                            linears[name],
                            settings[name],
                            name,
                            coverage,
                            reason="no_optimization_input",
                        )
                    continue
                best_value, best_minimum, best_maximum = best_parameters[name]
                wrapper.value.copy_(best_value.to(device))
                wrapper.min_scale.copy_(best_minimum.to(device))
                wrapper.max_scale.copy_(best_maximum.to(device))
                linear = linears[name]
                if policy.is_w8a8:
                    codes, scales = wrapper.channel_codes()
                    if not torch.isfinite(codes).all():
                        raise ValueError(f"Non-finite AutoRound codes for {layer_name}.{name}.weight")
                    linear.weight.copy_(codes * scales.float())
                    results[f"{layer_name}.{name}"] = NativeQuantizedLayer(
                        "autoround",
                        W8A8ChannelWeights(codes.to(torch.int8).cpu(), scales.cpu()),
                        packing="compressed-tensors", num_bits=8, symmetric=True,
                    )
                    continue
                quantized = wrapper.quantized()
                linear.weight.copy_(quantized.weight)
                g_idx = torch.arange(
                    linear.in_features,
                    device=device,
                    dtype=torch.int32,
                ) // int(settings[name].group_size or -1)
                packed = pack_autogptq(
                    quantized.weight.cpu(),
                    quantized.scales.cpu(),
                    quantized.zeros.cpu(),
                    g_idx.cpu(),
                    bits=settings[name].num_bits,
                    scale_dtype=linear.weight.dtype,
                )
                results[f"{layer_name}.{name}"] = NativeQuantizedLayer(
                    "autoround",
                    packed,
                    packing="gptq",
                    num_bits=settings[name].num_bits,
                    group_size=settings[name].group_size,
                    symmetric=True,
                )
    finally:
        optimizer.close()
        _restore_submodules(layer, linears)
        for parameter, requires_grad in original_grad_state:
            parameter.requires_grad_(requires_grad)

    # The restored linears contain rounded weights. Quantize their inputs too
    # when collecting the hidden states for the next block.
    with quantized_linear_inputs(linears.values()) if policy.is_w8a8 else nullcontext():
        quantized_outputs = forward_layer_samples(layer, input_samples, device=device)
    logger.info("%s AutoRound best calibration loss: %.6g", layer_name, best_loss)
    return results, fp_outputs, quantized_outputs


@torch.no_grad()
def quantize_layer_awq(
    layer_name: str,
    layer: nn.Module,
    samples: list[tuple[tuple[Any, ...], dict[str, Any]]],
    policy: QuantizationPolicy,
    *,
    device: torch.device,
    scaling_report: dict[str, Any] | None = None,
    coverage: dict[str, int] | None = None,
) -> dict[str, NativeQuantizedLayer]:
    linears = selected_linears(layer_name, layer, policy)
    if not linears:
        if scaling_report is not None:
            scaling_report.update(state="skipped", reason="no_selected_linears")
        return {}
    settings = _linear_settings(layer_name, layer, linears, policy)
    place_layer(layer, device)
    if policy.is_w8a8:
        _validate_finite_weights(layer_name, linears)
    scale_dtype = parse_w8a8_scale_dtype(policy.scale_dtype) if policy.is_w8a8 else None
    modules = dict(layer.named_modules())
    mappings = infer_awq_mappings(layer, set(linears), mapping_scope=policy.awq.mapping_scope)
    discovery = AWQConsumerDiscovery(layer, mappings)
    routed_selected = _routed_expert_linear_names(layer) & set(linears)
    check_routes = bool(routed_selected)
    scaling_check = AWQScalingCheck(layer, samples, check_expert_routes=check_routes)
    scaling_check.report["scale_mode"] = policy.awq.scale_mode
    if scaling_report is not None:
        scaling_report.update(scaling_check.report)
        scaling_check.report = scaling_report
    feature_names = set(linears)
    feature_names.update(
        mapping.input_name for mapping in mappings if mapping.input_name in modules
    )
    features: dict[str, list[torch.Tensor]] = {
        name: [] for name in sorted(feature_names)
    }
    calls = {mapping.inspect_name: [] for mapping in mappings}
    handles = [
        modules[name].register_forward_pre_hook(
            lambda module, args, kwargs, name=name: _capture_awq_input(
                module,
                args,
                kwargs,
                name=name,
                features=features,
            ),
            with_kwargs=True,
        )
        for name in sorted(feature_names)
    ]
    handles.extend(
        modules[name].register_forward_pre_hook(
            lambda _m, args, kwargs, name=name: calls[name].append(AWQCall.capture(args, kwargs)),
            with_kwargs=True,
        ) for name in calls
    )
    try:
        with discovery.capture(), scaling_check.capture_branches(layer):
            _run_samples(layer, samples, device, before_forward=scaling_check.begin_sample,
                         after_forward=scaling_check.observe)
    finally:
        for handle in handles:
            handle.remove()
    mappings, scaling_check.report["mappings"] = discovery.resolve()

    inputs = {
        name: torch.cat(nonempty, dim=0)
        for name, values in features.items()
        if (nonempty := [value for value in values if value.numel()])
    }
    features.clear()

    for name in linears:
        if name in inputs:
            _observe_rows(coverage, name, inputs[name])
    missing = _require_routed_expert_coverage(
        layer,
        set(linears),
        set(inputs),
        "AWQ",
        unobserved_policy=policy.calibration.unobserved_policy,
    )

    report = scaling_check.report
    report["mapping_scope"] = policy.awq.mapping_scope

    def verify_scales():
        scaled_inputs = inputs.copy()
        with AWQScaleTransaction(layer) as transaction:
            for mapping in mappings:
                if mapping.input_name not in scaled_inputs:
                    continue
                previous = modules[mapping.previous_name]
                search_linears = [linears[name] for name in mapping.quantized_names]
                balance = [modules[name] for name in mapping.linear_names]
                inspect_module = AWQReplay(modules[mapping.inspect_name], calls[mapping.inspect_name])
                transaction.remember(previous, balance)
                scales = search_awq_scale(
                    inspect_module,
                    search_linears,
                    scaled_inputs[mapping.input_name],
                    group_size=int(policy.group_size or 128),
                    bits=policy.num_bits,
                    zero_point=policy.awq.zero_point,
                    duo_scaling=policy.awq.duo_scaling,
                    n_grid=policy.awq.n_grid,
                    max_chunk_memory=policy.awq.max_chunk_memory,
                    channel_scale_dtype=scale_dtype,
                    scale_mode=policy.awq.scale_mode,
                    previous=previous,
                    execution=getattr(layer, "_calibration_execution", None),
                    linear_schemes=[
                        (
                            settings[name].num_bits,
                            settings[name].group_size or linears[name].in_features,
                            _awq_zero_point(settings[name]),
                        )
                        for name in mapping.quantized_names
                    ],
                )
                # Skip identity transforms even on zero-centered norms, where
                # adding and subtracting one in storage precision can lose bits.
                if policy.is_w8a8 and torch.all(scales == 1):
                    continue
                apply_awq_scale(previous, balance, scales)
                scaling_check.branch_exclusions.add(mapping.previous_name)
                scaling_check.report["applied_mappings"] += 1
                for name in mapping.linear_names:
                    if name in scaled_inputs:
                        scaled_inputs[name].div_(scales.view(1, -1))
            scaling_check.verify(layer, samples, device)
        return scaled_inputs

    try:
        scaling_check.branch_exclusions.clear()
        report.update(applied_mappings=0, scale_strategy="searched")
        inputs = verify_scales()
    except Exception as exc:
        scaling_check.report.update(state="failed", error=str(exc), weights_restored=True)
        raise

    execution = getattr(layer, "_calibration_execution", None)
    if policy.awq.apply_clip:

        def clip_linear(name, linear):
            if name not in inputs or should_skip_awq_clip(name):
                return
            if policy.is_w8a8:
                maximum = search_w8a8_clip(
                    linear.weight, inputs[name], scale_dtype=scale_dtype, n_grid=policy.awq.n_grid
                )
            else:
                maximum = search_awq_clip(
                    linear.weight,
                    inputs[name],
                    group_size=int(settings[name].group_size or 128),
                    zero_point=_awq_zero_point(settings[name]),
                    n_grid=policy.awq.n_grid,
                    bits=settings[name].num_bits,
                )
            apply_awq_clip(linear.weight, maximum)

        if execution is None:
            for name, linear in linears.items():
                clip_linear(name, linear)
        else:
            execution.map_linears(linears.items(), clip_linear)

    def pack_linear(name, linear):
        if name in missing:
            with _weight_context(f"{layer_name}.{name}"):
                return _rtn_fallback(
                    linear, settings[name], name, coverage, reason="no_calibration_input"
                )
        if policy.is_w8a8:
            with _weight_context(f"{layer_name}.{name}"):
                codes, scales = quantize_channel_int8(linear.weight, scale_dtype)
            linear.weight.copy_(codes.float() * scales.float())
            return NativeQuantizedLayer(
                "awq",
                W8A8ChannelWeights(codes.cpu(), scales.cpu()),
                packing="compressed-tensors", num_bits=8, symmetric=True,
            )
        quantized = pseudo_quantize_awq(
            linear.weight,
            bits=settings[name].num_bits,
            group_size=int(settings[name].group_size or 128),
            zero_point=_awq_zero_point(settings[name]),
        )
        linear.weight.data.copy_(quantized.weight)
        packed, packing = _pack_awq_result(linear, quantized, settings[name])
        return NativeQuantizedLayer(
            "awq",
            packed,
            packing=packing,
            num_bits=settings[name].num_bits,
            group_size=settings[name].group_size,
            symmetric=not _awq_zero_point(settings[name]),
        )

    if execution is None:
        results = {name: pack_linear(name, linear) for name, linear in linears.items()}
    else:
        results = execution.map_linears(linears.items(), pack_linear)
    return {f"{layer_name}.{name}": result for name, result in results.items()}


def _write_awq_report(
    path: str | Path | None, layers: list[dict[str, Any]], state: str
) -> None:
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps({"state": state, "layers": layers}, indent=2) + "\n")
    temporary.replace(path)


@torch.no_grad()
def quantize_model_sequential(
    layers: list[tuple[str, nn.Module]],
    first_layer_samples: list[tuple[tuple[Any, ...], dict[str, Any]]],
    policy: QuantizationPolicy,
    *,
    device: torch.device,
    awq_report_path: str | Path | None = None,
    layer_kwargs: LayerKwargs | None = None,
    report_path: str | Path | None = None,
    release_finished: bool = False,
    execution=None,
    checkpoints=None,
) -> dict[str, NativeQuantizedLayer]:
    if execution is not None and policy.method not in {"awq", "autoround"}:
        raise ValueError("Parallel calibration currently supports AWQ and AutoRound")
    awq_layers: list[dict[str, Any]] = []
    samples = first_layer_samples
    fp_samples = first_layer_samples
    all_results: dict[str, NativeQuantizedLayer] = {}
    from flagos_compressor.calibration.reporting import CalibrationReport

    reporter = (
        CalibrationReport(report_path, policy, len(first_layer_samples))
        if report_path is not None
        else None
    )
    completed_layers = 0
    if checkpoints is not None:
        restored = checkpoints.restore(layers)
        if restored is not None:
            completed_layers = restored["completed_layers"]
            all_results = restored["results"]
            samples, fp_samples = restored["samples"], restored["fp_samples"]
            awq_layers = restored["awq_layers"]
            if reporter is not None:
                reporter.data = restored["report"]
                reporter.data["state"] = "running"
                reporter.save()
            logger.info(
                "Resumed calibration after %d committed layers", completed_layers
            )
    for layer_index, (layer_name, layer) in enumerate(layers, start=1):
        if layer_index <= completed_layers:
            continue
        if execution is not None:
            execution.place(layer, device)
        if layer_kwargs is not None:
            samples = samples_with_layer_kwargs(samples, layer_kwargs[layer_name])
            if policy.method == "autoround":
                fp_samples = samples_with_layer_kwargs(
                    fp_samples, layer_kwargs[layer_name]
                )
        logger.info(
            "[%d/%d] %s calibration: %s",
            layer_index,
            len(layers),
            policy.method.upper(),
            layer_name,
        )
        context = (
            reporter.layer(layer_name, selected_linears(layer_name, layer, policy))
            if reporter is not None
            else nullcontext()
        )
        with context as coverage:
            if policy.method == "gptq":
                results = quantize_layer_gptq(
                    layer_name, layer, samples, policy, device=device, coverage=coverage
                )
            elif policy.method == "awq":
                record = {"name": layer_name, "state": "running", "awq_scaling": {}}
                awq_layers.append(record)
                try:
                    results = quantize_layer_awq(
                        layer_name,
                        layer,
                        samples,
                        policy,
                        device=device,
                        scaling_report=record["awq_scaling"],
                        coverage=coverage,
                    )
                except Exception as exc:
                    record.update(state="failed", error=str(exc))
                    if record["awq_scaling"].get("state") in {None, "pending"}:
                        record["awq_scaling"].update(state="failed", error=str(exc))
                    _write_awq_report(awq_report_path, awq_layers, "failed")
                    raise
                record["state"] = "complete"
                _write_awq_report(awq_report_path, awq_layers, "running")
            elif policy.method == "autoround":
                results, fp_samples, samples = quantize_layer_autoround(
                    layer_name,
                    layer,
                    fp_samples,
                    samples,
                    policy,
                    device=device,
                    layer_index=layer_index,
                    coverage=coverage,
                )
            else:
                raise ValueError(f"Sequential runner does not support {policy.method}")
            all_results.update(results)
            if policy.method in {"gptq", "awq"} and policy.is_w8a8:
                linears = selected_linears(layer_name, layer, policy)
                with quantized_linear_inputs(linears.values()):
                    samples = forward_layer_samples(layer, samples, device=device)
            elif policy.method != "autoround":
                samples = forward_layer_samples(layer, samples, device=device)
        layer.cpu()
        if checkpoints is not None:
            checkpoints.save(
                layer_name,
                layer,
                results,
                samples,
                fp_samples,
                reporter.data if reporter is not None else None,
                awq_layers,
            )
            logger.info(
                "%s checkpoint committed (%d/%d layers)",
                layer_name,
                layer_index,
                len(layers),
            )
        if release_finished:
            from flagos_compressor.calibration.memory import (
                release_finished_weights,
                reclaim_host_memory,
            )

            released = release_finished_weights(layer_name, layer, results)
            reclaim_host_memory()
            logger.info(
                "%s discarded finished floating weights: %d bytes", layer_name, released
            )
        _empty_device_cache(device)
    if policy.method == "awq":
        _write_awq_report(awq_report_path, awq_layers, "complete")
    if reporter is not None:
        reporter.complete(len(all_results))
    return all_results


__all__ = [
    "NativeQuantizedLayer",
    "W8A8ChannelWeights",
    "quantize_layer_awq",
    "quantize_layer_autoround",
    "quantize_layer_gptq",
    "quantize_model_sequential",
    "selected_linears",
]
