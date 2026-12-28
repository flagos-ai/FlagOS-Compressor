from __future__ import annotations

import json
import logging
from pathlib import Path
import tempfile
from contextlib import ExitStack, contextmanager

from flagos_compressor.backends.registry import build_backend
from flagos_compressor.cli.helpers import build_quantization_policy, ensure_no_unmatched, print_plan
from flagos_compressor.cli.execution import execute_checkpoint, parallel_devices, print_parallel_plan
from flagos_compressor.core.executor import execute_plan
from flagos_compressor.core.moe_layout import select_moe_layout
from flagos_compressor.core.planner import build_quantize_plan
from flagos_compressor.inspect.checkpoint_scanner import scan_hf_safetensors

logger = logging.getLogger(__name__)


@contextmanager
def _calibration_source(model_path: str, backend):
    """Materialize source FP4/FP8 weights as BF16 before Transformers loading."""
    from flagos_compressor.core.planner import build_convert_plan

    profile = scan_hf_safetensors(model_path)
    needs_conversion = any(
        tensor.role == "weight"
        and tensor.storage_format in {"fp4_e2m1_e8m0", "fp8_block_e8m0", "mxfp8_e4m3_e8m0", "nvfp4"}
        for tensor in profile.tensors.values()
    )
    if not needs_conversion:
        yield model_path
        return
    with tempfile.TemporaryDirectory(prefix="flagos-calibration-bf16-") as directory:
        plan = build_convert_plan(profile)
        ensure_no_unmatched(plan)
        logger.info("Staging source FP4/FP8 weights as BF16 for model calibration")
        execute_plan(model_path, directory, plan, backend)
        yield directory


def _run_calibrated(args, policy) -> None:
    from flagos_compressor.calibration.data import build_calibration_batches
    from flagos_compressor.calibration.inputs import prepare_calibration_inputs
    from flagos_compressor.calibration.modeling import (
        decoder_layers,
        load_transformers_model,
    )
    from flagos_compressor.calibration.runner import quantize_model_sequential
    from flagos_compressor.formats.native_quantized import (
        prepare_w8a8_output,
        save_w8a8,
        save_native_quantized_model,
    )

    from flagos_compressor.core.parallel import validate_backend_device

    validate_backend_device(args.backend, args.device)
    backend = build_backend(args.backend, args.device, fallback_policy=args.fallback_policy)
    if not backend.is_available():
        raise RuntimeError(
            f"{backend.name.upper()} calibration requested but the backend is unavailable"
        )
    device = backend.device
    execution = None
    devices = getattr(args, "calibration_devices", None)
    if devices:
        if policy.method not in {"awq", "autoround"}:
            raise ValueError(
                "Parallel calibration currently supports AWQ and AutoRound"
            )
        from flagos_compressor.core.parallel import normalize_devices
        from flagos_compressor.calibration.parallel import CalibrationExecution

        devices = normalize_devices(args.backend, devices)
        primary = normalize_devices(args.backend, [str(device)])[0]
        if devices[0] != primary:
            raise ValueError("First calibration device must match --device")
    checkpoints = None
    checkpoint_dir = getattr(args, "calibration_checkpoint_dir", None)
    if policy.is_w8a8 and checkpoint_dir:
        # Recovery state contains calibration data and must never ship with the model.
        recovery = Path(checkpoint_dir).resolve()
        if any(
            recovery.is_relative_to(Path(path).resolve())
            for path in (args.input, args.output)
        ):
            raise ValueError(
                "Keep calibration checkpoints outside W8A8 source and output directories"
            )
    with ExitStack() as stack:
        if devices:
            execution = CalibrationExecution(
                tuple(devices),
                batch_size=getattr(args, "calibration_microbatch_size", 8),
                expert_chunk_size=getattr(args, "calibration_expert_chunk_size", 16),
            )
            stack.callback(execution.close)
        model_source = stack.enter_context(_calibration_source(args.input, backend))
        if policy.is_w8a8:
            output_checkpoint = prepare_w8a8_output(
                model_source, args.output, original_source=args.input
            )
        model, tokenizer = load_transformers_model(
            model_source,
            trust_remote_code=policy.calibration.trust_remote_code,
        )
        layers = decoder_layers(model)
        if policy.target_scheme_rules:
            from flagos_compressor.calibration.plan import build_calibration_plan

            plan = build_calibration_plan(layers, policy)
            output = Path(args.output)
            output.mkdir(parents=True, exist_ok=True)
            (output / "calibration_plan.json").write_text(
                json.dumps(plan, indent=2) + "\n", encoding="utf-8"
            )
            logger.info(
                "Resolved calibrated module bit widths: %s", plan["weight_bits_counts"]
            )
        batches = build_calibration_batches(tokenizer, policy.calibration)
        if checkpoint_dir:
            from flagos_compressor.calibration.checkpoint import (
                LayerCheckpoints,
                calibration_identity,
            )

            identity = calibration_identity(
                args.input,
                policy,
                batches,
                excluded_paths=(args.output, checkpoint_dir),
            )
            checkpoints = LayerCheckpoints(checkpoint_dir, identity)
        samples, layer_kwargs = prepare_calibration_inputs(
            model,
            layers,
            batches,
            device=device,
        )
        quantized = quantize_model_sequential(
            layers,
            samples,
            policy,
            device=device,
            awq_report_path=(
                Path(args.output) / "awq_scaling_report.json"
                if policy.method == "awq"
                else None
            ),
            layer_kwargs=layer_kwargs,
            report_path=Path(args.output) / "calibration_report.json",
            execution=execution,
            checkpoints=checkpoints,
            release_finished=bool(execution is not None or checkpoints is not None),
        )
        if policy.is_w8a8:
            stats = save_w8a8(
                output_checkpoint, args.output, model, quantized, policy,
                calibration_blocks=len(batches),
            )
            logger.info("Done.")
            logger.info("Method: %s", policy.method.upper())
            logger.info("Strategy: %s", policy.strategy)
            logger.info("W8A8 scale dtype: %s", policy.scale_dtype)
            logger.info("W8A8 Linear modules: %d", stats.quantized_linears)
            logger.info("Explicit RTN fallback modules: %d", stats.fallback_linears)
            logger.info("Kept tensors: %d", stats.kept)
            logger.info("Output tensors: %d", stats.output_tensors)
            logger.info("Calibration blocks: %d", stats.calibration_blocks)
            logger.info("Checkpoint format: %s", policy.format)
            logger.info("Manifest: %s", Path(args.output) / "quantization_manifest.json")
            logger.info("Report: %s", Path(args.output) / "quantization_report.json")
            return
        autoround_config = None
        if policy.method == "autoround":
            from flagos_compressor.integrations.autoround import (
                official_autoround_export_config,
            )

            autoround_config = official_autoround_export_config(policy)
        save_native_quantized_model(
            model_source,
            args.output,
            model,
            quantized,
            method=policy.method,
            bits=policy.num_bits,
            group_size=int(policy.group_size or -1),
            desc_act=policy.gptq.desc_act,
            damp_percent=policy.gptq.damp_percent,
            true_sequential=policy.gptq.true_sequential,
            static_groups=policy.gptq.static_groups,
            symmetric=policy.gptq.symmetric,
            awq_zero_point=policy.awq.zero_point,
            awq_version=policy.awq.version,
            autoround_config=autoround_config,
        )
    logger.info(
        "Done. Requested %s; calibrated Linear modules: %d; explicit RTN fallback modules: %d",
        policy.method.upper(),
        sum(result.algorithm == policy.method for result in quantized.values()),
        sum(result.algorithm == "rtn" for result in quantized.values()),
    )
    logger.info("Checkpoint format: %s", policy.format)


def _selected_fused_expert(profile, policy) -> bool:
    """Whether the policy selects any fused 3D routed-expert bank."""
    return any(
        tensor.module_kind == "moe_routed_fused" and policy.selects(tensor)
        for tensor in profile.tensors.values()
    )


def _load_moe_layout(model_path: str, profile, policy):
    """Select a fused-expert layout only when fused experts are quantized."""
    if not _selected_fused_expert(profile, policy):
        return None
    config_path = Path(model_path) / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(
            "Quantizing fused routed experts requires config.json to select a "
            f"layout adapter, but {config_path} is missing"
        )
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    fused_banks = (
        (tensor.name, tensor.effective_logical_shape)
        for tensor in profile.tensors.values()
        if tensor.module_kind == "moe_routed_fused"
    )
    layout = select_moe_layout(config, fused_banks)
    logger.info("Using fused routed-expert layout: %s", layout.name)
    return layout


def run(args) -> None:
    import flagos_compressor.formats.register  # noqa: F401
    import flagos_compressor.quantizers.register  # noqa: F401

    policy = build_quantization_policy(args)
    devices = parallel_devices(args, method=policy.method)
    if policy.method in {"gptq", "awq", "autoround"}:
        if args.dry_run:
            profile = scan_hf_safetensors(args.input)
            selected = [
                tensor
                for tensor in profile.tensors.values()
                if policy.selects(tensor) and len(tensor.effective_logical_shape) == 2
            ]
            fused = [
                tensor
                for tensor in profile.tensors.values()
                if policy.selects(tensor) and len(tensor.effective_logical_shape) == 3
            ]
            print(f"Calibration quantization: {policy.method} -> {policy.format}")
            print(f"  selected 2D weights: {len(selected)}")
            print(f"  selected fused expert banks: {len(fused)}")
            if policy.target_scheme_rules:
                from collections import Counter

                counts = Counter()
                for tensor in selected + fused:
                    settings = policy.settings_for_name(
                        tensor.effective_name, tensor.tags
                    )
                    counts[(settings.num_bits, settings.group_size)] += 1
                for (bits, group), count in sorted(counts.items()):
                    print(
                        f"  W{bits}A16 group_size={group}: {count} checkpoint tensors/banks"
                    )
                print(
                    "  Actual Linear-module plan and fusion checks run after Transformers conversion, before calibration."
                )
            print(f"  calibration samples: {policy.calibration.samples}")
            print(f"  calibration sequence length: {policy.calibration.sequence_length}")
            return
        _run_calibrated(args, policy)
        return
    profile = scan_hf_safetensors(args.input)
    moe_layout = _load_moe_layout(args.input, profile, policy)
    plan = build_quantize_plan(profile, policy, moe_layout)
    ensure_no_unmatched(plan)
    if policy.target_scheme_rules:
        quantized_counts = {
            name: count
            for name, count in plan.output_format_counts.items()
            if name.startswith("compressed_tensors_")
        }
        if not quantized_counts:
            raise RuntimeError(
                "The per-selector schemes did not match any supported tensors"
            )
        if args.dry_run:
            print_plan(plan)
            print_parallel_plan(args, devices)
            return
        report = execute_checkpoint(args, plan, devices)
        logger.info("Done.")
        for name, count in sorted(quantized_counts.items()):
            logger.info("Selected %s tensors/banks: %d", name, count)
        logger.info("Kept tensors: %d", report.kept)
        logger.info("Manifest: %s/quantization_manifest.json", args.output)
        logger.info("Report: %s/quantization_report.json", args.output)
        return
    num_bits = policy.num_bits
    linear_format = (
        "compressed_tensors_w8a8_channelwise"
        if policy.is_w8a8
        else (
            "compressed_tensors_int8_channelwise"
            if policy.strategy == "channel"
            else f"compressed_tensors_int{num_bits}_groupwise"
        )
    )
    quantized_count = plan.output_format_counts.get(
        linear_format,
        0,
    )
    fused_moe_count = plan.output_format_counts.get(
        (
            "compressed_tensors_w8a8_channelwise_moe_fused"
            if policy.is_w8a8
            else f"compressed_tensors_int{num_bits}_moe_fused"
        ),
        0,
    )
    if quantized_count == 0 and fused_moe_count == 0:
        raise RuntimeError(
            f"The INT{num_bits} selectors did not match any supported tensors"
        )
    if args.dry_run:
        print_plan(plan)
        print_parallel_plan(args, devices)
        return
    report = execute_checkpoint(args, plan, devices)
    logger.info("Done.")
    logger.info("Strategy: %s", policy.strategy)
    if policy.is_w8a8:
        logger.info("W8A8 scale dtype: %s", policy.scale_dtype)
    logger.info(
        "W%dA%d tensors: %d",
        num_bits,
        policy.activation_num_bits,
        quantized_count,
    )
    logger.info(
        "W%dA%d fused MoE banks: %d",
        num_bits,
        policy.activation_num_bits,
        fused_moe_count,
    )
    logger.info("Converted tensors: %d", report.converted)
    logger.info("Kept tensors: %d", report.kept)
    logger.info("Manifest: %s/quantization_manifest.json", args.output)
    logger.info("Report: %s/quantization_report.json", args.output)
