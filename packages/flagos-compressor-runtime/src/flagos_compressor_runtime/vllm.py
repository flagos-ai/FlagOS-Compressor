"""vLLM 0.32 quantization extension; no installed FL edits or platform registration."""

from importlib.metadata import version
import logging
import torch

from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.fused_moe import (
    RoutedExperts,
    UnquantizedFusedMoEMethod,
)
from .contract import METHOD, FAMILIES, inspect_checkpoint, parse_config, resolve_scheme
from .audit import emit

logger = logging.getLogger(__name__)
_registered = False


class CompressorNPUConfig(QuantizationConfig):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.specs = parse_config(config)
        self.states = dict(self.specs)
        self.sources = {name: [name] for name in self.specs}

    @classmethod
    def get_name(cls):
        return METHOD

    @classmethod
    def get_supported_act_dtypes(cls):
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls):
        return 0

    @staticmethod
    def get_config_filenames():
        return ["quantize_config.json"]

    @classmethod
    def from_config(cls, config):
        return cls(config)

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        if hf_quant_cfg.get("provider") != "flagos-compressor":
            return None
        if user_quant not in (None, cls.get_name()):
            return None
        family = getattr(hf_config, "model_type", None)
        if family not in FAMILIES:
            raise ValueError(
                f"{cls.get_name()} release profile does not include {family}"
            )
        parse_config(hf_quant_cfg)
        return cls.get_name()

    def maybe_update_config(self, model_name, hf_config=None, revision=None):
        report = inspect_checkpoint(model_name)
        self.states = {name: None for name in report["float_modules"]}
        self.states.update(self.specs)
        emit(
            "artifact",
            config_sha256=report["config_sha256"],
            artifact_sha256=report["artifact_sha256"],
            algorithm=report["algorithm"],
            module_count=len(self.specs),
        )

    def apply_vllm_mapper(self, mapper):
        mapped = {}
        sources = {}
        for name, scheme in self.states.items():
            result = mapper.apply_list([name + ".qweight"])
            if not result:
                continue
            target = result[0].removesuffix(".qweight")
            if target in mapped and mapped[target] != scheme:
                raise ValueError(f"Fused/renamed modules disagree: {name} -> {target}")
            mapped[target] = scheme
            sources.setdefault(target, []).extend(self.sources.get(name, []))
        self.states = mapped
        self.sources = sources

    def get_quant_method(self, layer, prefix):
        if not isinstance(layer, (LinearBase, RoutedExperts)):
            return None
        from vllm.config import get_current_vllm_config_or_none

        runtime = get_current_vllm_config_or_none()
        if runtime is not None and not runtime.model_config.enforce_eager:
            raise ValueError(
                "The Compressor adapter requires --enforce-eager"
            )
        scheme = resolve_scheme(prefix, self.states, self.packed_modules_mapping)
        if scheme is None:
            if isinstance(layer, RoutedExperts):
                return UnquantizedFusedMoEMethod(layer.moe_config)
            return UnquantizedLinearMethod()
        method = self._make_method(layer, scheme, prefix)
        parent, _, leaf = prefix.rpartition(".")
        names = [prefix]
        if leaf in self.packed_modules_mapping:
            names += [parent + "." + n for n in self.packed_modules_mapping[leaf]]
        if isinstance(layer, RoutedExperts):
            names += [n for n in self.sources if n.startswith(prefix + ".")]
        method.source_modules = sorted(
            {n for key in names for n in self.sources.get(key, [])}
        )
        return method

    def _make_method(self, layer, scheme, prefix):
        if isinstance(layer, RoutedExperts):
            from .moe import CompressorNPUMoEMethod

            return CompressorNPUMoEMethod(scheme, layer.moe_config, prefix)
        from .linear import CompressorNPULinearMethod

        return CompressorNPULinearMethod(scheme, prefix)


def register_config():
    global _registered
    if _registered:
        return
    if version("vllm").split("+")[0] != "0.32.0":
        raise RuntimeError(
            "Compressor NPU adapter is qualified against vLLM 0.32.0 only"
        )
    from vllm.platforms import current_platform

    if current_platform.device_type != "npu":
        raise RuntimeError("Compressor NPU adapter requires the FL Ascend platform")
    register_quantization_config(METHOD)(CompressorNPUConfig)
    _registered = True
    logger.info(
        "Registered %s; stock FL platform/model registry remains active", METHOD
    )
    emit("registered", vllm=version("vllm"), fl=version("vllm-plugin-fl"))
