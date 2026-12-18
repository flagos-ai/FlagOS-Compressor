"""Transformers-v5-style MoE expert linearization for calibration.

Fused 3D expert parameters are exposed as ordinary 2D ``nn.Linear`` modules so
GPTQ/AWQ hooks and native per-expert checkpoint loaders can use them. The outer
router and decoder implementations remain the original Transformers modeling.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import nn


# Each active bank has one counter per expert. Keep the mode local to the
# calibration pass, including when an observer or a model forward raises.
_ACTIVE_BANKS: ContextVar[dict[nn.Module, list[int]] | None] = ContextVar(
    "calibration_expert_banks", default=None
)


@contextmanager
def route_count_attempt() -> Iterator[None]:
    """Discard partial route counts when a microbatch has to be retried."""
    banks = _ACTIVE_BANKS.get()
    previous = [(rows, rows.copy()) for rows in banks.values()] if banks else []
    try:
        yield
    except Exception:
        for rows, snapshot in previous:
            rows[:] = snapshot
        raise


@contextmanager
def expert_calibration(
    layer: nn.Module,
    projections: Collection[str],
    *,
    enabled: bool,
    routed_rows: dict[str, int] | None = None,
) -> Iterator[None]:
    """Run selected banks densely and record the original Top-K assignments.

    GPTQ can observe different projections in separate passes. Only charge
    the projections observed in this pass, even when the whole bank runs.
    """
    banks = {}
    counters = {}
    if enabled:
        selected = set(projections)
        for root, bank in layer.named_modules():
            if not isinstance(bank, LinearExperts2D):
                continue
            prefix = f"{root}." if root else ""
            counts = [0] * len(bank)
            for index, expert in enumerate(bank):
                for child, _ in expert.named_children():
                    name = f"{prefix}{index}.{child}"
                    if name in selected:
                        banks[bank] = counts
                        counters[name] = (counts, index)

    token = _ACTIVE_BANKS.set(banks)
    try:
        yield
    finally:
        _ACTIVE_BANKS.reset(token)
        if routed_rows is not None:
            for name, (counts, index) in counters.items():
                routed_rows[name] = counts[index]


def _default_apply_gate(value: torch.Tensor) -> torch.Tensor:
    gate, up = value.chunk(2, dim=-1)
    return torch.nn.functional.silu(gate) * up


class _ClippedGate:
    """Carry DeepSeek's activation semantics without retaining fused weights."""

    def __init__(self, original):
        self.limit = original.limit
        self.act_fn = original.act_fn

    def apply(self, value):
        gate, up = value.chunk(2, dim=-1)
        return self.act_fn(gate.clamp(max=self.limit)) * up.clamp(
            min=-self.limit, max=self.limit
        )


def _linear(weight: torch.Tensor, bias: torch.Tensor | None = None) -> nn.Linear:
    out_features, in_features = weight.shape
    module = nn.Linear(
        in_features,
        out_features,
        bias=bias is not None,
        device="meta",
        dtype=weight.dtype,
    )
    module.weight = nn.Parameter(weight, requires_grad=False)
    if bias is not None:
        module.bias = nn.Parameter(bias, requires_grad=False)
    return module


class _GatedExpert(nn.Module):
    def __init__(
        self,
        gate_weight: torch.Tensor,
        up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        apply_gate: Callable[[torch.Tensor], torch.Tensor],
        gate_bias: torch.Tensor | None = None,
        up_bias: torch.Tensor | None = None,
        down_bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.gate_proj = _linear(gate_weight, gate_bias)
        self.up_proj = _linear(up_weight, up_bias)
        self.down_proj = _linear(down_weight, down_bias)
        self.apply_gate = apply_gate

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        combined = torch.cat(
            [self.gate_proj(hidden_states), self.up_proj(hidden_states)], dim=-1
        )
        return self.down_proj(self.apply_gate(combined))


class _UngatedExpert(nn.Module):
    def __init__(
        self,
        up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        activation: Callable[[torch.Tensor], torch.Tensor],
        up_bias: torch.Tensor | None = None,
        down_bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.up_proj = _linear(up_weight, up_bias)
        self.down_proj = _linear(down_weight, down_bias)
        self.activation = activation

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.activation(self.up_proj(hidden_states)))


class LinearExperts2D(nn.ModuleList):
    def __init__(self, original: nn.Module):
        self.num_experts = int(original.down_proj.shape[0])
        self.has_gate = isinstance(getattr(original, "gate_up_proj", None), nn.Parameter)
        self.has_bias = isinstance(getattr(original, "down_proj_bias", None), nn.Parameter)
        down = original.down_proj
        source_up = original.gate_up_proj if self.has_gate else original.up_proj

        # Standard Transformers experts are either [E, out, in] or [E, in, out].
        hidden_dim = int(getattr(original, "hidden_dim", 0))
        if not hidden_dim:
            hidden_dim = int(down.shape[1])
        non_transposed = down.shape[1] == hidden_dim
        intermediate = int(down.shape[2] if non_transposed else down.shape[1])
        apply_gate = getattr(original, "_apply_gate", None)
        if (
            original.__class__.__name__ == "DeepseekV4Experts"
            and apply_gate is not None
        ):
            apply_gate = _ClippedGate(original).apply
        activation = getattr(original, "act_fn", nn.Identity())

        experts: list[nn.Module] = []
        for index in range(self.num_experts):
            down_weight = down[index] if non_transposed else down[index].t()
            down_bias = (
                original.down_proj_bias[index] if self.has_bias else None
            )
            if self.has_gate:
                fused = source_up[index] if non_transposed else source_up[index].t()
                gate_weight = fused[:intermediate]
                up_weight = fused[intermediate:]
                gate_bias = up_bias = None
                if self.has_bias:
                    fused_bias = original.gate_up_proj_bias[index]
                    gate_bias = fused_bias[:intermediate]
                    up_bias = fused_bias[intermediate:]
                if apply_gate is None:
                    apply_gate = _default_apply_gate
                experts.append(
                    _GatedExpert(
                        gate_weight,
                        up_weight,
                        down_weight,
                        apply_gate,
                        gate_bias,
                        up_bias,
                        down_bias,
                    )
                )
            else:
                up_weight = source_up[index] if non_transposed else source_up[index].t()
                up_bias = original.up_proj_bias[index] if self.has_bias else None
                experts.append(
                    _UngatedExpert(
                        up_weight,
                        down_weight,
                        activation,
                        up_bias,
                        down_bias,
                    )
                )
        super().__init__(experts)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        active = _ACTIVE_BANKS.get()
        routed = active.get(self) if active else None
        execution = getattr(self, "_calibration_execution", None)
        if execution is not None:
            return execution.experts(
                self, hidden_states, top_k_index, top_k_weights, routed_rows=routed
            )
        final = torch.zeros_like(hidden_states)
        # Preserve the slot-major order of the original one-hot mask without
        # allocating [tokens, top_k, experts] or synchronizing for each expert.
        ids = top_k_index.t().reshape(-1).long()
        counts = ids.new_zeros(self.num_experts)
        counts.scatter_add_(0, ids, torch.ones_like(ids))
        order = ids.argsort(stable=True)
        stride = max(top_k_index.shape[0], 1)
        tokens = order % stride
        slots = order // stride
        offset = 0
        for expert_index, count in enumerate(counts.tolist()):
            if routed is None and not count:
                continue
            token_indices = tokens[offset : offset + count]
            top_k_position = slots[offset : offset + count]
            offset += count
            expert = self[expert_index]
            if routed is None:
                expert_output = expert(hidden_states[token_indices])
            else:
                # Match llm-compressor's calibrate_all_experts behavior. Slice
                # after the forward even for an empty route, preserving the
                # zero-gradient path to this expert during AutoRound.
                routed[expert_index] += count
                expert_output = expert(hidden_states)[token_indices]
            weighted = expert_output * top_k_weights[
                token_indices, top_k_position, None
            ]
            final.index_add_(0, token_indices, weighted.to(final.dtype))
        return final


def _is_fused_experts(module: nn.Module) -> bool:
    return isinstance(getattr(module, "down_proj", None), nn.Parameter) and (
        isinstance(getattr(module, "gate_up_proj", None), nn.Parameter)
        or isinstance(getattr(module, "up_proj", None), nn.Parameter)
    )


def linearize_fused_experts(model: nn.Module) -> list[str]:
    targets = [
        (name, module)
        for name, module in model.named_modules()
        if name and _is_fused_experts(module)
    ]
    for name, module in targets:
        model.set_submodule(
            name,
            LinearExperts2D(module),
        )
    return [name for name, _ in targets]


__all__ = ["LinearExperts2D", "expert_calibration", "linearize_fused_experts"]
