"""A small, dependency-free LoRA fallback for the custom Linear layers.

Unsloth/PEFT may not patch the bus or the custom projections. This adapter is
the measured fallback: freeze the base model, train rank-limited deltas on the
named projections, and merge them back into a native checkpoint.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from ..modeling.layers import Linear


class LoRALinear(nn.Module):
    def __init__(self, base: Linear, rank: int = 16, alpha: float = 16.0) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError("rank must be positive")
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.normal_(self.lora_a, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        return self.base.weight + (self.lora_b @ self.lora_a) * self.scale


def apply_lora(
    model: nn.Module,
    rank: int = 16,
    alpha: float = 16.0,
    target_names: Iterable[str] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ),
) -> list[str]:
    """Freeze the model and replace named Linear projections with LoRA wrappers."""

    for parameter in model.parameters():
        parameter.requires_grad = False
    targets = set(target_names)
    replaced: list[str] = []
    for module_name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in targets and isinstance(child, Linear):
                setattr(module, child_name, LoRALinear(child, rank=rank, alpha=alpha))
                replaced.append(f"{module_name}.{child_name}" if module_name else child_name)
    if not replaced:
        raise ValueError(f"no LoRA target modules found; looked for {sorted(targets)}")
    return replaced


def merge_lora(model: nn.Module) -> nn.Module:
    """Replace every LoRALinear with its merged base Linear in place."""

    for _module_name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                merged = child.base
                with torch.no_grad():
                    merged.weight.copy_(child.merged_weight())
                setattr(module, child_name, merged)
    return model


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


__all__ = ["LoRALinear", "apply_lora", "merge_lora", "trainable_parameters"]
