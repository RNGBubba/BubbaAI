"""Hand-rolled LoRA for the Bubba exports.

No PEFT, no Unsloth. Each targeted ``nn.Linear`` (including bitsandbytes
``Linear4bit``) is wrapped in a module that keeps the frozen base and adds a
rank-r update. The update starts at zero, so an untrained adapter is exactly
the base model.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn


class LoRALinear(nn.Module):
    """Frozen base projection plus a trainable low-rank delta."""

    def __init__(self, base: nn.Linear, r: int, alpha: int, dropout: float) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        self.r = int(r)
        self.alpha = int(alpha)
        self.scaling = float(alpha) / float(r)
        self.dropout = nn.Dropout(float(dropout)) if dropout and dropout > 0 else nn.Identity()
        device = base.weight.device
        self.lora_A = nn.Parameter(
            torch.empty(self.r, base.in_features, dtype=torch.float32, device=device)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, self.r, dtype=torch.float32, device=device)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        dropped = self.dropout(x)
        # The low-rank path runs in fp32; the result is cast back so the
        # residual stream keeps the base model's dtype.
        delta = F.linear(F.linear(dropped.to(self.lora_A.dtype), self.lora_A), self.lora_B)
        return out + (delta * self.scaling).to(out.dtype)


def _parent(model: nn.Module, name: str) -> tuple[nn.Module, str]:
    parent_name, _, leaf = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    return parent, leaf


def inject_lora(
    model: nn.Module,
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
    skip: tuple[str, ...] = ("lm_head",),
) -> dict[str, Any]:
    """Wrap every ``nn.Linear`` leaf except the tied top-level LM head.

    The export's LM head is the embedding matrix, so ``lm_head`` normally does
    not exist as a Linear. The diffusion refiner's own ``lm_head`` Linear is
    intentionally adapted.
    """

    targets: list[tuple[str, nn.Linear]] = []
    for name, module in model.named_modules():
        if not name or not isinstance(module, nn.Linear):
            continue
        if isinstance(module, LoRALinear) or name in skip:
            continue
        targets.append((name, module))

    for name, module in targets:
        parent, leaf = _parent(model, name)
        setattr(parent, leaf, LoRALinear(module, r, alpha, dropout))

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    trainable = []
    for _name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            module.lora_A.requires_grad_(True)
            module.lora_B.requires_grad_(True)
            trainable.extend([module.lora_A, module.lora_B])
    if not trainable:
        raise RuntimeError("no Linear modules were found to adapt")
    total = sum(parameter.numel() for parameter in trainable)
    return {
        "modules": len(targets),
        "parameters": total,
        "r": int(r),
        "alpha": int(alpha),
        "scaling": float(alpha) / float(r),
        "dropout": float(dropout),
    }


def lora_modules(model: nn.Module) -> list[tuple[str, LoRALinear]]:
    return [
        (name, module) for name, module in model.named_modules() if isinstance(module, LoRALinear)
    ]


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def save_adapter(
    model: nn.Module,
    folder: str | Path,
    base_model: str,
    step: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write ``adapter.safetensors`` + ``adapter.json`` in the export contract."""

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    modules: list[str] = []
    for name, module in lora_modules(model):
        modules.append(name)
        tensors[f"A::{name}"] = module.lora_A.detach().cpu().contiguous()
        tensors[f"B::{name}"] = module.lora_B.detach().cpu().contiguous()
    if not tensors:
        raise RuntimeError("adapter has no LoRA modules")
    save_file(tensors, str(folder / "adapter.safetensors"))
    first = lora_modules(model)[0][1]
    meta: dict[str, Any] = {
        "format": "bubba-lora-v1",
        "r": first.r,
        "alpha": first.alpha,
        "scaling": first.scaling,
        "dropout": float(first.dropout.p) if isinstance(first.dropout, nn.Dropout) else 0.0,
        "base_model": str(base_model),
        "step": int(step),
        "modules": modules,
        "parameters": sum(t.numel() for t in tensors.values()),
    }
    if extra:
        meta.update(extra)
    (folder / "adapter.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def load_adapter_into(model: nn.Module, folder: str | Path) -> dict[str, Any]:
    """Load A/B tensors from a checkpoint into an already-injected model."""

    folder = Path(folder)
    meta = json.loads((folder / "adapter.json").read_text(encoding="utf-8"))
    tensors = load_file(str(folder / "adapter.safetensors"), device="cpu")
    wanted = dict(lora_modules(model))
    loaded = 0
    missing: list[str] = []
    for key, value in tensors.items():
        if key.startswith("A::"):
            name, attr = key[3:], "lora_A"
        elif key.startswith("B::"):
            name, attr = key[3:], "lora_B"
        else:
            continue
        module = wanted.get(name)
        if module is None:
            missing.append(name)
            continue
        target = getattr(module, attr)
        if tuple(value.shape) != tuple(target.shape):
            raise RuntimeError(
                f"adapter shape mismatch for {name}.{attr}: {tuple(value.shape)} vs {tuple(target.shape)}"
            )
        with torch.no_grad():
            target.copy_(value.to(device=target.device, dtype=target.dtype))
        loaded += 1
    if missing:
        raise RuntimeError(f"adapter targets modules the model does not have: {missing[:5]}")
    if loaded == 0:
        raise RuntimeError("adapter.safetensors contained no usable A::/B:: tensors")
    return meta
