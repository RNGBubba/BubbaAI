"""The one architecture manifest, loaded and resolved for a model preset.

`configs/architecture-release.json` is the single source of truth for which
modules exist, which layers they attach to, the active-versus-gated policy and
the parameter budget. `BubbaModel` builds from this file; it never decides a
module placement ad hoc at runtime.

Attach layers are given per model depth (12 or 36), so the same manifest
covers both the 154M development preset and the 1.785B release preset.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


def manifest_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "architecture-release.json"


@dataclass(frozen=True)
class ModuleSpec:
    name: str
    kind: str
    attach_layers: dict[str, tuple[int, ...]]
    gate: str = "closed"
    config: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.kind:
            raise ValueError("a module needs a name and a kind")
        if self.gate not in ("closed", "open"):
            raise ValueError(f"unknown gate state {self.gate!r}")
        if not self.attach_layers:
            raise ValueError("a module needs attach layers")

    def layers_for(self, depth: int) -> tuple[int, ...]:
        layers = self.attach_layers.get(str(depth))
        if layers is None:
            raise ValueError(
                f"module {self.name!r} has no attach layers for a {depth}-layer preset"
            )
        for layer in layers:
            if not 0 <= layer < depth:
                raise ValueError(
                    f"module {self.name!r} attaches at layer {layer}, outside a "
                    f"{depth}-layer preset"
                )
        if len(set(layers)) != len(layers):
            raise ValueError(f"module {self.name!r} repeats an attach layer")
        return tuple(layers)


@dataclass(frozen=True)
class ArchitectureSpec:
    name: str
    version: str
    modules: tuple[ModuleSpec, ...]
    policy: dict[str, Any]
    parameter_budget: dict[str, Any]

    def __post_init__(self) -> None:
        names = [module.name for module in self.modules]
        if len(set(names)) != len(names):
            raise ValueError("module names must be unique")

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ArchitectureSpec:
        modules = tuple(
            ModuleSpec(
                name=entry["name"],
                kind=entry["kind"],
                attach_layers={
                    str(depth): tuple(int(layer) for layer in layers)
                    for depth, layers in entry["attach_layers"].items()
                },
                gate=entry.get("gate", "closed"),
                config=entry.get("config") or {},
            )
            for entry in payload["modules"]
        )
        return cls(
            name=payload["name"],
            version=payload["version"],
            modules=modules,
            policy=dict(payload.get("policy", {})),
            parameter_budget=dict(payload.get("parameter_budget", {})),
        )

    @classmethod
    def load(cls, path: str | Path | None = None) -> ArchitectureSpec:
        path = Path(path) if path is not None else manifest_path()
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(payload)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "policy": self.policy,
            "parameter_budget": self.parameter_budget,
            "modules": [
                {
                    "name": module.name,
                    "kind": module.kind,
                    "attach_layers": {
                        depth: list(layers) for depth, layers in module.attach_layers.items()
                    },
                    "gate": module.gate,
                    "config": module.config or {},
                }
                for module in self.modules
            ],
        }

    def resolved_layers(self, depth: int) -> dict[str, tuple[int, ...]]:
        return {module.name: module.layers_for(depth) for module in self.modules}

    def kinds(self) -> tuple[str, ...]:
        return tuple(module.kind for module in self.modules)

    def by_kind(self, kind: str) -> ModuleSpec:
        matches = [module for module in self.modules if module.kind == kind]
        if len(matches) != 1:
            raise KeyError(f"expected exactly one module of kind {kind!r}, found {len(matches)}")
        return matches[0]


def release_architecture() -> ArchitectureSpec:
    return ArchitectureSpec.load()


def count_parameters(model: torch.nn.Module) -> dict[str, int]:
    """The one authoritative count: a direct sum over ``state_dict()`` tensors."""

    total = 0
    seen: set[int] = set()
    per_prefix: dict[str, int] = {}
    for name, tensor in model.state_dict().items():
        if tensor.data_ptr() and id(tensor) in seen:
            continue
        seen.add(tensor.data_ptr() or id(tensor))
        total += int(tensor.numel())
        prefix = "sidecar" if name.startswith("model.bus") else name.split(".")[0]
        per_prefix[prefix] = per_prefix.get(prefix, 0) + int(tensor.numel())
    return {"total": total, "per_prefix": per_prefix}


__all__: Iterable[str] = (
    "ArchitectureSpec",
    "ModuleSpec",
    "count_parameters",
    "manifest_path",
    "release_architecture",
)
