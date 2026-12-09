"""The shared latent bus: every neural family attaches through one gate.

``h' = h + alpha_l * W_out . f(LN(h), state)``

``W_out`` is zero-initialized and ``alpha`` starts at exactly zero, so a closed
bus is a bit-exact no-op. With every gate closed the hybrid forward pass equals
the core forward pass; the test compares logits with ``torch.equal``.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from ..util import stable_int
from .layers import Linear, RMSNorm

# Public default, re-exported by ``bubba.modeling``. The release path sets its
# own attach layers from the architecture spec, so this constant is a convenience
# for external callers, not a graph input (AI-26).
DEFAULT_ATTACH_LAYERS: tuple[int, ...] = (2, 8, 15, 22)

# A LayerScale-style opening: the gate is live, but its first update is small
# enough that eleven families opening at once cannot blow up the residual stream.
GATE_INIT_STD = 1e-3


class Sidecar(nn.Module):
    """Base class for a neural family attached to the bus at given layers."""

    name: str = "sidecar"

    def __init__(self, hidden_size: int, attach_layers: Sequence[int]) -> None:
        super().__init__()
        if not attach_layers:
            raise ValueError("a sidecar needs at least one attachment layer")
        self.hidden_size = int(hidden_size)
        self.attach_layers = tuple(int(layer) for layer in attach_layers)
        if len(set(self.attach_layers)) != len(self.attach_layers):
            raise ValueError("attach_layers must be unique")
        self.norm = RMSNorm(hidden_size)
        nn.init.ones_(self.norm.weight)
        self.out_proj = Linear(hidden_size, hidden_size)
        nn.init.zeros_(self.out_proj.weight)
        self.alpha = nn.Parameter(torch.zeros(len(self.attach_layers)))
        self._open_layers: set[int] | None = None

    def compute(
        self,
        hidden_norm: torch.Tensor,
        layer: int,
        context: dict | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def forward(
        self,
        hidden_states: torch.Tensor,
        layer: int,
        context: dict | None = None,
    ) -> torch.Tensor:
        if layer not in self.attach_layers:
            raise ValueError(f"{self.name} does not attach at layer {layer}")
        index = self.attach_layers.index(layer)
        delta = self.out_proj(self.compute(self.norm(hidden_states), layer, context))
        return delta * self.alpha[index].to(delta.dtype)

    def gate_values(self) -> list[float]:
        if self.alpha.is_meta:
            # A meta build has no values yet. Gates are closed unless ``open_``
            # or ``load_state`` already cached their open layers; the real
            # alpha arrives with the state dict, whose hook refreshes the cache.
            return [0.0 for _ in self.attach_layers]
        return [float(value) for value in self.alpha.detach().cpu().tolist()]

    def _apply(self, fn, recurse: bool = True):
        """Keep the per-layer gates in fp32 through every model dtype cast.

        bf16 near 1.0 has a resolution of ~0.004, larger than one AdamW step
        at this learning rate, so a bf16 gate rounds every update back to 1.0.
        The forward multiply casts alpha to the activation dtype explicitly,
        so the autograd cast returns the gradient in fp32.
        """

        super()._apply(fn, recurse)
        if self.alpha.dtype != torch.float32:
            with torch.no_grad():
                self.alpha.data = self.alpha.data.float()
        return self

    def _refresh_open_layers(self) -> None:
        self._open_layers = {
            layer
            for layer, value in zip(self.attach_layers, self.gate_values(), strict=False)
            if value != 0.0
        }

    def is_open_at(self, layer: int) -> bool:
        """A cached, sync-free answer: is this family live at this layer?"""

        if self._open_layers is None:
            self._refresh_open_layers()
        return layer in self._open_layers

    @property
    def has_open(self) -> bool:
        if self._open_layers is None:
            self._refresh_open_layers()
        return bool(self._open_layers)

    def _load_from_state_dict(
        self,
        state_dict: dict,
        prefix: str,
        local_metadata: dict,
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        self._open_layers = None


class LatentBus(nn.Module):
    """Registry and executor for sidecars on the single residual stream."""

    def __init__(self, hidden_size: int, num_hidden_layers: int) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.sidecars = nn.ModuleList()
        self._names: list[str] = []
        self.disabled: set[str] = set()
        self.enabled = True

    def register(self, sidecar: Sidecar) -> None:
        if not isinstance(sidecar, Sidecar):
            raise TypeError("only Sidecar instances can be registered")
        if sidecar.name in self._names:
            raise ValueError(f"a sidecar named {sidecar.name!r} is already registered")
        if sidecar.hidden_size != self.hidden_size:
            raise ValueError(f"sidecar hidden size {sidecar.hidden_size} != bus {self.hidden_size}")
        for layer in sidecar.attach_layers:
            if not 0 <= layer < self.num_hidden_layers:
                raise ValueError(f"attach layer {layer} out of range")
        self.sidecars.append(sidecar)
        self._names.append(sidecar.name)

    @property
    def names(self) -> list[str]:
        return list(self._names)

    def get(self, name: str) -> Sidecar:
        if name not in self._names:
            raise KeyError(f"no sidecar named {name!r}")
        return self.sidecars[self._names.index(name)]

    def _active_sidecars(self) -> list[Sidecar]:
        if not self.enabled:
            return []
        return [
            sidecar
            for sidecar in self.sidecars
            if sidecar.name not in self.disabled and sidecar.has_open
        ]

    @property
    def closed(self) -> bool:
        """True when nothing can change the residual stream (bit-exact no-op)."""

        return not self._active_sidecars()

    def forward(
        self,
        hidden_states: torch.Tensor,
        layer: int,
        context: dict | None = None,
    ) -> torch.Tensor:
        # Iterate the sidecars directly: building the active list here would
        # allocate once per layer (FS-21). A layer with no open sidecar returns
        # the residual stream unchanged, which is the same as the closed path.
        if not self.enabled:
            return hidden_states
        for sidecar in self.sidecars:
            if sidecar.name in self.disabled:
                continue
            if not sidecar.is_open_at(layer):
                continue
            hidden_states = hidden_states + sidecar(hidden_states, layer, context)
        return hidden_states

    def disable(self, name: str) -> None:
        if name not in self._names:
            raise KeyError(f"no sidecar named {name!r}")
        self.disabled.add(name)

    def enable(self, name: str) -> None:
        self.disabled.discard(name)

    def gates(self) -> dict[str, list[float]]:
        return {sidecar.name: sidecar.gate_values() for sidecar in self.sidecars}

    def state(self) -> dict:
        return {
            "names": self.names,
            "disabled": sorted(self.disabled),
            "enabled": self.enabled,
            "gates": self.gates(),
            "open_count": self.open_count,
        }

    def load_state(self, state: dict) -> None:
        for name in state.get("disabled", []):
            if name in self._names:
                self.disabled.add(name)
        self.enabled = bool(state.get("enabled", True))
        for name, values in (state.get("gates") or {}).items():
            if name not in self._names:
                continue
            sidecar = self.get(name)
            if len(values) != len(sidecar.attach_layers):
                raise ValueError(f"gate state for {name!r} has the wrong length")
            if not sidecar.alpha.is_meta:
                with torch.no_grad():
                    sidecar.alpha.copy_(torch.tensor(values, dtype=sidecar.alpha.dtype))
            # A meta copy has no storage, so derive the cache from the values
            # themselves; the state-dict load hook replaces it afterwards.
            sidecar._open_layers = {
                layer
                for layer, value in zip(sidecar.attach_layers, values, strict=False)
                if float(value) != 0.0
            }

    def open_all(self) -> None:
        """Open every family: the experiment starts with the whole hybrid live."""

        for sidecar in self.sidecars:
            if hasattr(sidecar, "open_"):
                sidecar.open_()

    def close_all(self) -> None:
        """Close every gate, restoring the bit-exact core graph."""

        for sidecar in self.sidecars:
            if hasattr(sidecar, "close"):
                sidecar.close()

    @property
    def open_count(self) -> int:
        return len(self._active_sidecars())

    def streaming_blockers(self) -> list[str]:
        """Open families whose output depends on the whole chunk, not one token."""

        blockers: list[str] = []
        for sidecar in self._active_sidecars():
            module = getattr(sidecar, "module", None)
            if module is not None and getattr(module, "requires_sequence", False):
                blockers.append(sidecar.name)
        return blockers


class GatedSidecar(Sidecar):
    """A release sidecar wrapped in one gate, closed and bit-exact by default.

    The inner module computes from the normalised residual stream; the shared
    ``out_proj`` starts at zero and ``alpha`` starts at zero, so the closed
    graph adds exactly zero. ``open_`` seeds the projection deterministically
    and sets alpha to one; ``close`` zeroes alpha and keeps the trained
    projection for reopening.
    """

    def __init__(
        self,
        name: str,
        module: nn.Module,
        hidden_size: int,
        attach_layers: Sequence[int],
    ) -> None:
        super().__init__(hidden_size, attach_layers)
        if not name:
            raise ValueError("a gate needs a name")
        self.name = name
        self.module = module

    def compute(
        self, hidden_norm: torch.Tensor, layer: int, context: dict | None = None
    ) -> torch.Tensor:
        return self.module(hidden_norm, context)

    def is_closed(self) -> bool:
        return not self.has_open

    def open_(self, seed: int | None = None) -> None:
        weight = self.out_proj.weight
        # ``from_pretrained`` builds the module on the meta device before the
        # checkpoint arrives. A meta tensor has no values to inspect or seed;
        # the real weights come with the state dict, whose load hook clears
        # ``_open_layers`` so gates are recomputed from the loaded alpha.
        if not weight.is_meta and bool(torch.count_nonzero(weight) == 0):
            generator = torch.Generator().manual_seed(
                stable_int(f"{self.name}:gate") if seed is None else int(seed)
            )
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=GATE_INIT_STD, generator=generator)
        with torch.no_grad():
            self.alpha.fill_(1.0)
        self._open_layers = set(self.attach_layers)

    def close(self) -> None:
        with torch.no_grad():
            self.alpha.zero_()
        self._open_layers = set()
