"""The release sidecar set: every family present, every gate closed by default.

Each family is wrapped in one gate: a zero-initialised output projection and a
per-attach-layer alpha initialised to exactly zero. With alpha zero the output is
bit-exactly zero, so the full graph is bit-exact to the core. Opening a gate
seeds that output projection deterministically and sets alpha to one; closing it
zeroes alpha and keeps the trained projection for reopening. The experiment
opens gates to train the sidecars.

The wrappers are deliberately thin. They do not replace the core attention or the
core MLP; every family computes from the residual stream and adds back through
its gate, which is the one-residual-stream constraint from the blueprint.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ..config import ModelConfig
from ..util import stable_int
from .architecture import ArchitectureSpec, ModuleSpec
from .bus import GatedSidecar
from .concept import ConceptHead
from .crossattn import CrossAttentionBridge
from .diffusion_head import DiffusionRefiner
from .engram import Engram
from .jepa import JEPAHead
from .latentmoe import LatentMoE
from .layers import Linear, RMSNorm
from .liquid import LiquidFilter
from .lrc import build_kernel
from .moe import MoE


def _init_internals(module: nn.Module, name: str) -> None:
    """Deterministically initialise sidecar weights *before* wrapping.

    The core is already initialised, so this consumes no core randomness and
    cannot perturb the core weights. Output projections are zeroed again by the
    gate wrapper afterwards, so the closed graph stays exact.
    """

    generator = torch.Generator().manual_seed(stable_int(f"{name}:init") & 0x7FFFFFFF)
    for child in module.modules():
        if isinstance(child, (Linear, nn.Linear)) and child.weight.numel():
            nn.init.normal_(child.weight, mean=0.0, std=0.02, generator=generator)
        elif isinstance(child, nn.Embedding) and child.weight.numel():
            nn.init.normal_(child.weight, mean=0.0, std=0.02, generator=generator)
        elif isinstance(child, RMSNorm):
            nn.init.ones_(child.weight)


class _MoEWrapper(nn.Module):
    def __init__(self, hidden: int, spec: ModuleSpec) -> None:
        super().__init__()
        config = spec.config or {}
        self.moe = MoE(
            hidden,
            int(config.get("intermediate", hidden * 2)),
            num_experts=int(config.get("experts", 4)),
            top_k=int(config.get("top_k", 2)),
            shared_expert=bool(config.get("shared", True)),
        )

    def forward(self, hidden: torch.Tensor, context: dict[str, Any] | None) -> torch.Tensor:
        return self.moe(hidden)


class _LatentMoEWrapper(nn.Module):
    def __init__(self, hidden: int, spec: ModuleSpec) -> None:
        super().__init__()
        config = spec.config or {}
        self.moe = LatentMoE(
            hidden,
            latent_size=int(config.get("latent", min(hidden, 384))),
            num_experts=int(config.get("experts", 4)),
            top_k=int(config.get("top_k", 2)),
            intermediate=int(config.get("intermediate", 0)) or None,
        )

    def forward(self, hidden: torch.Tensor, context: dict[str, Any] | None) -> torch.Tensor:
        return self.moe(hidden)


class _EngramWrapper(nn.Module):
    # The n-gram hash reads the current chunk's earlier tokens, so chunked
    # decoding would see a different bucket than a full pass.
    requires_sequence = True

    def __init__(self, hidden: int, spec: ModuleSpec) -> None:
        super().__init__()
        config = spec.config or {}
        self.engram = Engram(
            hidden,
            table_size=int(config.get("table_size", 4096)),
            ngram=int(config.get("ngram", 3)),
        )

    def forward(self, hidden: torch.Tensor, context: dict[str, Any] | None) -> torch.Tensor:
        if not context or "input_ids" not in context:
            raise ValueError("the Engram sidecar needs input_ids in its context")
        return self.engram(context["input_ids"], hidden)


class _HyperNetwork(nn.Module):
    """A conditional low-rank hyper-adapter (per-token gates, not full weights)."""

    def __init__(self, hidden: int, rank: int = 4) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError("rank must be positive")
        self.down = Linear(hidden, rank)
        self.gen = Linear(hidden, 2 * rank)
        self.up = Linear(rank, hidden)

    def forward(self, hidden: torch.Tensor, context: dict[str, Any] | None) -> torch.Tensor:
        u, v = self.gen(hidden).chunk(2, dim=-1)
        return self.up(self.down(hidden) * torch.tanh(u) + v)


class _LoopAdapter(nn.Module):
    def __init__(self, hidden: int, loops: int = 2) -> None:
        super().__init__()
        if loops < 1:
            raise ValueError("loops must be positive")
        self.loops = int(loops)
        self.step_embedding = nn.Embedding(loops, hidden)
        self.block = nn.Sequential(
            Linear(hidden, 256),
            nn.GELU(),
            Linear(256, hidden),
        )

    def forward(self, hidden: torch.Tensor, context: dict[str, Any] | None) -> torch.Tensor:
        state = hidden
        for index in range(self.loops):
            step = torch.full(
                (hidden.shape[0], hidden.shape[1]),
                index,
                device=hidden.device,
                dtype=torch.long,
            )
            state = state + self.step_embedding(step)
            state = state + self.block(state)
        return state - hidden


class _CrossAttentionWrapper(nn.Module):
    # Without an external source this bridge attends over the current chunk.
    requires_sequence = True

    def __init__(self, hidden: int, spec: ModuleSpec) -> None:
        super().__init__()
        config = spec.config or {}
        self.bridge = CrossAttentionBridge(hidden, num_heads=int(config.get("heads", 4)))

    def forward(self, hidden: torch.Tensor, context: dict[str, Any] | None) -> torch.Tensor:
        source = (context or {}).get("source_memory")
        if source is None:
            source = hidden
        source_mask = (context or {}).get("source_mask")
        return self.bridge(hidden, source, source_mask)


class _ConceptWrapper(nn.Module):
    # The concept head runs a causal mean over the chunk, so it cannot be
    # evaluated token-by-token.
    requires_sequence = True

    def __init__(self, hidden: int, spec: ModuleSpec) -> None:
        super().__init__()
        config = spec.config or {}
        concept_dim = int(config.get("concept_dim", 1024))
        self.head = ConceptHead(hidden, concept_dim)
        self.readout = Linear(concept_dim, hidden)
        nn.init.normal_(self.readout.weight, mean=0.0, std=0.02)

    def forward(self, hidden: torch.Tensor, context: dict[str, Any] | None) -> torch.Tensor:
        concept = self.head(hidden)
        if concept.dim() == 2:
            concept = concept.unsqueeze(1).expand(-1, hidden.shape[1], -1)
        return self.readout(concept)


class _DiffusionWrapper(nn.Module):
    def __init__(self, hidden: int, spec: ModuleSpec) -> None:
        super().__init__()
        config = spec.config or {}
        self.vocab_size = int(config.get("vocab_size", 512))
        self.refiner = DiffusionRefiner(hidden, self.vocab_size, steps=int(config.get("steps", 2)))

    def forward(self, hidden: torch.Tensor, context: dict[str, Any] | None) -> torch.Tensor:
        if not context or "vocabulary" not in context:
            raise ValueError("the diffusion sidecar needs the tied vocabulary in its context")
        vocabulary = context["vocabulary"][: self.vocab_size]
        mask = torch.ones(hidden.shape[:2], dtype=torch.bool, device=hidden.device)
        result = self.refiner(hidden, hidden, mask, vocabulary, return_logits=False)
        return result["state"] - hidden


class _JEPAWrapper(nn.Module):
    def __init__(self, hidden: int, spec: ModuleSpec) -> None:
        super().__init__()
        config = spec.config or {}
        projection = int(config.get("projection", 256))
        self.head = JEPAHead(hidden, projection)
        self.readout = Linear(projection, hidden)
        nn.init.normal_(self.readout.weight, mean=0.0, std=0.02)

    def forward(self, hidden: torch.Tensor, context: dict[str, Any] | None) -> torch.Tensor:
        return self.readout(self.head.predictor(hidden))


class _LiquidWrapper(nn.Module):
    requires_sequence = True

    def __init__(self, hidden: int, spec: ModuleSpec) -> None:
        super().__init__()
        self.filter = LiquidFilter(hidden)

    def forward(self, hidden: torch.Tensor, context: dict[str, Any] | None) -> torch.Tensor:
        return self.filter(hidden)


class _RecurrentWrapper(nn.Module):
    requires_sequence = True

    def __init__(self, hidden: int, spec: ModuleSpec) -> None:
        super().__init__()
        config = spec.config or {}
        self.hidden = int(hidden)
        self.heads = int(config.get("heads", 4))
        self.core = build_kernel(str(config.get("kernel", "gdn")), hidden, num_heads=self.heads)

    def set_kernel(self, name: str) -> None:
        self.core = build_kernel(name, self.hidden, num_heads=self.heads)
        _init_internals(self.core, f"recurrent:{name}")

    def forward(self, hidden: torch.Tensor, context: dict[str, Any] | None) -> torch.Tensor:
        return self.core.parallel(hidden)


_FACTORIES: dict[str, Any] = {
    "moe": _MoEWrapper,
    "latentmoe": _LatentMoEWrapper,
    "engram": _EngramWrapper,
    "hypernetwork": lambda hidden, spec: _HyperNetwork(
        hidden, rank=int((spec.config or {}).get("rank", 4))
    ),
    "looped": lambda hidden, spec: _LoopAdapter(
        hidden, loops=int((spec.config or {}).get("loops", 2))
    ),
    "cross_attention": _CrossAttentionWrapper,
    "concept": _ConceptWrapper,
    "diffusion": _DiffusionWrapper,
    "jepa": _JEPAWrapper,
    "liquid": _LiquidWrapper,
    "recurrent": _RecurrentWrapper,
}


def build_sidecars(
    bus,
    architecture: ArchitectureSpec,
    config: ModelConfig,
) -> list[GatedSidecar]:
    """Instantiate every module in the manifest and attach it to the bus."""

    built: list[GatedSidecar] = []
    for spec in architecture.modules:
        if spec.kind not in _FACTORIES:
            raise KeyError(f"no factory for sidecar kind {spec.kind!r}")
        layers = spec.layers_for(config.num_hidden_layers)
        module = _FACTORIES[spec.kind](config.hidden_size, spec)
        if isinstance(module, nn.Module):
            _init_internals(module, spec.name)
        wrapper = GatedSidecar(spec.name, module, config.hidden_size, layers)
        bus.register(wrapper)
        if spec.gate == "open":
            wrapper.open_()
        built.append(wrapper)
    bus.architecture = architecture.name
    return built


__all__ = ["build_sidecars"]
