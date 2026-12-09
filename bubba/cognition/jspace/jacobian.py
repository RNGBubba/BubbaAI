"""Directional Jacobian readout for one target token.

A full Jacobian over every vocabulary row and every hidden unit is expensive.
This module computes one exact autograd row: ``d target_logit / d h_layer`` at
one position. That is a directional readout, not a claim that the full Jacobian
has been measured, and the returned method label says so.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .hooks import _first_tensor, decoder_layers, input_device


def _normalise_position(position: int, length: int) -> int:
    index = int(position)
    if index < 0:
        index += length
    if not 0 <= index < length:
        raise ValueError(f"position {position} is outside a sequence of length {length}")
    return index


@dataclass
class JacobianRow:
    layer: int
    position: int
    target_token: int
    target_logit: float
    gradient: torch.Tensor
    method: str = "autograd-exact-row"

    def to_dict(self) -> dict[str, Any]:
        values, indices = self.gradient.abs().topk(min(8, self.gradient.numel()))
        return {
            "layer": self.layer,
            "position": self.position,
            "target_token": self.target_token,
            "target_logit": self.target_logit,
            "gradient_shape": list(self.gradient.shape),
            "gradient_norm": float(self.gradient.norm()),
            "top_dimensions": [
                {"index": int(index), "value": float(value)}
                for index, value in zip(indices.tolist(), values.tolist(), strict=False)
            ],
            "method": self.method,
        }


def jacobian_row(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    layer: int,
    target_token: int,
    position: int = -1,
) -> JacobianRow:
    """Return one exact autograd row of the Jacobian at ``layer``.

    The forward pass is run with gradients enabled only for this measurement;
    no optimizer is created, no parameter is updated and no state is saved.
    """

    layers = decoder_layers(model)
    if not 0 <= int(layer) < len(layers):
        raise ValueError(f"layer {layer} is outside a model with {len(layers)} layers")
    if input_ids.dim() != 2:
        raise ValueError("input_ids must be (batch, seq)")
    position = _normalise_position(position, input_ids.shape[1])
    device = input_device(model)
    input_ids = input_ids.to(device)
    captured: dict[str, torch.Tensor] = {}

    def hook(_module, _inputs, output):
        tensor = _first_tensor(output)
        if tensor is not None and tensor.requires_grad:
            captured["hidden"] = tensor

    handle = layers[int(layer)].register_forward_hook(hook)
    try:
        # Gradients are needed here even when the caller is inside a
        # ``no_grad`` block, which is every normal inference path (JS-09).
        with torch.enable_grad():
            out = model(input_ids=input_ids)
            logits = getattr(out, "logits", out)
            if not torch.is_tensor(logits) or logits.dim() != 3:
                raise TypeError("model output does not contain (batch, seq, vocab) logits")
            if not 0 <= int(target_token) < logits.shape[-1]:
                raise ValueError(f"target token {target_token} is outside the vocabulary")
            if logits.shape[0] != 1:
                raise ValueError("the Jacobian readout supports batch size 1")
            target = logits[0, position, int(target_token)]
            hidden = captured.get("hidden")
            if hidden is None:
                raise RuntimeError("no grad-enabled hidden state was captured")
            (grad,) = torch.autograd.grad(target, hidden)
            if grad is None:
                raise RuntimeError("the target logit does not depend on the captured layer state")
            row = grad[0, position, :].detach()
            return JacobianRow(
                layer=int(layer),
                position=position,
                target_token=int(target_token),
                target_logit=float(target.detach()),
                gradient=row,
            )
    finally:
        handle.remove()


@dataclass
class JacobianMatrix:
    """Averaged directional readout, saved so a result can be re-read later.

    This is still not a full Jacobian: each row is one exact autograd row for one
    target token at one layer, averaged over prompts and seeds. The ``method``
    and ``approximation`` fields say that in the artifact itself.
    """

    layer: int
    target_token: int
    position: int
    rows: int
    matrix: torch.Tensor
    method: str = "autograd-exact-row-averaged"
    approximation: str = "mean of exact autograd rows for one target token; not a full Jacobian"
    prompt_sha256s: tuple[str, ...] = ()
    seeds: tuple[int, ...] = (0,)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "target_token": self.target_token,
            "position": self.position,
            "rows": self.rows,
            "shape": list(self.matrix.shape),
            "norm": float(self.matrix.norm()),
            "method": self.method,
            "approximation": self.approximation,
            "prompt_sha256s": list(self.prompt_sha256s),
            "seeds": list(self.seeds),
            "extra": dict(self.extra),
        }

    def save(self, path: str | Path | None = None) -> Path:
        """Write the matrix as ``.npz`` (numpy only, no new dependency)."""

        import numpy as np

        target = (
            Path(path)
            if path is not None
            else (Path("reports") / "jspace" / f"jacobian_L{self.layer}_T{self.target_token}.npz")
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            target,
            matrix=self.matrix.detach().cpu().numpy(),
            layer=np.asarray(self.layer),
            target_token=np.asarray(self.target_token),
            position=np.asarray(self.position),
            rows=np.asarray(self.rows),
            method=np.asarray(self.method),
            approximation=np.asarray(self.approximation),
            prompt_sha256s=np.asarray(list(self.prompt_sha256s), dtype=str),
            seeds=np.asarray(list(self.seeds), dtype=np.int64),
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> JacobianMatrix:
        import numpy as np

        with np.load(Path(path), allow_pickle=False) as data:
            return cls(
                layer=int(data["layer"]),
                target_token=int(data["target_token"]),
                position=int(data["position"]),
                rows=int(data["rows"]),
                matrix=torch.from_numpy(data["matrix"]),
                method=str(data["method"]),
                approximation=str(data["approximation"]),
                prompt_sha256s=tuple(str(value) for value in data["prompt_sha256s"]),
                seeds=tuple(int(value) for value in data["seeds"]),
            )


def _input_sha256(input_ids: torch.Tensor) -> str:
    return hashlib.sha256(input_ids.detach().cpu().numpy().tobytes()).hexdigest()


def jacobian_average(
    model: nn.Module,
    prompts: Sequence[torch.Tensor],
    *,
    layer: int,
    target_token: int,
    position: int = -1,
    seeds: Sequence[int] = (0,),
) -> JacobianMatrix:
    """Average the exact Jacobian row across prompts and seeds.

    The readout is deterministic, so repeated seeds give the same row; the seed
    list is recorded anyway so a later stochastic approximation can be compared
    against this baseline without changing the artifact format.
    """

    if not prompts:
        raise ValueError("at least one prompt is required")
    if not seeds:
        raise ValueError("at least one seed is required")
    rows: list[torch.Tensor] = []
    hashes: list[str] = []
    resolved_position = int(position)
    for input_ids in prompts:
        hashes.append(_input_sha256(input_ids))
        for _seed in seeds:
            row = jacobian_row(
                model,
                input_ids,
                layer=layer,
                target_token=target_token,
                position=position,
            )
            resolved_position = row.position
            rows.append(row.gradient.detach().float())
    matrix = torch.stack(rows).mean(dim=0)
    return JacobianMatrix(
        layer=int(layer),
        target_token=int(target_token),
        position=resolved_position,
        rows=len(rows),
        matrix=matrix,
        prompt_sha256s=tuple(hashes),
        seeds=tuple(int(seed) for seed in seeds),
    )


__all__ = ["JacobianMatrix", "JacobianRow", "jacobian_average", "jacobian_row"]
