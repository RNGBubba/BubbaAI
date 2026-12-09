"""Opt-in activation interventions with a restore check and a matched control.

Nothing here runs unless called. A direction is added to one layer for the
duration of one forward pass; the hook is removed in ``finally`` and the
baseline is re-run to prove the model was restored. A behavioural change
without the matched random-direction control is only a correlation.

The result keeps a small summary of the logits, not three full
``(1, seq, vocab)`` tensors (JS-04). Every result carries a record with the
prompt hash, the direction hash and the seed, so a run can be replayed
(JS-12). ``steer_concept`` and ``patch_activation`` share the same hook
machinery (JS-10).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .hooks import _first_tensor, decoder_layers, input_device, model_revision

# Called before and after the patched forward pass, and after the restore check.
# It is optional and off by default, so a normal call is unchanged.
InterventionProgress = Callable[[str, dict[str, Any]], None]


def _normalise_position(position: int, length: int) -> int:
    index = int(position)
    if index < 0:
        index += length
    if not 0 <= index < length:
        raise ValueError(f"position {position} is outside a sequence of length {length}")
    return index


def _digest(tensor: torch.Tensor) -> str:
    array = tensor.detach().float().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def _logits(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    device = input_device(model)
    with torch.no_grad():
        out = model(input_ids=input_ids.to(device))
    logits = getattr(out, "logits", out)
    if not torch.is_tensor(logits) or logits.dim() != 3:
        raise TypeError("model output does not contain (batch, seq, vocab) logits")
    return logits


def _summary(
    baseline: torch.Tensor,
    intervened: torch.Tensor,
    restored: torch.Tensor,
    *,
    target_token: int,
    position: int,
    positions: Sequence[int],
) -> dict[str, Any]:
    before = baseline[0, position]
    after = intervened[0, position]
    after_restored = restored[0, position]
    delta = (after - before).detach()
    return {
        "positions": list(positions),
        "baseline_top1": int(before.argmax().item()),
        "intervened_top1": int(after.argmax().item()),
        "restored_top1": int(after_restored.argmax().item()),
        "target_delta": float(after[target_token] - before[target_token]),
        "delta_norm": float(delta.norm()),
        "delta_max_abs": float(delta.abs().max()),
        "changed": bool(not torch.equal(after, before)),
    }


def _record(
    model: nn.Module,
    input_ids: torch.Tensor,
    direction: torch.Tensor,
    *,
    kind: str,
    layer: int,
    positions: Sequence[int],
    scale: float,
    target_token: int,
    seed: int | None,
    control: bool = False,
) -> dict[str, Any]:
    config = getattr(model, "config", None)
    record: dict[str, Any] = {
        "kind": kind,
        "prompt_sha256": _digest(input_ids),
        "input_shape": list(input_ids.shape),
        "layer": int(layer),
        "positions": list(positions),
        "scale": float(scale),
        "target_token": int(target_token),
        "seed": seed,
        "direction_sha256": _digest(direction),
        "direction_norm": float(direction.detach().float().norm()),
        "direction_shape": list(direction.shape),
        "model_type": str(getattr(config, "model_type", None) or type(model).__name__),
        "model_revision": model_revision(model),
    }
    if control:
        # N-JS-01: a random control direction cannot be rebuilt from its seed at
        # bit equality, so the exact values travel with the record. A float32
        # round-trips through JSON exactly, so the saved hash still verifies.
        record["direction_values"] = [
            float(value) for value in direction.detach().float().reshape(-1).tolist()
        ]
    return record


@dataclass
class InterventionResult:
    layer: int
    positions: tuple[int, ...]
    scale: float
    target_token: int
    summary: dict[str, Any]
    restored: bool
    control: bool = False
    record: dict[str, Any] = field(default_factory=dict)
    kind: str = "steer"
    logits: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    @property
    def delta_norm(self) -> float:
        return float(self.summary["delta_norm"])

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "kind": self.kind,
            "layer": self.layer,
            "positions": list(self.positions),
            "scale": self.scale,
            "target_token": self.target_token,
            "restored": self.restored,
            "control": self.control,
            "record": dict(self.record),
        }
        payload.update(self.summary)
        return payload

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    def release(self) -> None:
        """Drop the optional logits copy, if one was kept."""

        self.logits = None


def _stage(
    progress: InterventionProgress | None,
    stage: str,
    logits: torch.Tensor,
    position: int,
    target_token: int,
    control: bool,
) -> None:
    """Report one stage of the intervention, when a caller asked for it."""

    if progress is None:
        return
    row = logits[0, position].detach()
    progress(
        stage,
        {
            "stage": stage,
            "top1": int(row.argmax().item()),
            "top1_logit": float(row.max().item()),
            "target_token": int(target_token),
            "target_logit": float(row[target_token].item()),
            "control": bool(control),
        },
    )


def _validate(model: nn.Module, input_ids: torch.Tensor, layer: int) -> list[nn.Module]:
    layers = decoder_layers(model)
    if not 0 <= int(layer) < len(layers):
        raise ValueError(f"layer {layer} is outside a model with {len(layers)} layers")
    if input_ids.dim() != 2:
        raise ValueError("input_ids must be (batch, seq)")
    if input_ids.shape[0] != 1:
        raise ValueError("the intervention supports batch size 1")
    return layers


def _start(layer_module: nn.Module, patch) -> Any:
    handle = layer_module.register_forward_hook(patch)
    return handle


def intervene(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    layer: int,
    direction: torch.Tensor,
    scale: float = 1.0,
    positions: Sequence[int] | int = -1,
    target_token: int | None = None,
    control: bool = False,
    seed: int | None = None,
    kind: str = "steer",
    keep_logits: bool = False,
    progress: InterventionProgress | None = None,
) -> InterventionResult:
    """Add ``scale * direction`` at one layer, then restore and verify.

    ``keep_logits`` is off by default: the result keeps a summary, not three
    full ``(1, seq, vocab)`` tensors. Ask for the copy only in a test.

    ``progress`` is optional and off by default. A viewer passes it to see the
    baseline top-1 before the steered pass, but this is one forward pass, not a
    layer loop, so the useful streaming is in ``logit_lens``.
    """

    layers = _validate(model, input_ids, layer)
    position_tuple = tuple(
        _normalise_position(position, input_ids.shape[1])
        for position in ([positions] if isinstance(positions, int) else positions)
    )
    if not position_tuple:
        raise ValueError("at least one position is required")
    if not torch.is_tensor(direction):
        raise TypeError("direction must be a torch tensor")
    if direction.dim() not in (1, 2, 3):
        raise ValueError("direction must be (hidden,) or broadcastable to (1, seq, hidden)")
    position = position_tuple[-1]
    baseline = _logits(model, input_ids)
    if target_token is None:
        target_token = int(baseline[0, position].argmax().item())
    if not 0 <= int(target_token) < baseline.shape[-1]:
        raise ValueError(f"target token {target_token} is outside the vocabulary")
    _stage(progress, "baseline", baseline, int(position), int(target_token), bool(control))

    def hook(_module, _inputs, output):
        tensor = _first_tensor(output)
        if tensor is None:
            return output
        patched = tensor.clone()
        vector = direction.to(device=patched.device, dtype=patched.dtype)
        if vector.dim() > 3:
            raise ValueError("direction must be (hidden,), (1, hidden) or (1, seq, hidden)")
        if vector.dim() >= 2 and vector.shape[0] != 1:
            raise ValueError("direction must have a leading singleton dimension")
        for position in position_tuple:
            if vector.dim() == 1:
                selected = vector
            elif vector.dim() == 2:
                selected = vector[0]
            elif vector.shape[1] == 1:
                selected = vector[0, 0]
            elif vector.shape[1] == input_ids.shape[1]:
                selected = vector[0, position]
            else:
                raise ValueError(
                    "a 3-D direction must have a sequence length of 1 or the input length"
                )
            if selected.numel() != patched.shape[-1]:
                raise ValueError(
                    "direction must contain one value per hidden unit "
                    f"({selected.numel()} != {patched.shape[-1]})"
                )
            patched[:, position, :] = patched[:, position, :] + float(scale) * selected
        if isinstance(output, tuple):
            return (patched, *output[1:])
        return patched

    handle = _start(layers[int(layer)], hook)
    try:
        intervened = _logits(model, input_ids)
    finally:
        handle.remove()
    _stage(progress, "steered", intervened, int(position), int(target_token), bool(control))
    restored_logits = _logits(model, input_ids)
    _stage(progress, "restored", restored_logits, int(position), int(target_token), bool(control))
    summary = _summary(
        baseline,
        intervened,
        restored_logits,
        target_token=int(target_token),
        position=position,
        positions=position_tuple,
    )
    record = _record(
        model,
        input_ids,
        direction,
        kind=kind,
        layer=int(layer),
        positions=position_tuple,
        scale=float(scale),
        target_token=int(target_token),
        seed=seed,
        control=bool(control),
    )
    kept = (
        (baseline.detach(), intervened.detach(), restored_logits.detach()) if keep_logits else None
    )
    return InterventionResult(
        layer=int(layer),
        positions=position_tuple,
        scale=float(scale),
        target_token=int(target_token),
        summary=summary,
        # A numerical restore check, not a bitwise one (JS-08): the re-run can
        # differ by a rounding step on some devices without a real change.
        restored=bool(torch.allclose(baseline, restored_logits, atol=1e-5, rtol=0.0)),
        control=bool(control),
        record=record,
        kind=kind,
        logits=kept,
    )


def steer_concept(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    layer: int,
    concept_vector: torch.Tensor,
    scale: float = 1.0,
    positions: Sequence[int] | int = -1,
    target_token: int | None = None,
) -> InterventionResult:
    """Add a concept direction at one layer. Same machinery as ``intervene``."""

    return intervene(
        model,
        input_ids,
        layer=layer,
        direction=concept_vector,
        scale=scale,
        positions=positions,
        target_token=target_token,
        kind="steer",
    )


def patch_activation(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    layer: int,
    position: int,
    source_hidden: torch.Tensor,
    target_token: int | None = None,
    keep_logits: bool = False,
) -> InterventionResult:
    """Replace one layer's hidden state at one position with ``source_hidden``.

    This is activation patching: the direction is the difference between the
    source state and the state the model would produce, so the result is the
    same shape as a steering run.
    """

    if not torch.is_tensor(source_hidden) or source_hidden.dim() != 1:
        raise ValueError("source_hidden must be a 1-D tensor of hidden states")
    layers = _validate(model, input_ids, layer)
    index = _normalise_position(position, input_ids.shape[1])
    captured: dict[str, torch.Tensor] = {}

    def observe(_module, _inputs, output):
        tensor = _first_tensor(output)
        if tensor is not None:
            captured["hidden"] = tensor.detach()[:, index, :].clone()

    handle = _start(layers[int(layer)], observe)
    try:
        _logits(model, input_ids)
    finally:
        handle.remove()
    if "hidden" not in captured:
        raise RuntimeError("no hidden state was captured for the patch")
    original = captured["hidden"]
    if source_hidden.numel() != original.shape[-1]:
        raise ValueError(
            f"source_hidden has {source_hidden.numel()} values; the layer has {original.shape[-1]}"
        )
    delta = (source_hidden.detach().to(original.device, original.dtype) - original[0]).reshape(
        1, -1
    )
    return intervene(
        model,
        input_ids,
        layer=layer,
        direction=delta,
        scale=1.0,
        positions=index,
        target_token=target_token,
        kind="patch",
        keep_logits=keep_logits,
    )


def control_effect(
    steered: InterventionResult, control: InterventionResult
) -> dict[str, float | bool | None]:
    """Compare a steered run with its matched random-direction control (JS-11)."""

    if not control.control:
        raise ValueError("the second result is not a control run")
    steered_delta = float(steered.summary["delta_norm"])
    control_delta = float(control.summary["delta_norm"])
    return {
        "steered_delta": steered_delta,
        "control_delta": control_delta,
        "excess": steered_delta - control_delta,
        "ratio": (steered_delta / control_delta) if control_delta > 0 else None,
        "matched": True,
    }


def random_direction_control(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    layer: int,
    reference_direction: torch.Tensor,
    scale: float = 1.0,
    positions: Sequence[int] | int = -1,
    target_token: int | None = None,
    seed: int = 3407,
    progress: InterventionProgress | None = None,
) -> InterventionResult:
    """Run the same intervention with a random direction of matched norm."""

    if reference_direction.numel() == 0:
        raise ValueError("reference_direction must not be empty")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    random = torch.randn(
        reference_direction.reshape(-1).shape, generator=generator, dtype=torch.float32
    ).reshape(reference_direction.shape)
    # Both norms are taken on the CPU: the reference direction usually lives on
    # the GPU (it comes from a Jacobian row), and mixing the two devices throws.
    reference_norm = reference_direction.detach().to(device="cpu", dtype=torch.float32).norm()
    random_norm = random.norm()
    if random_norm > 0:
        random = random * (reference_norm / random_norm)
    return intervene(
        model,
        input_ids,
        layer=layer,
        direction=random,
        scale=scale,
        positions=positions,
        target_token=target_token,
        control=True,
        seed=int(seed),
        kind="control",
        progress=progress,
    )


def recorded_direction(record: dict[str, Any]) -> torch.Tensor:
    """Rebuild the direction a control record saved (N-JS-01).

    Only a control run stores ``direction_values``: its random vector cannot be
    rebuilt from the seed at bit equality, and ``reproduce`` checks the hash.
    """

    values = record.get("direction_values")
    if not values:
        raise ValueError(
            "this record carries no direction_values; pass the direction explicitly "
            "(only a control run stores its own direction)"
        )
    shape = tuple(int(size) for size in record.get("direction_shape") or (len(values),))
    return torch.tensor(values, dtype=torch.float32).reshape(shape)


def reproduce(
    model: nn.Module,
    input_ids: torch.Tensor,
    direction: torch.Tensor | None,
    record: dict[str, Any],
) -> InterventionResult:
    """Re-run a saved intervention record and check the inputs match it.

    ``direction`` may be ``None`` for a record that saved its own direction, which
    is what a control run does. The control flag and the seed come back from the
    record, so a replayed control is still a control (N-JS-01).
    """

    if direction is None:
        direction = recorded_direction(record)
    if _digest(direction) != record.get("direction_sha256"):
        raise ValueError("direction does not match the recorded direction_sha256")
    if _digest(input_ids) != record.get("prompt_sha256"):
        raise ValueError("input_ids do not match the recorded prompt_sha256")
    kind = str(record.get("kind", "steer"))
    return intervene(
        model,
        input_ids,
        layer=int(record["layer"]),
        direction=direction,
        scale=float(record["scale"]),
        positions=record["positions"],
        target_token=int(record["target_token"]),
        control=kind == "control",
        seed=record.get("seed"),
        kind=kind,
    )


__all__ = [
    "InterventionProgress",
    "InterventionResult",
    "control_effect",
    "intervene",
    "patch_activation",
    "random_direction_control",
    "recorded_direction",
    "reproduce",
    "steer_concept",
]
