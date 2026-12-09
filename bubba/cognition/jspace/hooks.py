"""Forward-hook activation capture for J-space.

Hooks are installed only for the duration of one forward pass and always
removed in ``finally``. Only selected layers and token positions are retained;
the full activation tensor of a 256K pass is never persisted by default.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

# Every path resolver in this package goes through these helpers, so a capture
# that works on a PEFT-wrapped model also finds the same norm and head for the
# lens. Adding a new wrapper means adding one path here, not three.
_LAYER_PATHS = (
    "model.layers",
    "layers",
    "model.model.layers",
    "base_model.model.layers",
    "base_model.model.model.layers",
)


def _get_path(model: nn.Module, path: str) -> Any:
    current: Any = model
    for part in path.split("."):
        if not part:
            continue
        current = getattr(current, part, None)
        if current is None:
            return None
    return current


def layer_prefix(model: nn.Module) -> str:
    """Return the dotted prefix that holds ``layers`` (``""`` for a bare model)."""

    for path in _LAYER_PATHS:
        current = _get_path(model, path)
        if isinstance(current, (nn.ModuleList, list, tuple)) and current:
            return path[: -len(".layers")]
    raise ValueError("could not find the decoder layer list on this model")


def decoder_layers(model: nn.Module) -> list[nn.Module]:
    """Find the transformer block list in a native or HF-wrapped Bubba model."""

    for path in _LAYER_PATHS:
        current = _get_path(model, path)
        if isinstance(current, (nn.ModuleList, list, tuple)) and current:
            return list(current)
    raise ValueError("could not find the decoder layer list on this model")


def _prefixes(prefix: str) -> list[str]:
    """The prefix and each shorter parent, so a PEFT wrapper still resolves."""

    parts = [part for part in prefix.split(".") if part]
    return [".".join(parts[:index]) for index in range(len(parts), -1, -1)]


def final_norm(model: nn.Module) -> nn.Module:
    """Find the final RMSNorm/LayerNorm that feeds the output head."""

    for prefix in _prefixes(layer_prefix(model)):
        for name in ("norm", "final_layernorm", "ln_f"):
            module = _get_path(model, f"{prefix}.{name}" if prefix else name)
            if isinstance(module, nn.Module):
                return module
    raise ValueError("could not find the final RMSNorm on this model")


def output_head(model: nn.Module) -> torch.Tensor:
    """Find the tied output embedding weight."""

    getter = getattr(model, "get_output_embeddings", None)
    if callable(getter):
        module = getter()
        weight = getattr(module, "weight", None)
        if torch.is_tensor(weight):
            return weight
    for prefix in _prefixes(layer_prefix(model)):
        for name in ("lm_head", "embed_tokens"):
            value = _get_path(model, f"{prefix}.{name}" if prefix else name)
            if torch.is_tensor(value):
                return value
            weight = getattr(value, "weight", None)
            if torch.is_tensor(weight):
                return weight
    raise ValueError("could not find the tied output embedding")


def _first_tensor(output: Any) -> torch.Tensor | None:
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            if torch.is_tensor(item):
                return item
    return None


def input_device(model: nn.Module) -> torch.device:
    """The device the model expects its inputs on.

    A sharded or offloaded model can keep parameters on the CPU while its
    inputs live elsewhere, so ``model.device`` wins when it exists (JS-21).
    """

    device = getattr(model, "device", None)
    if isinstance(device, torch.device):
        return device
    if isinstance(device, str):
        return torch.device(device)
    first = next(model.parameters(), None)
    if first is None:
        return torch.device("cpu")
    return first.device


def model_dtype(model: nn.Module) -> tuple[str, str]:
    """Return ``(compute dtype, parameter dtype)`` for an honest record (JS-07).

    A 4-bit load keeps ``uint8`` parameters and computes in bf16, so the raw
    parameter dtype is not the dtype the activations have.
    """

    raw: torch.dtype | None = None
    for parameter in model.parameters():
        if raw is None:
            raw = parameter.dtype
        if parameter.dtype.is_floating_point:
            return (
                str(parameter.dtype).replace("torch.", ""),
                str(raw).replace("torch.", ""),
            )
    if raw is None:
        return "unknown", "unknown"
    return str(raw).replace("torch.", ""), str(raw).replace("torch.", "")


def model_revision(model: nn.Module) -> str | None:
    """A revision that means something: a manifest hash or a local path hash.

    ``config._name_or_path`` is often a display name or an absolute path, not a
    revision (JS-17).
    """

    config = getattr(model, "config", None)
    source = getattr(config, "_name_or_path", None) or getattr(config, "name", None)
    if not source:
        return None
    path = Path(str(source))
    manifest = path / "manifest.json"
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            files = data.get("files") if isinstance(data, dict) else None
            digest = files.get("model.safetensors") if isinstance(files, dict) else None
            if isinstance(digest, str) and digest:
                return f"manifest:{digest[:16]}"
        except (OSError, json.JSONDecodeError):
            pass
    if path.exists():
        return "local:" + hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:16]
    return f"name:{source}"


def _normalise_positions(positions: Sequence[int] | int | None, length: int) -> tuple[int, ...]:
    if length <= 0:
        raise ValueError("the input has no token positions")
    if positions is None:
        return (length - 1,)
    if isinstance(positions, int):
        positions = [positions]
    result: list[int] = []
    for position in positions:
        index = int(position)
        if index < 0:
            index += length
        if not 0 <= index < length:
            raise ValueError(f"position {position} is outside a sequence of length {length}")
        if index not in result:
            result.append(index)
    if not result:
        raise ValueError("at least one position is required")
    return tuple(result)


@dataclass
class ActivationCapture:
    states: dict[int, torch.Tensor]
    layer_indices: tuple[int, ...]
    positions: tuple[int, ...]
    input_ids: torch.Tensor
    input_sha256: str
    model_type: str
    model_revision: str | None
    dtype: str
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_states: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "layer_indices": list(self.layer_indices),
            "positions": list(self.positions),
            "input_sha256": self.input_sha256,
            "model_type": self.model_type,
            "model_revision": self.model_revision,
            "dtype": self.dtype,
            "shapes": {str(layer): list(state.shape) for layer, state in self.states.items()},
            "extra": dict(self.extra),
        }
        if include_states:
            payload["states"] = {
                str(layer): state.detach().cpu().tolist() for layer, state in self.states.items()
            }
        return payload


class ActivationMonitor:
    """Capture selected layer states for one prompt without changing weights."""

    def __init__(self, model: nn.Module, max_layers: int = 8, max_positions: int = 64) -> None:
        if max_layers < 1:
            raise ValueError("max_layers must be positive")
        if max_positions < 1:
            raise ValueError("max_positions must be positive")
        self.model = model
        self.layers = decoder_layers(model)
        self.max_layers = int(max_layers)
        # One capture must not be able to hold gigabytes of states (JS-16).
        self.max_positions = int(max_positions)

    def default_layers(self) -> tuple[int, ...]:
        count = len(self.layers)
        if count <= self.max_layers:
            return tuple(range(count))
        # Evenly spaced layers, always including the first and last.
        indices = sorted(
            {
                round(index * (count - 1) / max(1, self.max_layers - 1))
                for index in range(self.max_layers)
            }
        )
        return tuple(int(index) for index in indices)

    def capture(
        self,
        input_ids: torch.Tensor,
        *,
        layers: Sequence[int] | None = None,
        positions: Sequence[int] | int | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> ActivationCapture:
        if input_ids.dim() != 2:
            raise ValueError("input_ids must be (batch, seq)")
        layer_indices = tuple(
            int(index) for index in (self.default_layers() if layers is None else layers)
        )
        for index in layer_indices:
            if not 0 <= index < len(self.layers):
                raise ValueError(f"layer {index} is outside a model with {len(self.layers)} layers")
        if not layer_indices:
            raise ValueError("at least one layer is required")
        if input_ids.shape[0] != 1:
            raise ValueError(
                "capture reads one sequence at a time; a padded batch has no "
                "single last position, so pass each sequence separately (JS-18)"
            )
        positions_tuple = _normalise_positions(positions, input_ids.shape[1])
        if len(positions_tuple) > self.max_positions:
            raise ValueError(
                f"asked for {len(positions_tuple)} positions; the cap is "
                f"{self.max_positions} (raise max_positions to capture more)"
            )
        device = input_device(self.model)
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device) if attention_mask is not None else None
        captured: dict[int, torch.Tensor] = {}
        handles = []
        was_training = bool(self.model.training)
        if was_training:
            # A capture must not depend on dropout or a batch-norm update (JS-08).
            self.model.eval()
        try:
            for index in layer_indices:

                def hook(_module, _inputs, output, index=index):
                    tensor = _first_tensor(output)
                    if tensor is not None:
                        captured[index] = tensor.detach()[:, positions_tuple, :].clone()

                handles.append(self.layers[index].register_forward_hook(hook))
            with torch.no_grad():
                kwargs = {"input_ids": input_ids}
                if attention_mask is not None:
                    kwargs["attention_mask"] = attention_mask
                self.model(**kwargs)
        finally:
            for handle in handles:
                handle.remove()
            if was_training:
                self.model.train()
        missing = sorted(set(layer_indices) - set(captured))
        if missing:
            raise RuntimeError(f"no activation was captured for layers {missing}")
        config = getattr(self.model, "config", None)
        model_type = str(
            getattr(config, "model_type", None)
            or getattr(config, "name", None)
            or type(self.model).__name__
        )
        compute_dtype, parameter_dtype = model_dtype(self.model)
        return ActivationCapture(
            states=captured,
            layer_indices=layer_indices,
            positions=positions_tuple,
            input_ids=input_ids.detach().cpu(),
            input_sha256=hashlib.sha256(input_ids.detach().cpu().numpy().tobytes()).hexdigest(),
            model_type=model_type,
            model_revision=model_revision(self.model),
            dtype=compute_dtype,
            extra={"parameter_dtype": parameter_dtype},
        )


__all__ = [
    "ActivationCapture",
    "ActivationMonitor",
    "decoder_layers",
    "final_norm",
    "input_device",
    "layer_prefix",
    "model_dtype",
    "model_revision",
    "output_head",
]
