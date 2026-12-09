"""Logit lens: project selected layer states through the final norm and tied head."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .hooks import ActivationCapture, decoder_layers, final_norm, output_head

# The lens materialises one float32 (positions x vocab) tensor per layer. At the
# 262,144-token context and a 65,536-token vocabulary that is 68.7 GB for the
# whole sequence, so the readout is bounded and projected in chunks instead.
DEFAULT_MAX_LOGITS_BYTES = 512 * 1024 * 1024
# One capture is also bounded as a whole: eight 512 MiB readouts would still be
# 4 GiB (JS-03). A viewer that reads layer by layer never needs that much.
DEFAULT_MAX_TOTAL_LOGITS_BYTES = 2 * 1024 * 1024 * 1024
DEFAULT_CHUNK_POSITIONS = 256

# Called once per layer, after that layer's top-k is computed, in layer order.
LensProgress = Callable[[int, "LensLayer"], None]


class LensCapacityError(ValueError):
    """The requested readout would materialise more logits than the cap allows."""


def _logits_bytes(positions: int, vocab: int) -> int:
    return int(positions) * int(vocab) * 4


def _guard(positions: int, vocab: int, cap: int, what: str) -> None:
    need = _logits_bytes(positions, vocab)
    if need > cap:
        raise LensCapacityError(
            f"{what} would materialise {need / 2**20:.1f} MiB of float32 logits "
            f"({positions} positions x {vocab} vocabulary); the cap is "
            f"{cap / 2**20:.1f} MiB. Capture fewer positions or layers, or raise "
            "max_logits_bytes."
        )


def _project(
    norm: nn.Module,
    head: torch.Tensor,
    state: torch.Tensor,
    chunk_positions: int,
) -> torch.Tensor:
    """Apply the final norm and the tied head in bounded position chunks."""

    pieces: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, state.shape[1], chunk_positions):
            piece = state[:, start : start + chunk_positions, :]
            pieces.append(F.linear(norm(piece).float(), head.float()))
    return torch.cat(pieces, dim=1)


def _final_logits(
    model: nn.Module,
    capture: ActivationCapture,
    norm: nn.Module,
    head: torch.Tensor,
    *,
    chunk_positions: int,
    max_logits_bytes: int,
) -> torch.Tensor:
    """Final logits at the captured positions, without a full-sequence readout.

    When the last decoder layer was captured, its state is the input to the
    final norm, so the readout is exact and needs no second forward pass. Only
    when the last layer is missing does this fall back to a forward pass, and
    that path is guarded by the same byte cap.
    """

    vocab = int(head.shape[0])
    positions = len(capture.positions)
    _guard(positions, vocab, max_logits_bytes, "the final readout")
    layers = decoder_layers(model)
    last = max(capture.states)
    device = next(model.parameters()).device
    if last == len(layers) - 1:
        return _project(norm, head, capture.states[last].to(device), chunk_positions)
    sequence = int(capture.input_ids.shape[1])
    _guard(
        sequence,
        vocab,
        max_logits_bytes,
        "a full-sequence forward for the final readout (the last layer was not captured)",
    )
    return _logits(model, capture.input_ids)[:, list(capture.positions), :]


def _resolve_norm(model: nn.Module) -> nn.Module:
    return final_norm(model)


def _resolve_head(model: nn.Module) -> torch.Tensor:
    return output_head(model)


def _logits(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    device = next(model.parameters()).device
    out = model(input_ids=input_ids.to(device))
    logits = getattr(out, "logits", out)
    if not torch.is_tensor(logits):
        raise TypeError("model output does not contain logits")
    return logits


@dataclass
class LensLayer:
    layer: int
    top1: list[int]
    topk: list[list[int]]
    top1_text: list[str | None]
    kl_to_final: list[float]
    entropy: list[float]
    confidence: list[float]
    positions: list[int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "top1": list(self.top1),
            "topk": [list(row) for row in self.topk],
            "top1_text": list(self.top1_text),
            "kl_to_final": list(self.kl_to_final),
            "entropy": list(self.entropy),
            "confidence": list(self.confidence),
            "positions": list(self.positions),
        }


@dataclass
class LensReport:
    layers: dict[int, LensLayer] = field(default_factory=dict)
    final_top1: list[int] = field(default_factory=list)
    final_top1_text: list[str | None] = field(default_factory=list)
    positions: list[int] = field(default_factory=list)
    input_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "layers": {str(layer): value.to_dict() for layer, value in self.layers.items()},
            "final_top1": list(self.final_top1),
            "final_top1_text": list(self.final_top1_text),
            "positions": list(self.positions),
            "input_sha256": self.input_sha256,
        }

    def stability(self) -> float:
        """Fraction of layer positions whose top-1 token matches the final top-1."""

        total = 0
        matches = 0
        for layer in self.layers.values():
            for index, token in enumerate(layer.top1):
                total += 1
                if index < len(self.final_top1) and token == self.final_top1[index]:
                    matches += 1
        return matches / total if total else 0.0


def logit_lens(
    model: nn.Module,
    capture: ActivationCapture,
    *,
    tokenizer: Any | None = None,
    top_k: int = 5,
    chunk_positions: int = DEFAULT_CHUNK_POSITIONS,
    max_logits_bytes: int = DEFAULT_MAX_LOGITS_BYTES,
    max_total_logits_bytes: int = DEFAULT_MAX_TOTAL_LOGITS_BYTES,
    progress: LensProgress | None = None,
) -> LensReport:
    """Read the next-token distribution from every captured layer.

    The lens is read-only: it normalises the captured state, applies the tied
    output embedding, and compares the result to the model's final distribution.
    No logits are fed back into the model and no weights are changed.

    ``progress`` is optional and off by default, so a training run or an eval
    that calls the lens is unchanged. A viewer passes it to receive one layer at
    a time instead of waiting for the whole capture.
    """

    if top_k < 1:
        raise ValueError("top_k must be positive")
    if chunk_positions < 1:
        raise ValueError("chunk_positions must be positive")
    if max_logits_bytes < 1:
        raise ValueError("max_logits_bytes must be positive")
    if max_total_logits_bytes < 1:
        raise ValueError("max_total_logits_bytes must be positive")
    if not capture.states:
        raise ValueError("capture contains no layer states")
    norm = _resolve_norm(model)
    head = _resolve_head(model)
    device = next(model.parameters()).device
    _guard(
        len(capture.positions) * len(capture.states),
        int(head.shape[0]),
        int(max_total_logits_bytes),
        "the whole lens readout (positions x layers)",
    )
    final_logits = _final_logits(
        model,
        capture,
        norm,
        head,
        chunk_positions=int(chunk_positions),
        max_logits_bytes=int(max_logits_bytes),
    )
    final_probs = F.softmax(final_logits.float(), dim=-1)
    final_top1 = final_probs.argmax(dim=-1).reshape(-1).tolist()
    final_text = _decode(tokenizer, final_top1)
    report = LensReport(
        final_top1=[int(token) for token in final_top1],
        final_top1_text=final_text,
        positions=list(capture.positions),
        input_sha256=capture.input_sha256,
    )
    for layer, state in sorted(capture.states.items()):
        _guard(
            len(capture.positions),
            int(head.shape[0]),
            int(max_logits_bytes),
            f"the layer-{layer} readout",
        )
        logits = _project(norm, head, state.to(device), int(chunk_positions))
        with torch.no_grad():
            probs = F.softmax(logits, dim=-1)
            log_probs = F.log_softmax(logits, dim=-1)
            kl = F.kl_div(log_probs, final_probs, reduction="none").sum(dim=-1)
            entropy = -(probs * log_probs).sum(dim=-1)
            confidence, topk = probs.topk(min(int(top_k), probs.shape[-1]), dim=-1)
        top1 = topk[..., 0]
        report.layers[layer] = LensLayer(
            layer=layer,
            top1=[int(token) for token in top1.reshape(-1).tolist()],
            topk=[row.tolist() for row in topk.reshape(-1, topk.shape[-1])],
            top1_text=_decode(tokenizer, top1.reshape(-1).tolist()),
            kl_to_final=[float(value) for value in kl.reshape(-1).tolist()],
            entropy=[float(value) for value in entropy.reshape(-1).tolist()],
            confidence=[float(value) for value in confidence[..., 0].reshape(-1).tolist()],
            positions=list(capture.positions),
        )
        if progress is not None:
            progress(layer, report.layers[layer])
    return report


def _decode(tokenizer: Any | None, token_ids: Sequence[int]) -> list[str | None]:
    if tokenizer is None:
        return [None for _ in token_ids]
    decoded = []
    for token in token_ids:
        try:
            decoded.append(tokenizer.decode([int(token)]))
        except Exception:  # noqa: BLE001 - a lens readout must not fail on a tokenizer quirk
            decoded.append(None)
    return decoded


def aggregate_stability(reports: Sequence[LensReport]) -> dict[str, float]:
    """Aggregate the per-prompt stability of several lens runs.

    A single prompt's stability is a weak signal; the eval report uses the mean,
    the minimum and the maximum across prompts and seeds so a lucky prompt
    cannot carry the Gate 7 line on its own.
    """

    values = [float(report.stability()) for report in reports]
    if not values:
        return {"runs": 0, "mean": 0.0, "min": 0.0, "max": 0.0}
    return {
        "runs": len(values),
        "mean": sum(values) / len(values),
        "min": min(values),
        "max": max(values),
    }


__all__ = [
    "DEFAULT_CHUNK_POSITIONS",
    "DEFAULT_MAX_LOGITS_BYTES",
    "DEFAULT_MAX_TOTAL_LOGITS_BYTES",
    "LensCapacityError",
    "LensLayer",
    "LensProgress",
    "LensReport",
    "aggregate_stability",
    "logit_lens",
]
