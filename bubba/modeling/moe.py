"""Sparse mixture-of-experts MLP with top-k routing and a shared expert.

Reference implementation: every expert is evaluated for every token, which is
correct but not fast. Routing statistics are recorded on every forward, and the
training pass keeps a bounded history so the harness can reject expert collapse
instead of quietly accepting it (FS-06).

Two switches exist for training work and both default to the shipped behaviour:

* ``normalize_top_k`` divides the selected weights by their sum (Mixtral's
  ``norm_topk_prob``). Off by default, because the exported graph uses the raw
  softmax weights.
* ``aux_loss_coef`` scales the Switch-Transformer load-balancing loss. Off by
  default; the loss is still computable through :meth:`load_balance_loss`.

Neither switch changes a parameter shape, so the shipped checkpoints keep
loading (FS-08).
"""

from __future__ import annotations

from collections import deque

import torch
import torch.nn.functional as F
from torch import nn

from .layers import Linear, SwiGLU

# How many training forwards of routing history to keep per module.
USAGE_HISTORY = 256


class MoE(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int = 8,
        top_k: int = 2,
        shared_expert: bool = True,
        normalize_top_k: bool = False,
        aux_loss_coef: float = 0.0,
    ) -> None:
        super().__init__()
        if num_experts < 2:
            raise ValueError("num_experts must be >= 2")
        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be within the expert count")
        if aux_loss_coef < 0:
            raise ValueError("aux_loss_coef must be >= 0")
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.normalize_top_k = bool(normalize_top_k)
        self.aux_loss_coef = float(aux_loss_coef)
        self.router = Linear(hidden_size, num_experts)
        self.experts = nn.ModuleList(
            [SwiGLU(hidden_size, intermediate_size) for _ in range(num_experts)]
        )
        self.shared_expert = SwiGLU(hidden_size, intermediate_size) if shared_expert else None
        self.last_usage: list[float] | None = None
        self.usage_history: deque[list[float]] = deque(maxlen=USAGE_HISTORY)
        self.last_aux_loss: torch.Tensor | None = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.dim() != 3:
            raise ValueError("MoE expects (batch, seq, hidden)")
        probabilities = F.softmax(self.router(hidden_states), dim=-1)
        top_probabilities, top_indices = torch.topk(probabilities, self.top_k, dim=-1)
        if self.normalize_top_k:
            # Mixtral's norm_topk_prob: the selected weights sum to one.
            top_probabilities = top_probabilities / top_probabilities.sum(
                dim=-1, keepdim=True
            ).clamp_min(torch.finfo(top_probabilities.dtype).tiny)
        output = torch.zeros_like(hidden_states)
        for expert_index, expert in enumerate(self.experts):
            weights = (
                top_probabilities * (top_indices == expert_index).to(top_probabilities.dtype)
            ).sum(dim=-1, keepdim=True)
            if not bool(torch.any(weights)):
                continue
            output = output + expert(hidden_states) * weights
        if self.shared_expert is not None:
            output = output + self.shared_expert(hidden_states)
        counts = torch.bincount(top_indices.reshape(-1), minlength=self.num_experts)
        usage = counts.float() / counts.sum().clamp_min(1)
        self.last_usage = [float(value) for value in usage.detach().cpu()]
        self.last_aux_loss = self.load_balance_loss(probabilities, top_indices)
        if self.training:
            # Training-only history: a collapse must be visible across steps,
            # not only in the last forward (FS-06).
            self.usage_history.append(list(self.last_usage))
        return output

    def load_balance_loss(
        self, probabilities: torch.Tensor, top_indices: torch.Tensor
    ) -> torch.Tensor:
        """The Switch-Transformer / Mixtral auxiliary loss for one router.

        ``num_experts * sum(f_i * P_i)`` where ``f_i`` is the fraction of tokens
        routed to expert ``i`` and ``P_i`` the mean router probability. Returns a
        scalar on the same device and dtype as ``probabilities``.
        """

        flat_indices = top_indices.reshape(-1)
        tokens = flat_indices.numel()
        counts = torch.bincount(flat_indices, minlength=self.num_experts).to(probabilities.dtype)
        fraction = counts / max(1, tokens)
        mean_probability = probabilities.reshape(-1, self.num_experts).mean(dim=0)
        return self.num_experts * torch.sum(fraction * mean_probability)

    def usage_report(self) -> dict[str, object]:
        """Routing health for the harness: the last usage, its spread, and history."""

        if self.last_usage is None:
            return {
                "last_usage": None,
                "max_share": None,
                "min_share": None,
                "steps": 0,
                "aux_loss": None,
            }
        return {
            "last_usage": list(self.last_usage),
            "max_share": max(self.last_usage),
            "min_share": min(self.last_usage),
            "steps": len(self.usage_history),
            "aux_loss": None if self.last_aux_loss is None else float(self.last_aux_loss),
        }

    def collapsed(self, limit: float = 0.4) -> bool:
        """True when any expert receives more than ``limit`` of routed tokens."""

        if self.last_usage is None:
            return False
        return max(self.last_usage) > limit
