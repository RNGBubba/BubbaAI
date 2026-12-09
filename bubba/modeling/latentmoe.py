"""LatentMoE: a capacity adapter that routes in a compressed latent space.

Sequential to MoE, not a parallel second bank: first prove a normal expert bank,
then test whether 1536 -> 384 latent routing improves accuracy per FLOP. This
module returns the family's delta; the bus gate holds it closed until promoted.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .layers import Linear, SwiGLU


class LatentMoE(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        latent_size: int = 384,
        num_experts: int = 16,
        top_k: int = 2,
        intermediate: int | None = None,
    ) -> None:
        super().__init__()
        if hidden_size <= 0 or latent_size <= 0:
            raise ValueError("hidden and latent sizes must be positive")
        if num_experts < 2 or not 1 <= top_k <= num_experts:
            raise ValueError("invalid expert configuration")
        self.hidden_size = int(hidden_size)
        self.latent_size = int(latent_size)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        expert_width = intermediate or latent_size * 2
        self.down_proj = Linear(hidden_size, latent_size)
        self.router = Linear(latent_size, num_experts)
        self.experts = nn.ModuleList(
            [SwiGLU(latent_size, expert_width) for _ in range(num_experts)]
        )
        self.up_proj = Linear(latent_size, hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        latent = self.down_proj(hidden_states)
        probabilities = F.softmax(self.router(latent), dim=-1)
        top_probabilities, top_indices = torch.topk(probabilities, self.top_k, dim=-1)
        routed = torch.zeros_like(latent)
        for expert_index, expert in enumerate(self.experts):
            weights = (
                top_probabilities * (top_indices == expert_index).to(top_probabilities.dtype)
            ).sum(dim=-1, keepdim=True)
            if not bool(torch.any(weights)):
                continue
            routed = routed + expert(latent) * weights
        return self.up_proj(routed)
