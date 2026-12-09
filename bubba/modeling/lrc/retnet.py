"""RetNet-style retention with a fixed exponential decay (reference)."""

from __future__ import annotations

import torch
from torch import nn

from .base import LinearRecurrentCore


class RetNetCore(LinearRecurrentCore):
    name = "retnet"

    def __init__(self, hidden_size: int, num_heads: int = 4, decay: float = 0.9) -> None:
        super().__init__(hidden_size, num_heads)
        if not 0.0 < decay < 1.0:
            raise ValueError("decay must be in (0, 1)")
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.decay = float(decay)

    def initial_state(self, batch, device, dtype):
        return torch.zeros(
            batch, self.num_heads, self.head_dim, self.head_dim, device=device, dtype=dtype
        )

    def step(self, state, x):
        batch = x.shape[0]
        query = self.q_proj(x).view(batch, self.num_heads, self.head_dim)
        key = self.k_proj(x).view(batch, self.num_heads, self.head_dim)
        value = self.v_proj(x).view(batch, self.num_heads, self.head_dim)
        state = self.decay * state + torch.einsum("bhd,bhe->bhde", key, value)
        read = torch.einsum("bhd,bhde->bhe", query, state)
        return state, self.out_proj(read.reshape(batch, self.hidden_size))

    def state_shapes(self, batch):
        return {"state": (batch, self.num_heads, self.head_dim, self.head_dim)}
