"""RWKV-7-style vector-gated delta rule (reference implementation).

    S_t = diag(w_t) S_{t-1} + k_t v_t^T
    y_t = q_t^T S_t

Per-channel decay is learned from the input. Pure PyTorch, no fused kernel.
"""

from __future__ import annotations

import torch
from torch import nn

from .base import LinearRecurrentCore


class RWKV7Core(LinearRecurrentCore):
    name = "rwkv7"

    def __init__(self, hidden_size: int, num_heads: int = 4) -> None:
        super().__init__(hidden_size, num_heads)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.decay_proj = nn.Linear(hidden_size, self.num_heads, bias=True)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def initial_state(self, batch, device, dtype):
        return torch.zeros(
            batch, self.num_heads, self.head_dim, self.head_dim, device=device, dtype=dtype
        )

    def step(self, state, x):
        batch = x.shape[0]
        query = self.q_proj(x).view(batch, self.num_heads, self.head_dim)
        key = self.k_proj(x).view(batch, self.num_heads, self.head_dim)
        value = self.v_proj(x).view(batch, self.num_heads, self.head_dim)
        decay = torch.sigmoid(self.decay_proj(x)).unsqueeze(-1).unsqueeze(-1)
        state = decay * state + torch.einsum("bhd,bhe->bhde", key, value)
        read = torch.einsum("bhd,bhde->bhe", query, state)
        return state, self.out_proj(read.reshape(batch, self.hidden_size))

    def state_shapes(self, batch):
        return {"state": (batch, self.num_heads, self.head_dim, self.head_dim)}
