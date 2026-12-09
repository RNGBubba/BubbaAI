"""Selective state-space recurrent candidate (Mamba-style reference).

    h_t = exp(-softplus(dt_t) * A) * h_{t-1} + dt_t * x_t
    y_t = C_t . h_t + D * x_t

One diagonal state per channel; ``A`` is a learned positive time constant. This
is the reference recurrence the fused selective-scan kernel would implement.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .base import LinearRecurrentCore


class Mamba3Core(LinearRecurrentCore):
    name = "mamba3"

    def __init__(self, hidden_size: int, num_heads: int = 4) -> None:
        super().__init__(hidden_size, num_heads)
        self.dt_proj = nn.Linear(hidden_size, hidden_size, bias=True)
        self.a_log = nn.Parameter(torch.zeros(hidden_size))
        self.c_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.d_scale = nn.Parameter(torch.ones(hidden_size))
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def initial_state(self, batch, device, dtype):
        return torch.zeros(batch, self.hidden_size, device=device, dtype=dtype)

    def step(self, state, x):
        dt = F.softplus(self.dt_proj(x))
        a = torch.exp(-dt * self.a_log.exp())
        state = a * state + dt * x
        read = self.c_proj(x) * state
        return state, self.out_proj(read + self.d_scale * x)

    def state_shapes(self, batch):
        return {"state": (batch, self.hidden_size)}
