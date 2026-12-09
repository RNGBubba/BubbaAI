"""Liquid continuous-time filter over the hidden state (streaming sessions).

Carries a private state and projects a readout delta. Reference Euler
integration; it is a filter, not a new backbone. The bus gate holds it closed.
"""

from __future__ import annotations

import torch
from torch import nn

from .layers import Linear


class LiquidFilter(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.input_proj = Linear(hidden_size, hidden_size)
        self.recurrent_proj = Linear(hidden_size, hidden_size)
        self.time_proj = Linear(hidden_size, 1)
        self.out_proj = Linear(hidden_size, hidden_size)

    def initial_state(self, batch: int, device, dtype):
        return torch.zeros(batch, self.hidden_size, device=device, dtype=dtype)

    def step(self, state: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        delta = torch.sigmoid(self.time_proj(x))
        derivative = -state + torch.tanh(self.input_proj(x) + self.recurrent_proj(state))
        state = state + delta * derivative
        return state, state

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.dim() != 3:
            raise ValueError("hidden_states must be (batch, seq, hidden)")
        state = self.initial_state(
            hidden_states.shape[0], hidden_states.device, hidden_states.dtype
        )
        outputs = []
        for position in range(hidden_states.shape[1]):
            state, readout = self.step(state, hidden_states[:, position, :])
            outputs.append(readout)
        sequence = torch.stack(outputs, dim=1)
        return self.out_proj(sequence)
