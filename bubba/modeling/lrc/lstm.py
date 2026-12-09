"""Standard LSTM in the recurrent slot. The interpretable lower-bound control.

The gates come from the input only, so the cell update is an affine recurrence
``c_t = f_t * c_{t-1} + i_t * g_t``. That makes the kernel exactly chunkable
(FS-17): ``chunked`` uses :func:`affine_scan` and matches ``parallel`` to
float32 rounding. The loop stays as the reference.
"""

from __future__ import annotations

import torch
from torch import nn

from .base import LinearRecurrentCore, affine_scan


class LSTMCore(LinearRecurrentCore):
    name = "lstm"
    chunkable = True

    def __init__(self, hidden_size: int, num_heads: int = 4) -> None:
        super().__init__(hidden_size, num_heads)
        self.gates = nn.Linear(hidden_size, 4 * hidden_size, bias=True)

    def initial_state(self, batch, device, dtype):
        zeros = torch.zeros(batch, self.hidden_size, device=device, dtype=dtype)
        return (zeros.clone(), zeros.clone())

    def step(self, state, x):
        hidden, cell = state
        gates = self.gates(x)
        input_gate, forget_gate, candidate, output_gate = gates.chunk(4, dim=-1)
        input_gate = torch.sigmoid(input_gate)
        forget_gate = torch.sigmoid(forget_gate)
        candidate = torch.tanh(candidate)
        output_gate = torch.sigmoid(output_gate)
        cell = forget_gate * cell + input_gate * candidate
        hidden = output_gate * torch.tanh(cell)
        return (hidden, cell), hidden

    def chunked(self, x: torch.Tensor, chunk_size: int = 64) -> torch.Tensor:
        """Exact fast path: prefix scan over each chunk, state carried across."""

        if x.dim() != 3:
            raise ValueError("x must be (batch, seq, hidden)")
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        batch, length, _ = x.shape
        cell = self.initial_state(batch, x.device, x.dtype)[1]
        outputs: list[torch.Tensor] = []
        for start in range(0, length, chunk_size):
            block = x[:, start : start + chunk_size, :]
            input_gate, forget_gate, candidate, output_gate = self.gates(block).chunk(4, dim=-1)
            input_gate = torch.sigmoid(input_gate)
            forget_gate = torch.sigmoid(forget_gate)
            candidate = torch.tanh(candidate)
            output_gate = torch.sigmoid(output_gate)
            prefix_gate, prefix_write = affine_scan(forget_gate, input_gate * candidate)
            cells = prefix_gate * cell.unsqueeze(1) + prefix_write
            outputs.append(output_gate * torch.tanh(cells))
            cell = cells[:, -1]
        if not outputs:
            return x.new_zeros((batch, 0, self.hidden_size))
        return torch.cat(outputs, dim=1)

    def state_shapes(self, batch):
        return {"hidden": (batch, self.hidden_size), "cell": (batch, self.hidden_size)}
