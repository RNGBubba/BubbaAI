"""Gated DeltaNet-style recurrent lead candidate (reference implementation).

A per-head matrix state with a scalar gate and a normalised key/value write:

    S_t = g_t * S_{t-1} + beta_t * (k_t v_t^T) / sqrt(d)
    y_t = q_t^T S_t

This is the reference math, not the fused delta-rule kernel. The test suite
compares ``step`` against ``parallel`` and checks that future tokens cannot
change earlier outputs.

The update is affine in the state and the gate is a per-head scalar, so the
kernel is exactly chunkable (FS-17): ``chunked`` builds the key/value writes for
a chunk, runs :func:`affine_scan`, and reads every position from the prefix
state. ``parallel`` stays the reference.
"""

from __future__ import annotations

import torch
from torch import nn

from .base import LinearRecurrentCore, affine_scan


class GatedDeltaNetCore(LinearRecurrentCore):
    name = "gdn"
    chunkable = True

    def __init__(self, hidden_size: int, num_heads: int = 4) -> None:
        super().__init__(hidden_size, num_heads)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.gate_proj = nn.Linear(hidden_size, self.num_heads, bias=True)
        self.beta_proj = nn.Linear(hidden_size, self.num_heads, bias=True)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def initial_state(self, batch, device, dtype):
        return torch.zeros(
            batch, self.num_heads, self.head_dim, self.head_dim, device=device, dtype=dtype
        )

    def _split(self, x):
        batch = x.shape[0]
        return (
            self.q_proj(x).view(batch, self.num_heads, self.head_dim),
            self.k_proj(x).view(batch, self.num_heads, self.head_dim),
            self.v_proj(x).view(batch, self.num_heads, self.head_dim),
        )

    def step(self, state, x):
        query, key, value = self._split(x)
        gate = torch.sigmoid(self.gate_proj(x)).unsqueeze(-1).unsqueeze(-1)
        beta = torch.sigmoid(self.beta_proj(x)).unsqueeze(-1).unsqueeze(-1)
        write = torch.einsum("bhd,bhe->bhde", key, value) / (self.head_dim**0.5)
        state = gate * state + beta * write
        read = torch.einsum("bhd,bhde->bhe", query, state)
        return state, self.out_proj(read.reshape(x.shape[0], self.hidden_size))

    def parallel(self, x):
        return super().parallel(x)

    def chunked(self, x: torch.Tensor, chunk_size: int = 64) -> torch.Tensor:
        """Exact fast path: one prefix scan per chunk, state carried across."""

        if x.dim() != 3:
            raise ValueError("x must be (batch, seq, hidden)")
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        batch, length, _ = x.shape
        state = self.initial_state(batch, x.device, x.dtype)
        outputs: list[torch.Tensor] = []
        for start in range(0, length, chunk_size):
            block = x[:, start : start + chunk_size, :]
            tokens = block.shape[1]
            query = self.q_proj(block).view(batch, tokens, self.num_heads, self.head_dim)
            key = self.k_proj(block).view(batch, tokens, self.num_heads, self.head_dim)
            value = self.v_proj(block).view(batch, tokens, self.num_heads, self.head_dim)
            gate = torch.sigmoid(self.gate_proj(block)).view(batch, tokens, self.num_heads, 1, 1)
            beta = torch.sigmoid(self.beta_proj(block)).view(batch, tokens, self.num_heads, 1, 1)
            write = torch.einsum("bthd,bthe->bthde", key, value) / (self.head_dim**0.5)
            prefix_gate, prefix_write = affine_scan(gate, beta * write)
            states = prefix_gate * state.unsqueeze(1) + prefix_write
            read = torch.einsum("bthd,bthde->bthe", query, states)
            outputs.append(self.out_proj(read.reshape(batch, tokens, self.hidden_size)))
            state = states[:, -1]
        if not outputs:
            return x.new_zeros((batch, 0, self.hidden_size))
        return torch.cat(outputs, dim=1)

    def state_shapes(self, batch):
        return {"state": (batch, self.num_heads, self.head_dim, self.head_dim)}
