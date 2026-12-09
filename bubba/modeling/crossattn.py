"""Encoder-decoder bridge: cross-attention readout into the decoder.

The bridge reads a source memory tensor and returns its delta to the residual
stream through the same gated contract as every other family. The bus gate holds
it closed, so the closed graph is a bit-exact no-op.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .layers import Linear


class CrossAttentionBridge(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int = 8) -> None:
        super().__init__()
        if hidden_size % num_heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.query_proj = Linear(hidden_size, hidden_size)
        self.key_proj = Linear(hidden_size, hidden_size)
        self.value_proj = Linear(hidden_size, hidden_size)
        self.out_proj = Linear(hidden_size, hidden_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        source_memory: torch.Tensor,
        source_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if hidden_states.dim() != 3 or source_memory.dim() != 3:
            raise ValueError("hidden_states and source_memory must both be 3-D")
        if hidden_states.shape[0] != source_memory.shape[0]:
            raise ValueError("batch sizes must match")
        batch, seq, _ = hidden_states.shape
        memory_length = source_memory.shape[1]
        query = self.query_proj(hidden_states).view(batch, seq, self.num_heads, self.head_dim)
        key = self.key_proj(source_memory).view(batch, memory_length, self.num_heads, self.head_dim)
        value = self.value_proj(source_memory).view(
            batch, memory_length, self.num_heads, self.head_dim
        )
        causal = source_memory is hidden_states
        attention_mask = None
        if source_mask is not None:
            if source_mask.shape != (batch, memory_length):
                raise ValueError("source_mask must match (batch, source length)")
            attention_mask = source_mask.bool()[:, None, None, :]
        attended = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            attn_mask=attention_mask,
            is_causal=causal,
        )
        attended = attended.transpose(1, 2).reshape(batch, seq, self.hidden_size)
        return self.out_proj(attended)
