"""A small bidirectional source encoder for the encoder-decoder family.

The decoder stays causal and reads the encoder output through the existing
``cross_attention`` sidecars. The source encoder is a separate stack so source
padding and bidirectional context cannot leak into the decoder's causal mask.
"""

from __future__ import annotations

import torch
from torch import nn

from .attention import BubbaAttention
from .layers import RMSNorm, RotaryEmbedding, SwiGLU


class SourceEncoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        intermediate_size: int,
        rotary: RotaryEmbedding,
        eps: float,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(hidden_size, eps)
        self.self_attn = BubbaAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            rotary=rotary,
            attention_dropout=0.0,
        )
        self.post_attention_layernorm = RMSNorm(hidden_size, eps)
        self.mlp = SwiGLU(hidden_size, intermediate_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states),
            attention_mask=attention_mask,
            position_ids=position_ids,
            mode="bidirectional",
        )
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class SourceEncoder(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        intermediate_size: int,
        rotary: RotaryEmbedding,
        num_layers: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                SourceEncoderLayer(
                    hidden_size,
                    num_attention_heads,
                    num_key_value_heads,
                    head_dim,
                    intermediate_size,
                    rotary,
                    eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = RMSNorm(hidden_size, eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask, position_ids)
        return self.norm(hidden_states)


def source_attention_mask(source_mask: torch.Tensor | None) -> torch.Tensor | None:
    """Turn a (batch, source) valid-token mask into an SDPA key mask."""

    if source_mask is None:
        return None
    if source_mask.dim() != 2:
        raise ValueError("source_mask must be (batch, source)")
    return source_mask.bool()[:, None, None, :]


__all__ = ["SourceEncoder", "SourceEncoderLayer", "source_attention_mask"]
