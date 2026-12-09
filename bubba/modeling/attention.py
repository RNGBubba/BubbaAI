"""Grouped-query causal attention with exact long-context paths.

Attention kernels, in order of use:

* PyTorch SDPA with its flash backend where available, or the memory-efficient
  backend otherwise. Both are exact versus the math reference (up to floating
  point tolerance) and both are bounded in memory.
* ``varlen_attention``: an exact per-segment loop for packed documents. It is
  the one path that never lets attention cross a document boundary and has no
  sequence-length cap, so it works at 256K with document-aligned shards.
* ``sparse_window_attention``: a sliding window plus global tokens, computed in
  query chunks so no ``seq x seq`` score matrix is ever materialised.

We deliberately do not depend on a separately compiled flash-attention wheel that
may not exist for this Python/OS. When a kernel is unavailable it is reported,
not silently replaced.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .layers import Linear, RotaryEmbedding, causal_with_past_mask, repeat_kv
from .ring import ring_attention

VALID_MODES = frozenset({"causal", "bidirectional", "sparse", "ring"})


def _sdpa_backend_available() -> bool:
    return hasattr(F, "scaled_dot_product_attention")


def varlen_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    segment_ids: torch.Tensor,
) -> torch.Tensor:
    """Exact causal attention per contiguous segment: (B,H,S,D) inputs."""

    if not _sdpa_backend_available():
        raise RuntimeError("torch.nn.functional.scaled_dot_product_attention is missing")
    if segment_ids.dim() != 2 or segment_ids.shape[0] != query.shape[0]:
        raise ValueError("segment_ids must be (batch, seq)")
    if segment_ids.shape[1] != query.shape[2]:
        raise ValueError("segment_ids length must match the query length")
    batch, _, seq, _ = query.shape
    out = torch.zeros_like(query)
    for index in range(batch):
        ids = segment_ids[index]
        start = 0
        for position in range(1, seq + 1):
            if position == seq or bool(ids[position] != ids[start]):
                end = position
                if end > start:
                    out[index : index + 1, :, start:end] = F.scaled_dot_product_attention(
                        query[index : index + 1, :, start:end],
                        key[index : index + 1, :, start:end],
                        value[index : index + 1, :, start:end],
                        is_causal=True,
                    )
                start = end
    return out


def sliding_window_mask(
    seq_len: int,
    window: int,
    global_indices: torch.Tensor | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """A bool ``(S,S)`` mask: each query sees the last ``window`` keys plus globals."""

    if window <= 0:
        raise ValueError("window must be positive")
    device = device or torch.device("cpu")
    rows = torch.arange(seq_len, device=device)
    distance = rows[:, None] - rows[None, :]
    allow = (distance >= 0) & (distance < window)
    if global_indices is not None:
        if global_indices.dtype != torch.long:
            raise ValueError("global_indices must be a long tensor")
        allow[:, global_indices.to(device)] = True
    return allow


def sparse_window_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    window: int,
    global_indices: torch.Tensor | None = None,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Sliding-window plus global attention in query chunks (no S x S scores)."""

    seq = query.shape[2]
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    out = torch.zeros_like(query)
    for start in range(0, seq, chunk_size):
        end = min(seq, start + chunk_size)
        key_start = max(0, start - window + 1)
        chunk_key = key[:, :, key_start:end]
        chunk_value = value[:, :, key_start:end]
        if global_indices is not None and global_indices.numel():
            chunk_key = torch.cat((key[:, :, global_indices], chunk_key), dim=2)
            chunk_value = torch.cat((value[:, :, global_indices], chunk_value), dim=2)
        rows = torch.arange(start, end, device=query.device)
        columns = torch.arange(key_start, end, device=query.device)
        mask = columns[None, :] <= rows[:, None]
        if global_indices is not None and global_indices.numel():
            leading = torch.ones(
                end - start, global_indices.numel(), device=query.device, dtype=torch.bool
            )
            mask = torch.cat((leading, mask), dim=1)
        out[:, :, start:end] = F.scaled_dot_product_attention(
            query[:, :, start:end],
            chunk_key,
            chunk_value,
            attn_mask=mask[None, None, :, :],
        )
    return out


class BubbaAttention(nn.Module):
    """Grouped-query attention. ``num_key_value_groups`` = query heads / KV heads."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        rotary: RotaryEmbedding,
        layer_idx: int = 0,
        attention_dropout: float = 0.0,
        window: int = 4096,
        global_tokens: int = 64,
    ) -> None:
        super().__init__()
        if num_attention_heads % num_key_value_heads:
            raise ValueError("query heads must be a multiple of KV heads")
        self.hidden_size = int(hidden_size)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.num_key_value_groups = self.num_attention_heads // self.num_key_value_heads
        self.head_dim = int(head_dim)
        self.layer_idx = int(layer_idx)
        self.attention_dropout = float(attention_dropout)
        self.window = int(window)
        self.global_tokens = int(global_tokens)
        self.rotary = rotary
        self.q_proj = Linear(hidden_size, self.num_attention_heads * head_dim)
        self.k_proj = Linear(hidden_size, self.num_key_value_heads * head_dim)
        self.v_proj = Linear(hidden_size, self.num_key_value_heads * head_dim)
        self.o_proj = Linear(self.num_attention_heads * head_dim, hidden_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        segment_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        mode: str = "causal",
        cache=None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        if mode not in VALID_MODES:
            raise ValueError(f"unknown attention mode {mode!r}")
        batch, seq, _ = hidden_states.shape
        query = self.q_proj(hidden_states).view(batch, seq, self.num_attention_heads, self.head_dim)
        key = self.k_proj(hidden_states).view(batch, seq, self.num_key_value_heads, self.head_dim)
        value = self.v_proj(hidden_states).view(batch, seq, self.num_key_value_heads, self.head_dim)
        query, key = self.rotary(query, key, position_ids)
        past_length = 0
        if cache is not None:
            past_length = cache.length
            if use_cache:
                cache.append(self.layer_idx, key, value)
                key, value = cache.read(self.layer_idx)
                key = key.view(1, key.shape[1], self.num_key_value_heads, self.head_dim)
                value = value.view(1, value.shape[1], self.num_key_value_heads, self.head_dim)
                batch = 1
        key = repeat_kv(key, self.num_key_value_groups)
        value = repeat_kv(value, self.num_key_value_groups)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        dropout = self.attention_dropout if self.training else 0.0
        if mode == "ring":
            if past_length:
                raise ValueError(
                    "ring attention with a KV cache is not implemented; use causal mode"
                )
            out = ring_attention(query, key, value)
        elif mode == "sparse":
            if past_length:
                raise ValueError(
                    "sparse attention with a KV cache is not implemented; use causal mode"
                )
            if seq > 4096:
                global_indices = None
                if self.global_tokens > 0 and past_length + seq > self.window:
                    count = min(self.global_tokens, past_length + seq)
                    global_indices = torch.arange(count, device=query.device)
                out = sparse_window_attention(
                    query, key, value, window=self.window, global_indices=global_indices
                )
            else:
                mask = sliding_window_mask(seq, self.window, device=query.device)
                out = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        elif segment_ids is not None:
            if past_length:
                raise ValueError("segment-aware attention cannot be combined with a KV cache")
            out = varlen_attention(query, key, value, segment_ids)
        elif attention_mask is not None:
            out = F.scaled_dot_product_attention(
                query, key, value, attn_mask=attention_mask, dropout_p=dropout
            )
        elif mode == "bidirectional":
            out = F.scaled_dot_product_attention(
                query, key, value, is_causal=False, dropout_p=dropout
            )
        elif past_length:
            mask = causal_with_past_mask(seq, key.shape[2], past_length, query.device)
            out = F.scaled_dot_product_attention(
                query, key, value, attn_mask=mask, dropout_p=dropout
            )
        else:
            out = F.scaled_dot_product_attention(
                query, key, value, is_causal=True, dropout_p=dropout
            )
        if out.shape[2] != seq:
            raise RuntimeError("attention returned an unexpected sequence length")
        out = out.transpose(1, 2).contiguous().view(batch, seq, -1)
        return self.o_proj(out)
