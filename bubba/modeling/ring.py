"""Exact blockwise ("ring") causal attention for long sequences.

The classic ring-attention schedule streams key/value blocks around devices and
keeps an online softmax. This implementation is the same schedule on one device:
query chunks never materialise a ``seq x seq`` score matrix, and key blocks are
streamed with a running max, denominator and accumulator.

It is exact versus causal SDPA up to floating-point tolerance; it is not an
approximation. Multi-device communication is not implemented (there is one GPU
on the target machine), and that limitation is reported rather than hidden.
"""

from __future__ import annotations

import math

import torch


def ring_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Causal attention over (B, H, S, D) tensors in bounded memory.

    Every query chunk attends to all key blocks up to its end with an online
    softmax. Peak score memory is ``B * H * chunk_size * chunk_size``.
    """

    if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
        raise ValueError("query, key and value must be (batch, heads, seq, dim)")
    if query.shape[:3] != key.shape[:3] or key.shape != value.shape:
        raise ValueError("query/key/value must share batch, heads and sequence; key == value shape")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    batch, heads, seq, dim = query.shape
    if seq == 0:
        raise ValueError("sequence must not be empty")
    scale = 1.0 / math.sqrt(dim)
    out = torch.empty_like(query)
    query_f = query.float()
    key_f = key.float()
    value_f = value.float()
    for q_start in range(0, seq, chunk_size):
        q_end = min(seq, q_start + chunk_size)
        q_chunk = query_f[:, :, q_start:q_end]
        q_len = q_end - q_start
        running_max = torch.full(
            (batch, heads, q_len), float("-inf"), device=query.device, dtype=torch.float32
        )
        running_sum = torch.zeros_like(running_max)
        accumulator = torch.zeros(
            (batch, heads, q_len, dim), device=query.device, dtype=torch.float32
        )
        q_positions = torch.arange(q_start, q_end, device=query.device)
        for k_start in range(0, q_end, chunk_size):
            k_end = min(q_end, k_start + chunk_size)
            k_chunk = key_f[:, :, k_start:k_end]
            v_chunk = value_f[:, :, k_start:k_end]
            scores = torch.matmul(q_chunk, k_chunk.transpose(-1, -2)) * scale
            k_positions = torch.arange(k_start, k_end, device=query.device)
            mask = k_positions[None, :] <= q_positions[:, None]
            scores = scores.masked_fill(~mask, float("-inf"))
            block_max = scores.max(dim=-1).values
            new_max = torch.maximum(running_max, block_max)
            alpha = torch.where(
                torch.isfinite(running_max),
                torch.exp(running_max - new_max),
                torch.zeros_like(running_max),
            )
            shifted = scores - new_max.unsqueeze(-1)
            probabilities = torch.where(
                mask,
                torch.exp(shifted),
                torch.zeros_like(shifted),
            )
            running_sum = running_sum * alpha + probabilities.sum(dim=-1)
            accumulator = accumulator * alpha.unsqueeze(-1) + torch.matmul(probabilities, v_chunk)
            running_max = new_max
        denominator = running_sum.clamp_min(1e-30).unsqueeze(-1)
        out[:, :, q_start:q_end] = (accumulator / denominator).to(query.dtype)
    return out
