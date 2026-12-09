"""Model-layer primitives: RMSNorm, Linear, SwiGLU, RoPE and mask helpers."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class RMSNorm(nn.Module):
    """Root-mean-square normalization with no bias and an fp32 inner reduction."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = float(eps)
        self.hidden_size = int(hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        dtype = hidden_states.dtype
        x = hidden_states.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight.float() * x).to(dtype)

    def extra_repr(self) -> str:
        return f"{self.hidden_size}, eps={self.eps}"


class Linear(nn.Linear):
    """A bias-free linear projection (all Bubba cores use bias-free linears).

    It is a real ``nn.Linear`` so PEFT, bitsandbytes and Unsloth can replace it;
    the state dict still contains only ``weight`` and the math is unchanged.
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__(int(in_features), int(out_features), bias=False)


class SwiGLU(nn.Module):
    """``down(silu(gate(x)) * up(x))`` with three bias-free projections."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = Linear(hidden_size, intermediate_size)
        self.up_proj = Linear(hidden_size, intermediate_size)
        self.down_proj = Linear(intermediate_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the last dimension in half so RoPE pairs (i, i + d/2)."""

    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding:
    """Rotary position embeddings with a lazily grown cos/sin cache.

    Shared by every layer (``BubbaModel`` owns one instance) so the 256K cache
    is allocated once, not once per layer. The cache is fp32 and shared across
    dtypes; it is never part of ``state_dict``.
    """

    def __init__(
        self,
        head_dim: int,
        max_position_embeddings: int,
        theta: float = 1_000_000.0,
    ) -> None:
        if head_dim % 2:
            raise ValueError("head_dim must be even for RoPE")
        if max_position_embeddings <= 0:
            raise ValueError("max_position_embeddings must be positive")
        if theta <= 0:
            raise ValueError("theta must be positive")
        self.head_dim = int(head_dim)
        self.max_position_embeddings = int(max_position_embeddings)
        self.theta = float(theta)
        self._cache: dict[tuple[str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
        self._inv_freq: dict[str, torch.Tensor] = {}

    def _inv_freq_for(self, device: torch.device) -> torch.Tensor:
        key = str(device)
        cached = self._inv_freq.get(key)
        if cached is None:
            index = torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32)
            cached = 1.0 / (self.theta ** (index / float(self.head_dim)))
            self._inv_freq[key] = cached
        return cached

    def get(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.max_position_embeddings:
            from .errors import ContextLengthError

            raise ContextLengthError(
                f"sequence length {seq_len} exceeds max_position_embeddings "
                f"{self.max_position_embeddings}"
            )
        device = torch.device(device)
        key = (str(device), dtype)
        cached = self._cache.get(key)
        if cached is not None and cached[0].shape[0] >= seq_len:
            return cached[0][:seq_len], cached[1][:seq_len]
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        frequencies = torch.outer(positions, self._inv_freq_for(device))
        embeddings = torch.cat((frequencies, frequencies), dim=-1)
        cos = embeddings.cos().to(dtype)
        sin = embeddings.sin().to(dtype)
        self._cache[key] = (cos, sin)
        return cos, sin

    def __call__(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply RoPE in place-compatible form: query (B,S,Hq,D), key (B,S,Hkv,D)."""

        if position_ids is None:
            cos, sin = self.get(query.shape[1], query.device, query.dtype)
            cos = cos.unsqueeze(0).unsqueeze(2)
            sin = sin.unsqueeze(0).unsqueeze(2)
        else:
            if position_ids.shape != query.shape[:2]:
                raise ValueError("position_ids must have shape (batch, seq)")
            highest = int(position_ids.max().item()) + 1
            cos_all, sin_all = self.get(highest, query.device, query.dtype)
            cos = cos_all[position_ids].unsqueeze(2)
            sin = sin_all[position_ids].unsqueeze(2)
        return query * cos + rotate_half(query) * sin, key * cos + rotate_half(key) * sin


def repeat_kv(hidden_states: torch.Tensor, num_repeats: int) -> torch.Tensor:
    """Repeat grouped KV heads to every query head: (B,S,Hkv,D) -> (B,S,Hq,D)."""

    if num_repeats == 1:
        return hidden_states
    batch, seq, heads, dim = hidden_states.shape
    hidden_states = hidden_states[:, :, :, None, :].expand(batch, seq, heads, num_repeats, dim)
    return hidden_states.reshape(batch, seq, heads * num_repeats, dim)


def segment_mask(segment_ids: torch.Tensor) -> torch.Tensor:
    """A bool ``(B,1,S,S)`` mask: ``True`` only inside a segment and not forward.

    Used for packed documents at short and medium context. The exact per-segment
    loop in ``varlen_attention`` is the long-context path.
    """

    if segment_ids.dim() != 2:
        raise ValueError("segment_ids must be (batch, seq)")
    same = segment_ids[:, :, None] == segment_ids[:, None, :]
    causal = torch.ones(
        segment_ids.shape[1],
        segment_ids.shape[1],
        device=segment_ids.device,
        dtype=torch.bool,
    ).tril()
    return (same & causal)[:, None, :, :]


def prefix_mask(prefix_length: int, seq_length: int, device: torch.device) -> torch.Tensor:
    """A bool ``(1,1,S,S)`` mask for prefix-LM mode (bidirectional prefix)."""

    if not 0 <= prefix_length <= seq_length:
        raise ValueError("prefix_length must be within the sequence")
    causal = torch.ones(seq_length, seq_length, device=device, dtype=torch.bool).tril()
    prefix = torch.zeros(seq_length, seq_length, device=device, dtype=torch.bool)
    prefix[:prefix_length, :prefix_length] = True
    return (causal | prefix)[None, None, :, :]


def causal_with_past_mask(
    query_length: int,
    key_length: int,
    past_length: int,
    device: torch.device,
) -> torch.Tensor:
    """A bool mask for chunked prefill against an existing KV cache."""

    if past_length < 0 or key_length != past_length + query_length:
        raise ValueError("key_length must equal past_length + query_length")
    rows = torch.arange(query_length, device=device)
    columns = torch.arange(key_length, device=device)
    return (columns[None, :] <= (past_length + rows)[:, None])[None, None, :, :]
