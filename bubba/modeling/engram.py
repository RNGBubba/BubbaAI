"""Engram: hashed n-gram lookup tables, added to the residual stream.

The table is a trained parameter, not a retrieval database: it never writes into
the tied input/output embedding. The hash is arithmetic (no Python ``hash``), so
a bucket is identical across processes and restarts. This module returns the
family's delta; the bus gate is the one place that decides whether it applies.
"""

from __future__ import annotations

import torch
from torch import nn

from .layers import Linear


class Engram(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        table_size: int = 1 << 16,
        ngram: int = 3,
    ) -> None:
        super().__init__()
        if ngram < 1:
            raise ValueError("ngram must be >= 1")
        # 65,536 rows is the default: at hidden 1536 that is ~100M parameters.
        # The old 1 << 20 default was 1.61B parameters for one sidecar (FS-18);
        # a manifest that wants the large table must ask for it explicitly.
        self.hidden_size = int(hidden_size)
        self.table_size = int(table_size)
        self.ngram = int(ngram)
        self.table = nn.Embedding(table_size, hidden_size)
        self.out_proj = Linear(hidden_size, hidden_size)

    def buckets(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.dim() != 2:
            raise ValueError("input_ids must be (batch, seq)")
        ids = input_ids.to(torch.int64) % 65521
        batch, seq = ids.shape
        hashed = torch.zeros_like(ids)
        for offset in range(self.ngram):
            if offset == 0:
                shifted = ids
            else:
                # Keep the shifted result exactly ``seq`` long even when the
                # sequence is shorter than the n-gram order.
                pad = min(offset, seq)
                shifted = torch.cat(
                    (
                        torch.zeros(batch, pad, dtype=ids.dtype, device=ids.device),
                        ids[:, : seq - pad],
                    ),
                    dim=1,
                )
            hashed = (hashed * 1_000_003 + shifted) % self.table_size
        return hashed

    def forward(self, input_ids: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[:2] != input_ids.shape:
            raise ValueError("input_ids and hidden_states must share (batch, seq)")
        rows = self.table(self.buckets(input_ids))
        return self.out_proj(rows)
