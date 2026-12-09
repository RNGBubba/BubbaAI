"""Large Concept Model head: predict the next span's sentence embedding.

Training-only auxiliary objective. The head is discarded at inference, so it
cannot affect the release forward pass.
"""

from __future__ import annotations

import torch
from torch import nn

from .layers import Linear


class ConceptHead(nn.Module):
    def __init__(self, hidden_size: int, concept_dim: int = 1024) -> None:
        super().__init__()
        self.proj = Linear(hidden_size, hidden_size)
        self.head = Linear(hidden_size, concept_dim)
        self.activation = nn.GELU()

    def forward(
        self,
        hidden_states: torch.Tensor,
        span_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Mean-pool per span when ``span_ids`` is given, otherwise full-sequence mean."""

        if hidden_states.dim() != 3:
            raise ValueError("hidden_states must be (batch, seq, hidden)")
        if span_ids is None:
            # A causal running mean: position t may only see tokens <= t.
            steps = torch.arange(
                1,
                hidden_states.shape[1] + 1,
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )
            pooled = hidden_states.cumsum(dim=1) / steps.view(1, -1, 1)
        else:
            if span_ids.shape != hidden_states.shape[:2]:
                raise ValueError("span_ids must match (batch, seq)")
            pooled_rows = []
            for batch_index in range(hidden_states.shape[0]):
                row_spans = []
                for span in torch.unique(span_ids[batch_index]):
                    mask = span_ids[batch_index] == span
                    row_spans.append(hidden_states[batch_index][mask].mean(dim=0))
                pooled_rows.append(torch.stack(row_spans))
            pooled = torch.stack(pooled_rows)
        return self.head(self.activation(self.proj(pooled)))
