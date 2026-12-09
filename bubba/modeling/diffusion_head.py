"""Masked-diffusion refiner over an autoregressive draft.

An output head, not a replacement for causal generation: it refines draft tokens
for a fixed number of steps. It is off by default and remains research-only
until it wins pass@1 at equal tokens.

At inference the release wrapper passes an all-ones mask and the current hidden
states, so no draft is needed and the draft path is not exercised (FS-11). A
caller that supplies a partial mask gets the draft path. Logits come from the
tied vocabulary when one is passed, and from the module's own ``lm_head``
otherwise; both paths are exercised by the tests.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .layers import Linear


class DiffusionRefiner(nn.Module):
    def __init__(self, hidden_size: int, vocab_size: int, steps: int = 4) -> None:
        super().__init__()
        if steps < 1:
            raise ValueError("steps must be >= 1")
        self.steps = int(steps)
        self.proj = Linear(hidden_size, hidden_size)
        self.lm_head = Linear(hidden_size, vocab_size)
        self.mask_embedding = nn.Parameter(torch.zeros(hidden_size))

    def forward(
        self,
        draft_embeddings: torch.Tensor,
        hidden_states: torch.Tensor,
        mask: torch.Tensor,
        vocabulary: torch.Tensor | None = None,
        return_logits: bool = True,
    ) -> dict[str, torch.Tensor]:
        """``mask`` is (batch, seq) bool; ``vocabulary`` is the tied embedding matrix.

        When ``vocabulary`` is ``None`` the module's own ``lm_head`` produces the
        logits, so the head is not dead weight for a caller without a tied matrix.
        """

        if draft_embeddings.shape != hidden_states.shape:
            raise ValueError("draft embeddings and hidden states must match")
        if mask.shape != hidden_states.shape[:2]:
            raise ValueError("mask must match (batch, seq)")
        state = torch.where(
            mask.unsqueeze(-1),
            self.mask_embedding.to(hidden_states.dtype),
            draft_embeddings,
        )
        state = state + hidden_states
        for _ in range(self.steps):
            state = state + F.gelu(self.proj(state))
        outputs = {"state": state}
        if return_logits:
            outputs["logits"] = (
                F.linear(state, vocabulary) if vocabulary is not None else self.lm_head(state)
            )
        return outputs
