"""JEPA auxiliary objective: predict one view's embedding from another.

The loss adds zero inference cost. SIGReg keeps representations from collapsing.
Everything here is training-only.

The target encoder is **frozen by default**: its parameters carry
``requires_grad=False`` and its forward runs under ``no_grad``. That is why the
2.75M JEPA weights in the shipped exports have never received a gradient step
and cannot learn as they stand (FS-10). A training run that wants a moving
target must pass ``train_target=True``; :attr:`target_encoder_trainable`
reports which mode a loaded model is in.
"""

from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn

from .layers import Linear


def sigreg(embeddings: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """A variance/covariance regulariser (non-collapse) for mean-centred views."""

    if embeddings.dim() != 2:
        raise ValueError("embeddings must be (batch, dim)")
    centred = embeddings - embeddings.mean(dim=0, keepdim=True)
    variance = centred.var(dim=0, unbiased=False)
    variance_loss = torch.clamp(eps - variance, min=0.0).mean()
    covariance = centred.T @ centred / max(1, embeddings.shape[0] - 1)
    off_diagonal = covariance - torch.diag_embed(torch.diagonal(covariance))
    covariance_loss = off_diagonal.pow(2).mean()
    return variance_loss + covariance_loss


class JEPAHead(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        projection_size: int = 256,
        train_target: bool = False,
    ) -> None:
        super().__init__()
        self.predictor = nn.Sequential(
            Linear(hidden_size, hidden_size),
            nn.GELU(),
            Linear(hidden_size, projection_size),
        )
        self.target = nn.Sequential(
            Linear(hidden_size, hidden_size),
            nn.GELU(),
            Linear(hidden_size, projection_size),
        )
        self.train_target = bool(train_target)
        for parameter in self.target.parameters():
            parameter.requires_grad_(self.train_target)

    @property
    def target_encoder_trainable(self) -> bool:
        """True only when the target encoder receives gradient updates."""

        return self.train_target

    def forward(
        self,
        view_one: torch.Tensor,
        view_two: torch.Tensor,
        sigreg_weight: float = 0.1,
    ) -> dict[str, torch.Tensor]:
        if view_one.shape != view_two.shape:
            raise ValueError("both views must have the same shape")
        predicted = self.predictor(view_one)
        context = nullcontext() if self.train_target else torch.no_grad()
        with context:
            target = self.target(view_two)
        loss = F.mse_loss(predicted, target)
        regulariser = sigreg(predicted)
        return {
            "loss": loss + sigreg_weight * regulariser,
            "mse": loss.detach(),
            "sigreg": regulariser.detach(),
        }
