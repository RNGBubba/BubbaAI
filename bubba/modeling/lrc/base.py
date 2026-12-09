"""The recurrent-slot interface: one contract, five interchangeable kernels.

Pure-PyTorch reference implementations come first. ``parallel`` is a loop over
time in every kernel: it is exact and auditable, and it is the reference the
fused kernels would be compared against later. Slow is acceptable; wrong is not.

Cost: one Python-level state update per token, so a 262,144-token pass means
262,144 kernel launches. A kernel whose state update is affine
``x_t = gate_t * x_{t-1} + write_t`` can use :func:`affine_scan` to compute the
whole chunk with ``log2(chunk)`` tensor operations and no division. Kernels that
opt in set ``chunkable = True`` and implement ``chunked``; the others keep the
loop and say why in their module docstring.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def affine_scan(gate: torch.Tensor, write: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Prefix scan for ``x_t = gate_t * x_{t-1} + write_t`` along ``dim=1``.

    Returns ``(prefix_gate, prefix_write)`` such that
    ``x_t = prefix_gate_t * x_in + prefix_write_t`` for the whole sequence.

    The scan is an inclusive Hillis-Steele composition of affine maps, so it
    uses no division and stays stable when every gate is small. ``gate`` and
    ``write`` must share their batch and time axes; the trailing axes broadcast
    (a per-head scalar gate against a per-head matrix write).
    """

    if gate.shape[0] != write.shape[0] or gate.shape[1] != write.shape[1]:
        raise ValueError("gate and write must share the batch and time axes")
    length = gate.shape[1]
    if length == 0:
        return gate, write
    prefix_gate = gate
    prefix_write = write
    step = 1
    while step < length:
        # Combine element t with element t-step: (a_t, b_t) after (a, b)
        # is (a_t * a, a_t * b + b_t).
        newer_gate = prefix_gate[:, step:]
        older_gate = prefix_gate[:, : length - step]
        older_write = prefix_write[:, : length - step]
        prefix_gate = torch.cat([prefix_gate[:, :step], newer_gate * older_gate], dim=1)
        prefix_write = torch.cat(
            [prefix_write[:, :step], newer_gate * older_write + prefix_write[:, step:]],
            dim=1,
        )
        step *= 2
    return prefix_gate, prefix_write


class LinearRecurrentCore(nn.Module):
    name: str = "base"
    #: True when ``chunked`` is implemented and exactly equals ``parallel``.
    chunkable: bool = False

    def __init__(self, hidden_size: int, num_heads: int = 4) -> None:
        super().__init__()
        if hidden_size <= 0 or num_heads <= 0:
            raise ValueError("hidden_size and num_heads must be positive")
        if hidden_size % num_heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_size // self.num_heads

    def initial_state(self, batch: int, device: torch.device, dtype: torch.dtype) -> Any:
        raise NotImplementedError

    def step(self, state: Any, x: torch.Tensor) -> tuple[Any, torch.Tensor]:
        raise NotImplementedError

    def parallel(self, x: torch.Tensor) -> torch.Tensor:
        """Run the kernel over a sequence with the exact same state updates."""

        if x.dim() != 3:
            raise ValueError("x must be (batch, seq, hidden)")
        state = self.initial_state(x.shape[0], x.device, x.dtype)
        outputs = []
        for position in range(x.shape[1]):
            state, y = self.step(state, x[:, position, :])
            outputs.append(y)
        return torch.stack(outputs, dim=1)

    def chunked(self, x: torch.Tensor, chunk_size: int = 64) -> torch.Tensor:
        """The exact fast path, when the kernel's state update is affine."""

        raise NotImplementedError(
            f"{self.name} has no chunked fast path: its state update is not an affine "
            "recurrence, so it needs a fused kernel. Use parallel() (the reference), "
            "which costs one Python step per token (FS-17)."
        )

    def parallel_fast(self, x: torch.Tensor, chunk_size: int = 64) -> torch.Tensor:
        """Use the fast path when it exists, and refuse loudly when it does not."""

        if self.chunkable:
            return self.chunked(x, chunk_size=chunk_size)
        return self.chunked(x, chunk_size=chunk_size)

    def state_shapes(self, batch: int) -> dict[str, tuple[int, ...]]:
        raise NotImplementedError
