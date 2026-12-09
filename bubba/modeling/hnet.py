"""H-Net style byte front end: byte convolution, boundary prediction, pooling.

Optional and an alternative to BPE, never a second tokenizer in the default
path. The adapter projects chunk embeddings into the hidden stream; it never
writes into the tied embedding matrix.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .layers import Linear


class HNetFrontend(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        byte_embedding: int = 64,
        kernel_size: int = 4,
        max_chunk: int = 16,
        causal: bool = True,
    ) -> None:
        super().__init__()
        if hidden_size <= 0 or byte_embedding <= 0 or max_chunk <= 0:
            raise ValueError("sizes must be positive")
        self.hidden_size = int(hidden_size)
        self.max_chunk = int(max_chunk)
        self.causal = bool(causal)
        self.kernel_size = int(kernel_size)
        self.byte_embedding = nn.Embedding(256, byte_embedding)
        self.conv = nn.Conv1d(byte_embedding, byte_embedding, kernel_size, padding=0)
        self.boundary = nn.Linear(byte_embedding, 1)
        self.adapter = Linear(byte_embedding, hidden_size)

    def forward(self, byte_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        if byte_ids.dim() != 2:
            raise ValueError("byte_ids must be (batch, bytes)")
        if byte_ids.shape[1] == 0:
            # An empty byte string is a valid input: no chunks, no crash (FS-22).
            batch = byte_ids.shape[0]
            dtype = self.byte_embedding.weight.dtype
            return {
                "chunk_embeddings": torch.zeros(
                    batch, 0, self.hidden_size, device=byte_ids.device, dtype=dtype
                ),
                "chunk_mask": torch.zeros(batch, 0, device=byte_ids.device, dtype=torch.bool),
                "boundary_logits": torch.zeros(batch, 0, device=byte_ids.device, dtype=dtype),
                "spans": [[] for _ in range(batch)],
            }
        if int(byte_ids.max()) > 255 or int(byte_ids.min()) < 0:
            raise ValueError("byte ids must be in [0, 255]")
        embedded = self.byte_embedding(byte_ids)
        if self.causal:
            embedded = F.pad(embedded.transpose(1, 2), (self.kernel_size - 1, 0))
        else:
            # Keep the output length equal to the input length so a boundary
            # index is a byte index in both modes (FS-22). Without this pad the
            # non-causal path was one byte short and indexed past the end.
            embedded = F.pad(
                embedded.transpose(1, 2),
                ((self.kernel_size - 1) // 2, self.kernel_size // 2),
            )
        convolved = self.conv(embedded).transpose(1, 2)
        convolved = F.gelu(convolved)
        boundary_logits = self.boundary(convolved).squeeze(-1)
        probabilities = torch.sigmoid(boundary_logits)
        per_batch_chunks: list[torch.Tensor] = []
        all_spans: list[list[tuple[int, int]]] = []
        for batch_index in range(byte_ids.shape[0]):
            start = 0
            sequence = byte_ids.shape[1]
            chunks: list[torch.Tensor] = []
            spans: list[tuple[int, int]] = []
            row = probabilities[batch_index]
            while start < sequence:
                end = min(sequence, start + self.max_chunk)
                # One tensor scan per window instead of a Python loop per
                # byte (FS-22). Causal: a boundary at p ends the chunk at
                # p + 1; non-causal: it ends the chunk at p. The scan stops
                # before the sequence end, which is the old ``candidate ==
                # sequence`` break.
                if self.causal:
                    lo, hi = start, end
                else:
                    lo, hi = start + 1, min(end + 1, sequence)
                hits = torch.nonzero(row[lo:hi] > 0.5, as_tuple=False)
                if hits.numel():
                    first = int(hits[0, 0].item()) + lo
                    end = max(first + 1, start + 1) if self.causal else max(first, start + 1)
                chunks.append(convolved[batch_index, start:end].mean(dim=0))
                spans.append((start, end))
                start = end
            if not chunks:
                raise ValueError("byte input produced no chunks")
            per_batch_chunks.append(torch.stack(chunks))
            all_spans.append(spans)
        if not per_batch_chunks:
            raise ValueError("byte input produced no chunks")
        max_chunks = max(chunks.shape[0] for chunks in per_batch_chunks)
        padded = torch.zeros(
            len(per_batch_chunks),
            max_chunks,
            per_batch_chunks[0].shape[1],
            device=convolved.device,
            dtype=convolved.dtype,
        )
        chunk_mask = torch.zeros(
            len(per_batch_chunks), max_chunks, device=convolved.device, dtype=torch.bool
        )
        for index, chunks in enumerate(per_batch_chunks):
            padded[index, : chunks.shape[0]] = chunks
            chunk_mask[index, : chunks.shape[0]] = True
        chunk_embeddings = self.adapter(padded)
        return {
            "chunk_embeddings": chunk_embeddings,
            "chunk_mask": chunk_mask,
            "boundary_logits": boundary_logits,
            "spans": all_spans,
        }
