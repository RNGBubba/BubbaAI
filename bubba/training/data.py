"""Tokenized shards and deterministic causal-LM batches.

Shards are uint16 arrays (the vocabulary is at most 65,536) with a JSON sidecar
recording the tokenizer hash, token count, dtype and document count. A batch is a
random contiguous window; the training loop shifts logits and labels itself.

The release corpus pipeline (license audit, manifest, download) lives outside
this module. These shards make the training loop testable and resumable without
pretending a 60 GB corpus has been downloaded.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..util import atomic_write_text, now_iso, sha256_file, token_estimate

DTYPE = np.uint16


@dataclass(frozen=True)
class ShardInfo:
    path: Path
    count: int
    tokenizer_hash: str
    documents: int


def write_shard(
    tokens: Sequence[int],
    path: str | Path,
    *,
    tokenizer_hash: str,
    documents: int,
    extra: dict | None = None,
) -> ShardInfo:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(list(tokens), dtype=DTYPE)
    if array.size and int(array.max()) > 65535:
        raise ValueError("token id does not fit uint16")
    path.write_bytes(array.tobytes())
    info = {
        "path": path.name,
        "count": int(array.size),
        "dtype": "uint16",
        "tokenizer_hash": tokenizer_hash,
        "documents": int(documents),
        "created_at": now_iso(),
        "sha256": sha256_file(path),
    }
    if extra:
        info.update(extra)
    atomic_write_text(path.with_suffix(".json"), json.dumps(info, indent=2, sort_keys=True) + "\n")
    return ShardInfo(path, int(array.size), tokenizer_hash, int(documents))


def read_shard(path: str | Path) -> ShardInfo:
    path = Path(path)
    meta_path = path.with_suffix(".json")
    if not meta_path.exists():
        raise FileNotFoundError(f"missing shard metadata {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("dtype") != "uint16":
        raise ValueError(f"unsupported shard dtype {meta.get('dtype')!r}")
    if sha256_file(path) != meta.get("sha256"):
        raise ValueError(f"shard {path} does not match its recorded hash")
    return ShardInfo(path, int(meta["count"]), str(meta["tokenizer_hash"]), int(meta["documents"]))


def tokenize_documents(
    documents: Iterable[str],
    tokenizer,
    out_dir: str | Path,
    *,
    shard_tokens: int = 1_000_000,
    val_fraction: float = 0.05,
    seed: int = 0,
) -> dict[str, list[ShardInfo]]:
    """Tokenize documents into train/val uint16 shards, splitting by document."""

    if shard_tokens <= 0:
        raise ValueError("shard_tokens must be positive")
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0, 1)")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_hash = tokenizer.hash()
    eos = tokenizer.eos_id
    buffers = {"train": [], "val": []}
    document_counts = {"train": 0, "val": 0}
    shards: dict[str, list[ShardInfo]] = {"train": [], "val": []}
    shard_index = {"train": 0, "val": 0}

    def flush(split: str) -> None:
        if not buffers[split]:
            return
        path = out_dir / f"{split}-{shard_index[split]:05d}.bin"
        shards[split].append(
            write_shard(
                buffers[split],
                path,
                tokenizer_hash=tokenizer_hash,
                documents=document_counts[split],
                extra={"split": split, "seed": seed},
            )
        )
        buffers[split] = []
        document_counts[split] = 0
        shard_index[split] += 1

    for index, document in enumerate(documents):
        if not document or not document.strip():
            continue
        split = "val" if (index % 100) < int(val_fraction * 100) else "train"
        ids = tokenizer.encode(document, add_special_tokens=False)
        if not ids:
            continue
        buffers[split].extend(ids)
        buffers[split].append(eos)
        document_counts[split] += 1
        if len(buffers[split]) >= shard_tokens:
            flush(split)
    flush("train")
    flush("val")
    if not shards["train"]:
        raise ValueError("no training tokens were produced")
    return shards


class TokenizedCorpus:
    def __init__(self, shards: Sequence[ShardInfo], *, seq_len: int, seed: int = 0) -> None:
        if seq_len <= 1:
            raise ValueError("seq_len must be > 1")
        if not shards:
            raise ValueError("at least one shard is required")
        self.shards = list(shards)
        self.seq_len = int(seq_len)
        self.seed = int(seed)
        self.arrays = [np.memmap(shard.path, dtype=DTYPE, mode="r") for shard in self.shards]
        self.counts = np.array([len(array) for array in self.arrays], dtype=np.int64)
        if int(self.counts.sum()) <= self.seq_len:
            raise ValueError("corpus is shorter than one sequence")
        usable = np.maximum(0, self.counts - self.seq_len)
        if int(usable.sum()) <= 0:
            raise ValueError("no shard is long enough for one sequence")
        self._usable = usable
        self._probabilities = usable / usable.sum()

    @classmethod
    def from_dir(cls, directory: str | Path, split: str, *, seq_len: int, seed: int = 0):
        paths = sorted(Path(directory).glob(f"{split}-*.bin"))
        if not paths:
            raise FileNotFoundError(f"no {split} shards in {directory}")
        return cls([read_shard(path) for path in paths], seq_len=seq_len, seed=seed)

    @property
    def total_tokens(self) -> int:
        return int(self.counts.sum())

    def sample_batch(self, batch_size: int, step: int) -> torch.Tensor:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        rng = np.random.default_rng(self.seed + int(step))
        rows = []
        for _ in range(batch_size):
            shard_index = int(rng.choice(len(self.arrays), p=self._probabilities))
            maximum = int(self.counts[shard_index] - self.seq_len - 1)
            offset = int(rng.integers(0, maximum + 1))
            window = np.asarray(
                self.arrays[shard_index][offset : offset + self.seq_len + 1],
                dtype=np.int64,
            )
            rows.append(torch.from_numpy(window))
        return torch.stack(rows, dim=0)

    def stats(self) -> dict:
        return {
            "shards": len(self.shards),
            "tokens": self.total_tokens,
            "seq_len": self.seq_len,
            "approx_documents": sum(shard.documents for shard in self.shards),
            "size_bytes": sum(shard.path.stat().st_size for shard in self.shards),
        }


def estimate_tokens(texts: Iterable[str]) -> int:
    return sum(token_estimate(text) for text in texts)
