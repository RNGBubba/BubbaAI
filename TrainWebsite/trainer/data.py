"""Parquet -> token batches for the Bubba trainer.

Downloads are stored as zstd parquet shards with two columns: ``text`` and
``messages`` (a JSON string). Text datasets can be packed into fixed
``seq_len + 1`` streams; chat datasets stay conversation-aligned.
"""

from __future__ import annotations

import json
import logging
import math
import random
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parent.parent
try:  # imported as part of the app, where TrainWebsite/ is already on the path
    from common.splits import split_bounds
except ImportError:  # run as a script from TrainWebsite/: append, never prepend
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
    from common.splits import split_bounds

LOG = logging.getLogger("trainer.data")


def dataset_manifest(config: dict[str, Any]) -> dict[str, Any]:
    folder = Path(config.get("dataset_path") or "")
    if folder.is_file():
        folder = folder.parent
    manifest = (
        folder.parent / "manifest.json" if folder.name == "shards" else folder / "manifest.json"
    )
    try:
        return json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {
            "rows": int(config.get("dataset_rows") or 0),
            "format": config.get("dataset_format") or "text",
            "id": config.get("dataset_id"),
        }


def shard_files(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    if folder.name != "shards":
        folder = folder / "shards"
    return sorted(folder.glob("*.parquet"))


def iter_rows(
    folder: str | Path, start: int = 0, end: int | None = None
) -> Iterator[dict[str, Any]]:
    """Yield rows in shard order, skipping before ``start`` and after ``end``."""

    seen = 0
    for shard in shard_files(folder):
        try:
            count = pq.ParquetFile(shard).metadata.num_rows
        except OSError:
            continue
        shard_start, shard_end = seen, seen + count
        seen = shard_end
        if end is not None and shard_start >= end:
            break
        if shard_end <= start:
            continue
        reader = pq.ParquetFile(shard)
        offset = 0
        for batch in reader.iter_batches(batch_size=16, columns=["text", "messages"]):
            columns = batch.to_pydict()
            texts = columns.get("text") or []
            messages = columns.get("messages") or []
            for index in range(len(texts)):
                row_index = shard_start + offset
                offset += 1
                if row_index < start:
                    continue
                if end is not None and row_index >= end:
                    return
                yield {"text": texts[index], "messages": messages[index]}


def _chat_messages(value: Any) -> list[dict[str, str]] | None:
    if not value:
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(value, list):
        return None
    out: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or item.get("from") or "user")
        content = item.get("content", item.get("value", ""))
        if isinstance(content, list):
            content = " ".join(
                str(part.get("text", part)) if isinstance(part, dict) else str(part)
                for part in content
            )
        out.append({"role": role, "content": str(content)})
    return out or None


def encode_row(
    row: dict[str, Any],
    tokenizer: Any,
    preferred: str = "auto",
) -> tuple[list[int], str]:
    """Return token ids and the format actually used (``text`` or ``chat``)."""

    messages = _chat_messages(row.get("messages")) if preferred in {"auto", "chat"} else None
    if messages:
        try:
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
        except Exception:  # noqa: BLE001 - fall back to a plain role transcript
            LOG.warning("chat template failed; using a plain role transcript", exc_info=True)
            rendered = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        eos = tokenizer.eos_token_id
        if eos is not None and (not ids or ids[-1] != eos):
            ids.append(int(eos))
        return [int(value) for value in ids], "chat"

    text = row.get("text")
    if text is None:
        text = ""
    ids = tokenizer(str(text), add_special_tokens=True)["input_ids"]
    eos = tokenizer.eos_token_id
    if eos is not None and (not ids or ids[-1] != eos):
        ids.append(int(eos))
    return [int(value) for value in ids], "text"


def _shuffled(
    rows: Iterator[dict[str, Any]], buffer: int, rng: random.Random
) -> Iterator[dict[str, Any]]:
    """A small document-level shuffle without holding the dataset in RAM."""

    if buffer <= 1:
        yield from rows
        return
    pending: list[dict[str, Any]] = []
    for row in rows:
        pending.append(row)
        if len(pending) >= buffer:
            index = rng.randrange(len(pending))
            pending[index], pending[-1] = pending[-1], pending[index]
            yield pending.pop()
    while pending:
        index = rng.randrange(len(pending))
        pending[index], pending[-1] = pending[-1], pending[index]
        yield pending.pop()


def make_batches(
    config: dict[str, Any],
    tokenizer: Any,
    split: str = "train",
    shuffle: bool = True,
) -> Iterator[dict[str, torch.Tensor]]:
    """Yield ``{input_ids, labels, tokens}`` batches forever (train) once (eval)."""

    manifest = dataset_manifest(config)
    total = int(manifest.get("rows") or config.get("dataset_rows") or 0)
    seq_len = int(config.get("seq_len") or 4096)
    batch_size = max(1, int(config.get("batch_size") or 1))
    preferred = str(manifest.get("format") or "auto")
    if preferred not in {"auto", "text", "chat"}:
        preferred = "auto"

    # One rule for the dashboard and the trainer (TW-19, TW-24). Eval is the
    # tail, so training keeps the head; a recorded validation split wins.
    eval_rows, train_rows = split_bounds(total, manifest.get("validation_rows"))
    if split == "eval":
        start, end = train_rows, total or None
    else:
        start, end = 0, train_rows or None
    folder = config.get("dataset_path") or ""

    packing = bool(config.get("packing", True)) and preferred != "chat" and split == "train"
    rng = random.Random(int(config.get("seed") or 3407) + (0 if split == "train" else 991))
    buffer = 256 if (shuffle and split == "train") else 1

    while True:
        rows = iter_rows(folder, start, end)
        if split == "train" and shuffle:
            rows = _shuffled(rows, buffer, rng)
        pending: list[dict[str, torch.Tensor]] = []
        tokens: list[int] = []
        for row in rows:
            ids, used = encode_row(row, tokenizer, preferred)
            if used == "text" and packing:
                tokens.extend(ids)
                while len(tokens) >= seq_len + 1:
                    chunk = tokens[: seq_len + 1]
                    del tokens[: seq_len + 1]
                    sample = {
                        "input_ids": torch.tensor(chunk[:-1], dtype=torch.long),
                        "labels": torch.tensor(chunk[1:], dtype=torch.long),
                        "tokens": len(chunk) - 1,
                    }
                    pending.append(sample)
                    if len(pending) >= batch_size:
                        yield _collate(pending)
                        pending = []
                continue

            ids = ids[: seq_len + 1]
            if len(ids) < 2:
                continue
            sample = {
                "input_ids": torch.tensor(ids[:-1], dtype=torch.long),
                "labels": torch.tensor(ids[1:], dtype=torch.long),
                "tokens": len(ids) - 1,
            }
            pending.append(sample)
            if len(pending) >= batch_size:
                yield _collate(pending)
                pending = []

        if pending:
            yield _collate(pending)
        if split == "eval":
            return


def _collate(samples: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    width = max(int(sample["input_ids"].numel()) for sample in samples)
    # Pad to a multiple of 64 to keep kernels happy and shapes stable.
    width = max(8, ((width + 63) // 64) * 64)
    input_ids = torch.zeros((len(samples), width), dtype=torch.long)
    labels = torch.full((len(samples), width), -100, dtype=torch.long)
    for index, sample in enumerate(samples):
        length = min(width, int(sample["input_ids"].numel()))
        input_ids[index, :length] = sample["input_ids"][:length]
        labels[index, :length] = sample["labels"][:length]
    return {
        "input_ids": input_ids,
        "labels": labels,
        "tokens": sum(int(sample["tokens"]) for sample in samples),
    }


def estimate_steps(config: dict[str, Any]) -> int:
    manifest = dataset_manifest(config)
    rows = int(manifest.get("rows") or config.get("dataset_rows") or 0)
    per_step = max(1, int(config.get("batch_size") or 1) * int(config.get("grad_accum") or 1))
    if rows and int(config.get("max_steps") or 0) == 0:
        return max(1, math.ceil(rows / per_step))
    return int(config.get("max_steps") or 0)
