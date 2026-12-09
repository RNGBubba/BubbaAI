"""Runnable corpus ingest -> clean -> dedup -> tokenize -> pack pipeline.

The release programme is allowed to download and license-audit a 20-50 GB
corpus. That is a user/data-owner step; this module is the deterministic
machinery. A dry run over a small directory produces the same manifest shape,
shards and provenance fields as the release run.

Boundaries:
- No model import, no optimizer, no weight write.
- Every source carries its path, sha256 and license label.
- Every shard sidecar carries the tokenizer hash, context length, EOS id and
  per-sequence document-boundary positions.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..minhash import NearDuplicateIndex
from ..tokenizer import BubbaTokenizer
from ..training.data import read_shard, write_shard
from ..util import (
    atomic_write_text,
    json_dumps,
    normalize_text,
    now_iso,
    sha256_file,
    sha256_text,
)


class DataProgrammeError(RuntimeError):
    """A corpus cannot be processed without guessing."""


class IngestError(DataProgrammeError):
    """A malformed source must be reported, not silently dropped."""


@dataclass(frozen=True)
class SourceRecord:
    path: str
    sha256: str
    size_bytes: int
    license: str
    text_chars: int = 0
    documents: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CorpusDocument:
    text: str
    source_path: str
    source_sha256: str
    license: str
    index: int
    exact_hash: str = ""
    split: str = "train"


@dataclass
class CleanStats:
    seen: int = 0
    kept: int = 0
    empty: int = 0
    too_short: int = 0
    exact_duplicates: int = 0
    near_duplicates: int = 0
    too_long: int = 0
    total_chars: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PipelineConfig:
    input_path: Path
    out_dir: Path
    tokenizer: BubbaTokenizer
    context_length: int = 256
    val_percent: float = 2.0
    min_chars: int = 32
    max_chars: int | None = None
    max_files: int | None = None
    near_duplicate_threshold: float = 0.85
    sequences_per_shard: int = 16
    license: str = "unspecified"
    seed: int = 0
    skip_malformed: bool = False

    def __post_init__(self) -> None:
        if self.context_length < 2:
            raise ValueError("context_length must be >= 2")
        if not 0.0 <= self.val_percent < 100.0:
            raise ValueError("val_percent must be in [0, 100)")
        if self.min_chars < 1:
            raise ValueError("min_chars must be positive")
        if self.max_chars is not None and self.max_chars < 1:
            raise ValueError("max_chars must be positive")
        if self.max_files is not None and self.max_files < 1:
            raise ValueError("max_files must be positive")
        if not 0.0 <= self.near_duplicate_threshold <= 1.0:
            raise ValueError("near_duplicate_threshold must be in [0, 1]")
        if self.sequences_per_shard < 1:
            raise ValueError("sequences_per_shard must be positive")


@dataclass
class PipelineResult:
    manifest_path: Path
    manifest: dict[str, Any]
    sources: list[SourceRecord]
    documents: list[CorpusDocument]
    shards: dict[str, list[dict[str, Any]]]

    def to_dict(self) -> dict[str, Any]:
        return self.manifest


_JSONL_TEXT_KEYS = ("text", "content", "document", "body")


def clean_text(text: str) -> str:
    """NFC, control-free, whitespace-normalized text with no trailing blank lines."""

    return normalize_text(text)


def _jsonl_documents(path: Path) -> Iterator[tuple[str, int]]:
    with path.open("r", encoding="utf-8", errors="strict") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise IngestError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if isinstance(row, str):
                yield row, line_number
                continue
            if not isinstance(row, dict):
                raise IngestError(f"{path}:{line_number}: JSONL row must be an object or string")
            value = next(
                (row[key] for key in _JSONL_TEXT_KEYS if isinstance(row.get(key), str)), None
            )
            if value is None and isinstance(row.get("messages"), list):
                value = "\n".join(
                    str(message.get("content", ""))
                    for message in row["messages"]
                    if isinstance(message, dict) and message.get("content")
                )
            if not isinstance(value, str) or not value.strip():
                raise IngestError(f"{path}:{line_number}: no text/content/messages field")
            yield value, line_number


def _text_documents(path: Path) -> Iterator[tuple[str, int]]:
    yield path.read_text(encoding="utf-8", errors="strict"), 1


def _iter_source_files(input_path: Path, max_files: int | None) -> list[Path]:
    if not input_path.exists():
        raise FileNotFoundError(f"input path does not exist: {input_path}")
    if input_path.is_file():
        files = [input_path]
    else:
        suffixes = {".txt", ".md", ".jsonl", ".json"}
        files = sorted(
            path
            for path in input_path.rglob("*")
            if path.is_file() and path.suffix.lower() in suffixes
        )
    if max_files is not None:
        files = files[:max_files]
    if not files:
        raise DataProgrammeError(f"no supported text files under {input_path}")
    return files


def ingest_path(
    input_path: str | Path,
    *,
    license: str = "unspecified",
    max_files: int | None = None,
) -> tuple[list[SourceRecord], list[CorpusDocument], list[dict[str, Any]]]:
    """Read supported files and return sources, raw documents and errors."""

    root = Path(input_path)
    sources: list[SourceRecord] = []
    documents: list[CorpusDocument] = []
    errors: list[dict[str, Any]] = []
    for path in _iter_source_files(root, max_files):
        relative = (
            str(path.relative_to(root.parent)) if root.is_file() else str(path.relative_to(root))
        )
        source_hash = sha256_file(path)
        source_docs = 0
        source_chars = 0
        try:
            raw_documents = (
                _jsonl_documents(path) if path.suffix.lower() == ".jsonl" else _text_documents(path)
            )
            for text, _line_number in raw_documents:
                source_chars += len(text)
                documents.append(
                    CorpusDocument(
                        text=text,
                        source_path=relative,
                        source_sha256=source_hash,
                        license=license,
                        index=len(documents),
                    )
                )
                source_docs += 1
        except (UnicodeDecodeError, IngestError, OSError) as exc:
            errors.append({"path": relative, "error": str(exc)})
        sources.append(
            SourceRecord(
                path=relative,
                sha256=source_hash,
                size_bytes=path.stat().st_size,
                license=license,
                text_chars=source_chars,
                documents=source_docs,
            )
        )
    return sources, documents, errors


def _assign_splits(documents: Sequence[CorpusDocument], val_percent: float) -> None:
    if not documents:
        return
    threshold = int(round(val_percent * 100))
    for index, document in enumerate(documents):
        # Deterministic and proportional even when the input is tiny. At least
        # one validation document exists when there are at least two documents.
        if len(documents) > 1 and (index % 100) < threshold:
            document.split = "val"
    if len(documents) > 1 and not any(doc.split == "val" for doc in documents):
        documents[-1].split = "val"
    if documents and all(doc.split == "val" for doc in documents):
        documents[0].split = "train"


def pack_tokens(
    tokens: Sequence[int],
    *,
    context_length: int,
    eos_id: int,
    sequences_per_shard: int,
) -> tuple[list[int], list[list[int]], int]:
    """Pack a token stream into full context windows.

    Returns ``(packed_tokens, boundaries, dropped_tail)``. ``boundaries[n]`` is
    the list of EOS positions inside sequence ``n``. A trailing partial window is
    recorded as dropped rather than silently padded.
    """

    if context_length < 2:
        raise ValueError("context_length must be >= 2")
    if sequences_per_shard < 1:
        raise ValueError("sequences_per_shard must be positive")
    total_sequences = len(tokens) // context_length
    packed: list[int] = []
    boundaries: list[list[int]] = []
    for sequence in range(total_sequences):
        start = sequence * context_length
        window = list(tokens[start : start + context_length])
        packed.extend(window)
        boundaries.append([index for index, token in enumerate(window) if token == eos_id])
    dropped = len(tokens) - total_sequences * context_length
    return packed, boundaries, dropped


def _tokenize_document(tokenizer: BubbaTokenizer, text: str) -> list[int]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        return []
    return ids + [tokenizer.eos_id]


class DataProgramme:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.config.out_dir.mkdir(parents=True, exist_ok=True)

    def run(self, *, command: str = "", device: str = "cpu") -> PipelineResult:
        config = self.config
        sources, documents, ingest_errors = ingest_path(
            config.input_path,
            license=config.license,
            max_files=config.max_files,
        )
        if ingest_errors and not config.skip_malformed:
            raise IngestError(json.dumps(ingest_errors, indent=2))

        stats = CleanStats(seen=len(documents))
        kept: list[CorpusDocument] = []
        exact_seen: set[str] = set()
        near = NearDuplicateIndex()
        duplicate_pairs: list[dict[str, Any]] = []
        char_budget = 0
        for document in documents:
            text = clean_text(document.text)
            if not text:
                stats.empty += 1
                continue
            if len(text) < config.min_chars:
                stats.too_short += 1
                continue
            if config.max_chars is not None and char_budget + len(text) > config.max_chars:
                stats.too_long += 1
                continue
            digest = sha256_text(text)
            if digest in exact_seen:
                stats.exact_duplicates += 1
                duplicate_pairs.append(
                    {"kind": "exact", "source": document.source_path, "hash": digest}
                )
                continue
            matches = near.duplicates(text, threshold=config.near_duplicate_threshold)
            if matches:
                stats.near_duplicates += 1
                duplicate_pairs.append(
                    {
                        "kind": "near",
                        "source": document.source_path,
                        "canonical": matches[0][0],
                        "similarity": round(matches[0][1], 6),
                    }
                )
                continue
            exact_seen.add(digest)
            near.add(f"{document.source_path}#{document.index}", text)
            document.text = text
            document.exact_hash = digest
            document.split = "train"
            kept.append(document)
            stats.kept += 1
            stats.total_chars += len(text)
            char_budget += len(text)

        if not kept:
            raise DataProgrammeError("no documents survived cleaning and deduplication")
        _assign_splits(kept, config.val_percent)

        buffers: dict[str, list[int]] = {"train": [], "val": []}
        dropped: dict[str, int] = {"train": 0, "val": 0}
        docs_by_split: dict[str, int] = {"train": 0, "val": 0}
        for document in kept:
            ids = _tokenize_document(config.tokenizer, document.text)
            if not ids:
                continue
            buffers[document.split].extend(ids)
            docs_by_split[document.split] += 1

        shard_records: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
        for split in ("train", "val"):
            if not buffers[split]:
                continue
            packed, seq_boundaries, dropped[split] = pack_tokens(
                buffers[split],
                context_length=config.context_length,
                eos_id=config.tokenizer.eos_id,
                sequences_per_shard=config.sequences_per_shard,
            )
            if not packed:
                continue
            sequence_count = len(packed) // config.context_length
            for shard_index, start_sequence in enumerate(
                range(0, sequence_count, config.sequences_per_shard)
            ):
                end_sequence = min(sequence_count, start_sequence + config.sequences_per_shard)
                start_token = start_sequence * config.context_length
                end_token = end_sequence * config.context_length
                shard_path = config.out_dir / f"{split}-{shard_index:05d}.bin"
                info = write_shard(
                    packed[start_token:end_token],
                    shard_path,
                    tokenizer_hash=config.tokenizer.hash(),
                    documents=docs_by_split[split],
                    extra={
                        "split": split,
                        "context_length": config.context_length,
                        "sequences": end_sequence - start_sequence,
                        "sequences_per_shard": config.sequences_per_shard,
                        "eos_id": config.tokenizer.eos_id,
                        "document_boundaries": seq_boundaries[start_sequence:end_sequence],
                        "boundary_policy": "eos appended after every document; no window crosses a dropped tail",
                        "seed": config.seed,
                    },
                )
                shard_records[split].append(
                    {
                        "path": shard_path.name,
                        "metadata": shard_path.with_suffix(".json").name,
                        "tokens": info.count,
                        "sequences": end_sequence - start_sequence,
                        "documents": docs_by_split[split],
                        "sha256": json.loads(
                            shard_path.with_suffix(".json").read_text(encoding="utf-8")
                        )["sha256"],
                    }
                )
                read_shard(shard_path)  # verify the sidecar hash immediately

        if not shard_records["train"]:
            raise DataProgrammeError(
                "no full context-length training window was produced; "
                "lower context_length or add documents"
            )

        manifest = {
            "schema": "bubba-data-programme-1",
            "created_at": now_iso(),
            "command": command,
            "device": device,
            "claim": "dry corpus ingest, clean, dedup, tokenize and context-length packing produced verifiable shards",
            "control": "no control; mechanical dry run over supplied open text",
            "result": "shards_produced",
            "training": False,
            "input": str(config.input_path),
            "output": str(config.out_dir),
            "license": config.license,
            "settings": {
                "context_length": config.context_length,
                "val_percent": config.val_percent,
                "min_chars": config.min_chars,
                "max_chars": config.max_chars,
                "max_files": config.max_files,
                "near_duplicate_threshold": config.near_duplicate_threshold,
                "sequences_per_shard": config.sequences_per_shard,
                "seed": config.seed,
            },
            "tokenizer": {
                "hash": config.tokenizer.hash(),
                "vocab_size": config.tokenizer.vocab_size,
                "max_length": config.tokenizer.max_length,
                "eos_id": config.tokenizer.eos_id,
            },
            "sources": [source.to_dict() for source in sources],
            "source_manifest_hash": sha256_text(
                json_dumps([source.to_dict() for source in sources])
            ),
            "samples": {
                "documents_seen": stats.seen,
                "documents_kept": stats.kept,
                "train_documents": docs_by_split["train"],
                "val_documents": docs_by_split["val"],
            },
            "counts": {
                **stats.to_dict(),
                "train_documents": docs_by_split["train"],
                "val_documents": docs_by_split["val"],
                "train_tokens": len(buffers["train"]),
                "val_tokens": len(buffers["val"]),
                "dropped_tail_tokens": dropped,
            },
            "duplicates": duplicate_pairs,
            "shards": shard_records,
            "limitations": [
                "This is a dry/mechanical run over the supplied input, not the blueprint's 20-50 GB licensed corpus.",
                "Near-duplicate detection uses MinHash candidates plus verified signatures; it is not a semantic deduplicator.",
                "License labels are supplied by the caller; this pipeline does not grant rights.",
                "No model training, optimizer step or weight update occurs here.",
            ],
        }
        manifest_path = config.out_dir / "manifest.json"
        atomic_write_text(manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        return PipelineResult(manifest_path, manifest, sources, kept, shard_records)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Bubba corpus ingest/clean/dedup/tokenize/pack")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tokenizer", default="checkpoints/tokenizer-65k")
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--val-percent", type=float, default=2.0)
    parser.add_argument("--min-chars", type=int, default=32)
    parser.add_argument("--max-chars", type=int, default=None)
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.85)
    parser.add_argument("--sequences-per-shard", type=int, default=16)
    parser.add_argument("--license", default="unspecified")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-malformed", action="store_true")
    parser.add_argument("--report", default=None, help="optional JSON report path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    from pathlib import Path as _Path

    tokenizer = BubbaTokenizer.load(args.tokenizer)
    config = PipelineConfig(
        input_path=_Path(args.input),
        out_dir=_Path(args.out),
        tokenizer=tokenizer,
        context_length=args.context_length,
        val_percent=args.val_percent,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        max_files=args.max_files,
        near_duplicate_threshold=args.near_duplicate_threshold,
        sequences_per_shard=args.sequences_per_shard,
        license=args.license,
        seed=args.seed,
        skip_malformed=args.skip_malformed,
    )
    command = "python -m bubba.data_pipeline " + " ".join(argv or sys.argv[1:])
    result = DataProgramme(config).run(command=command, device="cpu")
    print(json.dumps(result.manifest, indent=2, sort_keys=True))
    if args.report:
        from ..util import atomic_write_text as _write

        _write(args.report, json.dumps(result.manifest, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
