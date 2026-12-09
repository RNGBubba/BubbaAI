"""Build the 65,536-token byte-level BPE used by the 256K exports.

The blueprint's release corpus is 20-50 GB of license-cleared text. That corpus
is not present in this repository, so this script trains on the available open
project text (blueprint, docs, vault notes, source and the smoke JSONL corpus)
and records that limitation in the manifest. It does not substitute a vendor
tokenizer and it does not touch model weights.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from _bootstrap import ROOT  # noqa: E402

from bubba.tokenizer import BubbaTokenizer, train_bpe  # noqa: E402
from bubba.util import atomic_write_text, sha256_text  # noqa: E402


def _jsonl_text(path: Path) -> list[str]:
    documents: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        for key in ("text", "content"):
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                documents.append(value)
        messages = row.get("messages")
        if isinstance(messages, list):
            parts = [
                str(message.get("content", ""))
                for message in messages
                if isinstance(message, dict) and message.get("content")
            ]
            if parts:
                documents.append("\n".join(parts))
    return documents


def _project_documents() -> tuple[list[str], list[str]]:
    documents: list[str] = []
    sources: list[str] = []
    for path in sorted((ROOT / "data" / "smoke" / "jsonl").glob("*.jsonl")):
        documents.extend(_jsonl_text(path))
        sources.append(str(path.relative_to(ROOT)))
    for path in sorted((ROOT / "data" / "open").glob("**/*.txt")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if text.strip():
            documents.append(text)
            sources.append(str(path.relative_to(ROOT)))
    patterns = (
        "BUBBA_CUSTOM_256K_BLUEPRINT.md",
        "reports/**/*.md",
        "vault/**/*.md",
        "bubba/**/*.py",
        "scripts/**/*.py",
        "tests/**/*.py",
        "pyproject.toml",
    )
    for pattern in patterns:
        for path in sorted(ROOT.glob(pattern)):
            if not path.is_file() or any(part.startswith(".") for part in path.parts):
                continue
            if path.suffix in {".json", ".jsonl", ".bin", ".safetensors"}:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            if text.strip():
                documents.append(text)
                sources.append(str(path.relative_to(ROOT)))
    # Deterministic de-duplication by exact bytes.
    seen: set[str] = set()
    unique: list[str] = []
    for document in documents:
        digest = sha256_text(document)
        if digest not in seen:
            seen.add(digest)
            unique.append(document)
    return unique, sorted(set(sources))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "checkpoints" / "tokenizer-65k"))
    parser.add_argument("--vocab-size", type=int, default=65536)
    parser.add_argument("--min-frequency", type=int, default=1)
    args = parser.parse_args()
    documents, sources = _project_documents()
    characters = sum(len(document) for document in documents)
    if not documents:
        raise SystemExit("no training documents found")
    tokenizer = train_bpe(
        documents,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )
    wrapped = BubbaTokenizer(tokenizer)
    if wrapped.vocab_size != args.vocab_size:
        raise SystemExit(
            f"tokenizer reached {wrapped.vocab_size} tokens, not {args.vocab_size}; "
            "add more open text before exporting"
        )
    out = Path(args.out)
    hashes = wrapped.save(out)
    manifest = {
        "vocab_size": wrapped.vocab_size,
        "max_length": wrapped.max_length,
        "tokenizer_hash": wrapped.hash(),
        "hashes": hashes,
        "documents": len(documents),
        "characters": characters,
        "sources": sources,
        "corpus_limit": (
            "Trained on the available open project text, not the blueprint's "
            "20-50 GB license-cleared corpus; retrain on the release corpus "
            "before a quality claim."
        ),
    }
    atomic_write_text(out / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
