"""Build a small, real tokenizer and token shards from the project's own text.

This is the smoke corpus, not the release corpus. It exists so the training loop
runs on actual tokens produced by our own BPE tokenizer, and so every loss number
in reports/ came from a real forward/backward pass.

Run:

    .venv/Scripts/python.exe scripts/prepare_smoke_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from _bootstrap import ROOT  # noqa: E402

from bubba.tokenizer import BubbaTokenizer, train_bpe  # noqa: E402
from bubba.training.data import tokenize_documents  # noqa: E402

TOKENIZER_DIR = ROOT / "checkpoints" / "tokenizer-smoke"
DATA_DIR = ROOT / "data" / "smoke"
VOCAB_SIZE = 16384


def gather_documents() -> list[tuple[str, str]]:
    patterns = [
        "BUBBA_CUSTOM_256K_BLUEPRINT.md",
        "README.md",
        "MODEL_CARD.md",
        "HANDOFF.md",
        "docs/*.md",
        "bubba/**/*.py",
        "tests/*.py",
        "scripts/*.py",
        "configs/*.json",
    ]
    seen: set[Path] = set()
    documents: list[tuple[str, str]] = []
    for pattern in patterns:
        for path in sorted(ROOT.glob(pattern)):
            if not path.is_file() or path in seen:
                continue
            seen.add(path)
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if text.strip():
                documents.append((str(path.relative_to(ROOT)), text))
    return documents


def main() -> int:
    documents = gather_documents()
    if not documents:
        raise SystemExit("no project text found")
    tokenizer = train_bpe(
        (text for _, text in documents),
        vocab_size=VOCAB_SIZE,
        out_path=None,
        min_frequency=1,
        show_progress=False,
    )
    wrapped = BubbaTokenizer(tokenizer)
    TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)
    wrapped.save(TOKENIZER_DIR)
    shards = tokenize_documents(
        (text for _, text in documents),
        wrapped,
        DATA_DIR,
        shard_tokens=500_000,
        val_fraction=0.1,
        seed=0,
    )
    summary = {
        "documents": len(documents),
        "characters": sum(len(text) for _, text in documents),
        "vocab_size": wrapped.vocab_size,
        "tokenizer_hash": wrapped.hash(),
        "tokenizer_dir": str(TOKENIZER_DIR),
        "shards": {
            split: [
                {
                    "path": str(info.path.relative_to(ROOT)),
                    "tokens": info.count,
                    "documents": info.documents,
                }
                for info in infos
            ]
            for split, infos in shards.items()
        },
    }
    (DATA_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
