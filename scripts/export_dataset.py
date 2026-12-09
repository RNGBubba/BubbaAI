"""Export the project's own documents as two inference-ready JSONL artifacts.

* ``train.jsonl`` / ``val.jsonl``: continued-pretraining records with ``text``.
* ``sft_train.jsonl`` / ``sft_val.jsonl``: conversational records with
  ``messages`` (system, user, assistant) for later SFT.

Both come from the same ``gather_documents()`` source as
``prepare_smoke_data.py``. This script only writes data; it never trains.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from _bootstrap import ROOT  # noqa: E402

if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from prepare_smoke_data import gather_documents  # noqa: E402

SYSTEM = (
    "You are Bubba, a clean-room coding assistant. Answer using the supplied "
    "project document. Be concrete and do not invent interfaces."
)


def _split_for(index: int, val_fraction: float) -> str:
    return "val" if (index % 100) < int(val_fraction * 100) else "train"


def _opening_paragraph(text: str, limit: int = 800) -> str:
    for block in text.strip().split("\n\n"):
        block = block.strip()
        if block:
            return block[:limit]
    return text.strip()[:limit]


def _messages(source: str, text: str) -> list[dict[str, str]]:
    excerpt = text.strip()[:4000]
    return [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": (
                "Return the opening paragraph of this project document.\n\n"
                f"Source: {source}\n\n{excerpt}"
            ),
        },
        {"role": "assistant", "content": _opening_paragraph(text)},
    ]


def _token_count(tokenizer, text: str) -> int:
    if tokenizer is None:
        return (len(text) + 3) // 4
    return len(tokenizer.encode(text, add_special_tokens=False))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "data" / "smoke" / "jsonl"))
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--max-docs", type=int, default=0)
    parser.add_argument("--tokenizer", default=str(ROOT / "checkpoints" / "tokenizer-smoke"))
    args = parser.parse_args()
    if not 0.0 <= args.val_fraction < 1.0:
        raise SystemExit("val-fraction must be in [0, 1)")

    tokenizer = None
    tokenizer_error = None
    try:
        from bubba.tokenizer import BubbaTokenizer

        tokenizer = BubbaTokenizer.load(args.tokenizer)
    except Exception as exc:  # noqa: BLE001 - report the fallback, do not train
        tokenizer_error = f"{type(exc).__name__}: {exc}"

    documents = gather_documents()
    if args.max_docs:
        documents = documents[: args.max_docs]
    if not documents:
        raise SystemExit("no project text found")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": out / "train.jsonl",
        "val": out / "val.jsonl",
        "sft_train": out / "sft_train.jsonl",
        "sft_val": out / "sft_val.jsonl",
    }
    handles = {name: path.open("w", encoding="utf-8") for name, path in paths.items()}
    counts = {name: 0 for name in paths}
    token_totals = {name: 0 for name in paths}
    token_min: dict[str, int | None] = {name: None for name in paths}
    token_max = {name: 0 for name in paths}
    try:
        for index, (source, text) in enumerate(documents):
            if not text.strip():
                continue
            split = _split_for(index, args.val_fraction)
            text_tokens = _token_count(tokenizer, text)
            text_record = {
                "text": text,
                "source": source,
                "tokens": text_tokens,
                "tokens_basis": "text",
            }
            handles[split].write(json.dumps(text_record, ensure_ascii=False) + "\n")
            counts[split] += 1
            token_totals[split] += text_tokens
            token_min[split] = (
                text_tokens if token_min[split] is None else min(token_min[split], text_tokens)
            )
            token_max[split] = max(token_max[split], text_tokens)

            messages = _messages(source, text)
            sft_text = "\n".join(message["content"] for message in messages)
            sft_tokens = _token_count(tokenizer, sft_text)
            sft_record = {
                "messages": messages,
                "source": source,
                "tokens": sft_tokens,
                "tokens_basis": "joined_content_text_without_chat_template",
            }
            sft_split = f"sft_{split}"
            handles[sft_split].write(json.dumps(sft_record, ensure_ascii=False) + "\n")
            counts[sft_split] += 1
            token_totals[sft_split] += sft_tokens
            token_min[sft_split] = (
                sft_tokens
                if token_min[sft_split] is None
                else min(token_min[sft_split], sft_tokens)
            )
            token_max[sft_split] = max(token_max[sft_split], sft_tokens)
    finally:
        for handle in handles.values():
            handle.close()

    summary = {
        "documents": len(documents),
        "counts": counts,
        "token_totals": token_totals,
        "tokens_min": token_min,
        "tokens_max": token_max,
        "out": str(out),
        "formats": {
            "text": "text",
            "sft": "messages (tokens count content only, before chat-template tokens)",
        },
        "files": {name: str(path) for name, path in paths.items()},
        "tokenizer": str(Path(args.tokenizer).resolve()),
        "tokenizer_loaded": tokenizer is not None,
        "tokenizer_error": tokenizer_error,
        "source": "prepare_smoke_data.gather_documents",
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return (
        0 if counts["train"] and counts["val"] and counts["sft_train"] and counts["sft_val"] else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
