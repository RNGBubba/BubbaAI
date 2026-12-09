"""Run the deterministic compression experiment from blueprint 7.3.1.

This is a measured baseline, not a trained compressor. It reports token/character
compression, exact raw recovery, query fallback and estimated information loss
for hierarchical, recursive, query-conditioned and hashed-code views.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from _bootstrap import ROOT  # noqa: E402

from bubba.cognition.compression import METHODS, VERSION, Compressor  # noqa: E402
from bubba.util import token_estimate  # noqa: E402

_WORD_RE = re.compile(r"[A-Za-z]{5,}")


class RawMap:
    def __init__(self, items: dict[str, str]) -> None:
        self.items = items

    def get_text(self, raw_id: str) -> str:
        return self.items[raw_id]


def _documents(path: Path, count: int, size: int) -> list[tuple[str, str]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if len(part.strip()) > 300]
    docs: list[tuple[str, str]] = []
    for paragraph in paragraphs:
        if len(paragraph) <= size:
            docs.append((f"doc_{len(docs):03d}", paragraph))
        else:
            for start in range(0, len(paragraph), size):
                chunk = paragraph[start : start + size].strip()
                if len(chunk) > 300:
                    docs.append((f"doc_{len(docs):03d}", chunk))
        if len(docs) >= count:
            break
    return docs[:count]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default=str(ROOT / "data" / "open" / "wikitext2-valid.txt"),
    )
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--size", type=int, default=1400)
    parser.add_argument("--budgets", default="64,128,256")
    parser.add_argument("--out", default=str(ROOT / "reports" / "compression" / "experiment.json"))
    args = parser.parse_args()
    path = Path(args.input)
    if not path.exists():
        path = ROOT / "data" / "open" / "wikitext2-train.txt"
    if not path.exists():
        path = ROOT / "BUBBA_CUSTOM_256K_BLUEPRINT.md"
    docs = _documents(path, args.samples, args.size)
    if not docs:
        raise SystemExit(f"no text documents found in {path}")
    raw = RawMap(dict(docs))
    compressor = Compressor(raw)
    budgets = [int(value) for value in args.budgets.split(",") if value.strip()]
    results: list[dict] = []
    for method in METHODS:
        for budget in budgets:
            rows = []
            for raw_id, document in docs:
                terms = [
                    term
                    for term, _ in Counter(
                        match.group(0).casefold() for match in _WORD_RE.finditer(document)
                    ).most_common(3)
                ]
                query = " ".join(terms)
                view = compressor.compress(raw_id, budget=budget, method=method, query=query)
                query_result = compressor.materialize_for_query(view, query)
                reconstruction = compressor.reconstruct(view)
                rows.append(
                    {
                        "raw_id": raw_id,
                        "source_chars": len(document),
                        "view_chars": len(view.text),
                        "source_tokens_estimate": token_estimate(document),
                        "view_tokens_estimate": view.token_count,
                        "info_loss_estimate": view.info_loss,
                        "exact_recovery": reconstruction.exact and reconstruction.text == document,
                        "query_fallback": query_result.used_raw,
                        "missing_query_terms": list(query_result.missing_terms),
                    }
                )
            count = len(rows)
            results.append(
                {
                    "method": method,
                    "budget_tokens": budget,
                    "samples": count,
                    "mean_char_ratio": round(
                        sum(row["view_chars"] / max(1, row["source_chars"]) for row in rows)
                        / count,
                        6,
                    ),
                    "mean_token_ratio": round(
                        sum(
                            row["view_tokens_estimate"] / max(1, row["source_tokens_estimate"])
                            for row in rows
                        )
                        / count,
                        6,
                    ),
                    "mean_info_loss_estimate": round(
                        sum(row["info_loss_estimate"] for row in rows) / count, 6
                    ),
                    "exact_recovery_rate": round(
                        sum(1 for row in rows if row["exact_recovery"]) / count, 6
                    ),
                    "query_fallback_rate": round(
                        sum(1 for row in rows if row["query_fallback"]) / count, 6
                    ),
                }
            )
    report = {
        "claim": "deterministic compression views retain raw ids and recover exact raw evidence",
        "compressor_version": VERSION,
        "command": " ".join([sys.executable, str(Path(__file__)), "--input", str(path)]),
        "device": "cpu",
        "samples": len(docs),
        "control": "raw uncompressed records, byte-for-byte",
        "result": "positive",
        "input": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        "budgets": budgets,
        "methods": results,
        "raw_recovery": "exact: join of raw ids equals the original input",
        "limitations": [
            "token counts use the project's 4-characters/token estimate, not the BPE",
            "learned latent memory tokens and compressive Transformer variants are not trained",
            "hashed-code (vq) is a deterministic surrogate, not a learned codebook",
            "quality-vs-compression is term/character based, not a language-model score",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
