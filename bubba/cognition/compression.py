"""Recursive compression as evidence views, never as a replacement for raw.

This module implements deterministic, dependency-free baselines for blueprint
7.3.1. Every view keeps the raw ids it came from, its compressor version, token
budget and an estimated information loss. Reconstruction always reads the
original raw bytes; a view that does not contain required terms is rejected and
the caller gets the exact source instead.

The learned variants (latent memory tokens, a compressive Transformer) need a
trained model and are intentionally not claimed here. ``vq`` is a hashed-code
surrogate that makes the comparison runnable without one.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from ..util import new_id, now_iso, sha256_text, token_estimate

VERSION = "compression-0.1"
METHODS = ("hierarchical", "recursive", "query", "vq")
_WORD_RE = re.compile(r"[A-Za-z0-9_']+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


class RawReader(Protocol):
    def get_text(self, raw_id: str) -> str: ...


@dataclass(frozen=True)
class CompressedView:
    id: str
    raw_ids: tuple[str, ...]
    text: str
    method: str
    level: int
    token_budget: int
    token_count: int
    info_loss: float
    compressor_version: str
    query: str | None = None
    parent_id: str | None = None
    source_tokens: int = 0
    created_at: str = field(default_factory=now_iso)

    def __post_init__(self) -> None:
        if not self.raw_ids:
            raise ValueError("a compressed view needs at least one raw id")
        if not all(isinstance(raw_id, str) and raw_id for raw_id in self.raw_ids):
            raise ValueError("raw ids must be non-empty strings")
        if self.method not in METHODS:
            raise ValueError(f"unknown compression method {self.method!r}")
        if self.level < 0:
            raise ValueError("level must be non-negative")
        if self.token_budget <= 0:
            raise ValueError("token_budget must be positive")
        if self.token_count < 0 or self.source_tokens < 0:
            raise ValueError("token counts must be non-negative")
        if not 0.0 <= float(self.info_loss) <= 1.0:
            raise ValueError("info_loss must be in [0, 1]")
        if not self.compressor_version:
            raise ValueError("compressor_version must not be empty")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "raw_ids": list(self.raw_ids),
            "text": self.text,
            "method": self.method,
            "level": self.level,
            "token_budget": self.token_budget,
            "token_count": self.token_count,
            "source_tokens": self.source_tokens,
            "info_loss": round(self.info_loss, 6),
            "compressor_version": self.compressor_version,
            "query": self.query,
            "parent_id": self.parent_id,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class Reconstruction:
    view_id: str
    raw_ids: tuple[str, ...]
    text: str
    exact: bool
    used_raw: bool
    missing_terms: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict:
        return {
            "view_id": self.view_id,
            "raw_ids": list(self.raw_ids),
            "text": self.text,
            "exact": self.exact,
            "used_raw": self.used_raw,
            "missing_terms": list(self.missing_terms),
            "reason": self.reason,
        }


def _sentences(text: str) -> list[str]:
    parts = [part.strip() for part in _SENTENCE_RE.split(text) if part.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def _terms(text: str) -> set[str]:
    return {match.group(0).casefold() for match in _WORD_RE.finditer(text)}


def _query_terms(query: str | None) -> set[str]:
    return _terms(query or "")


def _score(sentence: str, index: int, total: int, query_terms: set[str]) -> float:
    words = _terms(sentence)
    overlap = len(words & query_terms) / max(1, len(query_terms))
    position = 1.0 - (index / max(1, total))
    length = min(1.0, len(sentence) / 400.0)
    return 3.0 * overlap + 0.35 * position + 0.1 * length


def _select_sentences(
    text: str, budget: int, query: str | None = None
) -> tuple[str, int, float, tuple[str, ...]]:
    """Rank sentences, then fill the budget in original order.

    Returns ``(summary, token_count, info_loss, missing_query_terms)``.
    """

    if budget <= 0:
        raise ValueError("budget must be positive")
    sentences = _sentences(text)
    if not sentences:
        raise ValueError("cannot compress empty text")
    query_terms = _query_terms(query)
    ranked = sorted(
        enumerate(sentences),
        key=lambda pair: (_score(pair[1], pair[0], len(sentences), query_terms), -pair[0]),
        reverse=True,
    )
    chosen: list[tuple[int, str]] = []
    used = 0
    for index, sentence in ranked:
        cost = token_estimate(sentence)
        if used + cost > budget:
            continue
        chosen.append((index, sentence))
        used += cost
        if used >= budget:
            break
    if not chosen:
        # A budget smaller than one sentence still returns its head, marked as
        # lossy; the raw id is the recovery path.
        head = sentences[0][: max(1, budget * 4)]
        return head, token_estimate(head), 1.0, tuple(sorted(query_terms - _terms(head)))
    chosen.sort(key=lambda pair: pair[0])
    summary = " ".join(sentence for _, sentence in chosen)
    all_terms = _terms(text)
    kept_terms = _terms(summary)
    loss = 1.0 - (len(all_terms & kept_terms) / max(1, len(all_terms)))
    missing = tuple(sorted(query_terms - kept_terms))
    return summary, token_estimate(summary), max(0.0, min(1.0, loss)), missing


def _recursive_summary(text: str, budget: int, query: str | None = None) -> tuple[str, int, float]:
    """Split into chunks, compress each, and repeat until the total fits."""

    if budget <= 0:
        raise ValueError("budget must be positive")
    current = text
    level = 0
    while token_estimate(current) > budget and level < 8:
        sentences = _sentences(current)
        chunks: list[str] = []
        chunk_size = max(1, math.ceil(len(sentences) / 4))
        for start in range(0, len(sentences), chunk_size):
            chunk = " ".join(sentences[start : start + chunk_size])
            per_chunk = max(8, budget // max(1, math.ceil(len(sentences) / chunk_size)))
            selected, _, _, _ = _select_sentences(chunk, per_chunk, query)
            chunks.append(selected)
        current = " ".join(chunks)
        level += 1
    summary, used, _, _ = _select_sentences(current, budget, query)
    original_terms = _terms(text)
    kept_terms = _terms(summary)
    loss = 1.0 - (len(original_terms & kept_terms) / max(1, len(original_terms)))
    return summary, used, max(0.0, min(1.0, loss))


def _vq_codes(text: str, budget: int, query: str | None = None) -> tuple[str, int, float]:
    """A deterministic hashed-code surrogate for vector-quantized memory."""

    terms = sorted(_terms(text))
    if not terms:
        raise ValueError("cannot compress empty text")
    query_terms = _query_terms(query)
    ranked = sorted(terms, key=lambda term: (term not in query_terms, -len(term), term))
    codes: list[str] = []
    for term in ranked:
        code = f"c{sha256_text(term)[:6]}"
        codes.append(code)
        if token_estimate(" ".join(codes)) >= budget:
            break
    summary = "codes " + " ".join(codes)
    summary = summary[: max(1, budget * 4)]
    kept = len(set(codes)) / max(1, len(terms))
    return summary, token_estimate(summary), max(0.0, 1.0 - kept)


class Compressor:
    """Build a view from one or more immutable raw ids."""

    def __init__(self, raw_reader: RawReader, *, version: str = VERSION) -> None:
        if not version:
            raise ValueError("version must not be empty")
        self.raw = raw_reader
        self.version = version

    def compress(
        self,
        raw_ids: str | Sequence[str],
        *,
        budget: int,
        method: str = "hierarchical",
        query: str | None = None,
        level: int = 0,
        parent_id: str | None = None,
    ) -> CompressedView:
        ids = (raw_ids,) if isinstance(raw_ids, str) else tuple(raw_ids)
        if not ids:
            raise ValueError("at least one raw id is required")
        if budget <= 0:
            raise ValueError("budget must be positive")
        if method not in METHODS:
            raise ValueError(f"unknown compression method {method!r}")
        text = "\n".join(self.raw.get_text(raw_id) for raw_id in ids)
        if not text.strip():
            raise ValueError("raw evidence is empty")
        source_tokens = token_estimate(text)
        if method == "recursive":
            summary, used, loss = _recursive_summary(text, budget, query)
        elif method == "vq":
            summary, used, loss = _vq_codes(text, budget, query)
        else:
            summary, used, loss, _ = _select_sentences(text, budget, query)
        return CompressedView(
            id=new_id("view"),
            raw_ids=tuple(ids),
            text=summary,
            method=method,
            level=int(level),
            token_budget=int(budget),
            token_count=int(used),
            info_loss=loss,
            compressor_version=self.version,
            query=query,
            parent_id=parent_id,
            source_tokens=source_tokens,
        )

    def hierarchy(self, raw_id: str, budgets: Sequence[int]) -> list[CompressedView]:
        """A chain of views, each compressed from the previous level's text."""

        if not budgets:
            raise ValueError("at least one budget is required")
        views: list[CompressedView] = []
        parent: CompressedView | None = None
        for level, budget in enumerate(budgets):
            if parent is None:
                view = self.compress(raw_id, budget=budget, method="hierarchical")
            else:
                # Compress the parent's summary, retaining the original raw id.
                summary, used, loss, _ = _select_sentences(parent.text, budget)
                view = CompressedView(
                    id=new_id("view"),
                    raw_ids=(raw_id,),
                    text=summary,
                    method="recursive",
                    level=level,
                    token_budget=budget,
                    token_count=used,
                    info_loss=max(parent.info_loss, loss),
                    compressor_version=self.version,
                    parent_id=parent.id,
                    source_tokens=parent.source_tokens,
                )
            views.append(view)
            parent = view
        return views

    def reconstruct(
        self, view: CompressedView, raw_reader: RawReader | None = None
    ) -> Reconstruction:
        reader = raw_reader or self.raw
        text = "\n".join(reader.get_text(raw_id) for raw_id in view.raw_ids)
        return Reconstruction(
            view_id=view.id,
            raw_ids=view.raw_ids,
            text=text,
            exact=True,
            used_raw=True,
            missing_terms=(),
            reason="exact raw reconstruction",
        )

    def materialize_for_query(
        self,
        view: CompressedView,
        query: str,
        raw_reader: RawReader | None = None,
    ) -> Reconstruction:
        """Return the view only when it covers the query; otherwise fetch raw."""

        if not query.strip():
            raise ValueError("query must not be empty")
        reader = raw_reader or self.raw
        terms = _query_terms(query)
        missing = tuple(sorted(term for term in terms if term not in _terms(view.text)))
        if not missing and view.info_loss <= 0.5:
            return Reconstruction(
                view_id=view.id,
                raw_ids=view.raw_ids,
                text=view.text,
                exact=False,
                used_raw=False,
                missing_terms=(),
                reason="view covers the query within the loss threshold",
            )
        raw_text = "\n".join(reader.get_text(raw_id) for raw_id in view.raw_ids)
        return Reconstruction(
            view_id=view.id,
            raw_ids=view.raw_ids,
            text=raw_text,
            exact=True,
            used_raw=True,
            missing_terms=missing,
            reason="query terms missing from view; fetched original raw evidence",
        )


__all__ = [
    "CompressedView",
    "Compressor",
    "METHODS",
    "RawReader",
    "Reconstruction",
    "VERSION",
]
