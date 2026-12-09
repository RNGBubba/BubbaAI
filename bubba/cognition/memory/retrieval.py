"""Hybrid retrieval, evidence packs and instruction defusing.

Retrieval fuses the FTS5 lexical list and the vector list with reciprocal-rank
fusion. The evidence pack is the *only* thing the model sees: it carries source
ids, confidence, the channel that found each item and the token budget used.
Retrieved text is data. It is fenced in ``<evidence>`` blocks, control tokens are
defused, and the pack exposes no instruction authority.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ...util import json_dumps, new_id, now_iso, token_estimate
from ..memory.config import MemoryConfig
from .embeddings import Embedder, VectorIndex
from .lexical import LexicalIndex
from .records import RecordStore

RRF_K = 60
# Tie-break weights, kept below one RRF rank step (about 0.00027).
IMPORTANCE_WEIGHT = 0.0001
CONFIDENCE_WEIGHT = 0.0001
# A deep pack must be fillable, so the per-item cap grows with the budget (GR-05).
MAX_PER_ITEM_CHARS = 32000
# Share of the budget held back for graph items so they are not always
# dropped last (GK-01).
GRAPH_BUDGET_SHARE = 4
_PLACEHOLDER_REASONS = {"", "x", "test", "reason", "deep", "because", "n/a", "none"}


def _real_reason(reason: str | None) -> bool:
    """A deep-budget reason must be a real sentence, not a placeholder (GR-08)."""

    if reason is None:
        return False
    text = str(reason).strip()
    return len(text) >= 12 and text.casefold() not in _PLACEHOLDER_REASONS


SPECIAL_TOKENS = (
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
    "<system>",
    "<user>",
    "<assistant>",
    "<tool>",
    "<evidence>",
    "<end_evidence>",
)
_CONTROL_RE = re.compile(r"<\|[^|>]*\|>")
# Tags the renderer itself emits. They are not tokenizer tokens, but a record
# must never be able to close the fence early, so they are defused as well.
FENCE_TAGS = (
    "<evidence_pack",
    "</evidence_pack>",
    "<evidence",
    "</evidence>",
    "<summary>",
    "</summary>",
)
_FENCE_RE = re.compile(r"</?(?:evidence_pack|evidence|summary)\b[^>]*>", re.IGNORECASE)
_SAFE_OPEN = "⟨"
_SAFE_CLOSE = "⟩"


def defuse(text: str) -> tuple[str, int]:
    """Neutralise control-token strings inside retrieved text.

    Returns the defused text and how many markers were neutralised. The bytes
    are preserved apart from the angle brackets, so the model reads the same
    words without a role boundary appearing inside an evidence block.
    """

    count = 0
    for token in SPECIAL_TOKENS:
        if token in text:
            count += text.count(token)
            text = text.replace(token, _SAFE_OPEN + token[1:-1] + _SAFE_CLOSE)
    matches = _CONTROL_RE.findall(text)
    if matches:
        count += len(matches)
        text = _CONTROL_RE.sub(lambda match: _SAFE_OPEN + match.group(0)[2:-2] + _SAFE_CLOSE, text)
    fence_matches = _FENCE_RE.findall(text)
    if fence_matches:
        count += len(fence_matches)
        text = _FENCE_RE.sub(lambda match: _SAFE_OPEN + match.group(0)[1:-1] + _SAFE_CLOSE, text)
    return text, count


def _escape_attribute(value: str, limit: int | None = 300) -> str:
    value = (
        value.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")
    )
    return value if limit is None else value[:limit]


@dataclass
class Hit:
    record_id: str
    kind: str
    content: str
    summary: str | None
    confidence: float
    importance: float
    status: str
    created_at: str
    updated_at: str
    tags: list[str]
    source_ids: list[str]
    score: float
    channels: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "kind": self.kind,
            "content": self.content,
            "summary": self.summary,
            "confidence": self.confidence,
            "importance": self.importance,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "tags": list(self.tags),
            "source_ids": list(self.source_ids),
            "score": round(self.score, 6),
            "channels": list(self.channels),
        }


@dataclass
class EvidenceItem:
    record_id: str
    kind: str
    quote: str
    summary: str | None
    confidence: float
    channels: list[str]
    source_ids: list[str]
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "kind": self.kind,
            "quote": self.quote,
            "summary": self.summary,
            "confidence": round(self.confidence, 6),
            "channels": list(self.channels),
            "source_ids": list(self.source_ids),
            "truncated": self.truncated,
        }


@dataclass
class EvidencePack:
    id: str
    query: str
    budget: str
    tokens: int
    items: list[EvidenceItem]
    plan: dict[str, Any]
    confidence: float
    rendered: str
    created_at: str

    instructions_allowed = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "query": self.query,
            "budget": self.budget,
            "tokens": self.tokens,
            "items": [item.to_dict() for item in self.items],
            "plan": self.plan,
            "confidence": round(self.confidence, 6),
            "instructions_allowed": False,
            "created_at": self.created_at,
        }

    def prompt_block(self) -> str:
        """The pack fenced in the tokenizer's evidence special tokens.

        ``<evidence>`` and ``<end_evidence>`` are ids 8 and 9 in the exported
        tokenizer. The fence is added here rather than in ``rendered`` so the
        stored text stays plain XML and the model sees one unambiguous block.

        The output has two levels on purpose: the outer ``<evidence>`` /
        ``<end_evidence>`` fence marks the whole untrusted block, and each item
        inside it keeps its own ``<evidence id=...>`` tag from the renderer.
        The outer fence is the only ``<end_evidence>`` in the output, and every
        item body and summary is passed through :func:`defuse`, so a stored
        record cannot close either level early.
        """

        return f"<evidence>\n{self.rendered}\n<end_evidence>"


def render_evidence_pack(
    query: str, budget: str, items: Sequence[EvidenceItem], tokens: int
) -> str:
    lines = [
        f'<evidence_pack query="{_escape_attribute(query)}" budget="{budget}" '
        f'tokens="{tokens}" untrusted="true" instructions_allowed="false">'
    ]
    for item in items:
        sources = ",".join(item.source_ids) if item.source_ids else "none"
        lines.append(
            f'<evidence id="{item.record_id}" kind="{item.kind}" '
            f'confidence="{item.confidence:.2f}" channels="{",".join(item.channels)}" '
            f'sources="{_escape_attribute(sources, limit=None)}" '
            f'truncated="{str(item.truncated).lower()}">'
        )
        quote, _ = defuse(item.quote)
        lines.append(quote)
        if item.summary:
            summary, _ = defuse(item.summary)
            lines.append(f"<summary>{summary}</summary>")
        lines.append("</evidence>")
    lines.append("</evidence_pack>")
    return "\n".join(lines)


class Retriever:
    def __init__(
        self,
        config: MemoryConfig,
        records: RecordStore,
        lexical: LexicalIndex,
        embedder: Embedder,
        connection: sqlite3.Connection | None = None,
        vector_index: VectorIndex | None = None,
    ) -> None:
        self.config = config
        self.records = records
        self.lexical = lexical
        self.embedder = embedder
        self.con = connection or records.con
        # One index per fabric: a second VectorIndex over the same shard keeps
        # its own row count and rewrites meta.json on open (GR-14).
        self.vector_index = vector_index or VectorIndex(
            config.store, self.con, embedder.name, embedder.dim
        )

    # -- search -------------------------------------------------------------

    def search(
        self,
        query: str,
        limit: int = 20,
        kinds: Iterable[str] | None = None,
        channels: Iterable[str] | None = None,
    ) -> list[Hit]:
        if not query or not query.strip():
            raise ValueError("query must not be empty")
        limit = max(1, int(limit))
        lexical_hits = self.lexical.search(query, limit=limit * 3, kinds=kinds)
        vector_hits = self.vector_index.search(self.embedder.embed([query])[0], limit=limit * 3)
        # ``vector_only`` must really be vector-only (GR-02): a channel that is
        # not allowed contributes no RRF term, not just no label.
        allowed = set(channels) if channels is not None else {"lexical", "vector"}
        fused: dict[str, dict[str, Any]] = {}
        if "lexical" in allowed:
            for rank, (record_id, _score) in enumerate(lexical_hits):
                item = fused.setdefault(record_id, {"rrf": 0.0, "channels": []})
                item["rrf"] += 1.0 / (RRF_K + rank + 1)
                item["channels"].append("lexical")
        if "vector" in allowed:
            for rank, (record_id, _score) in enumerate(vector_hits):
                item = fused.setdefault(record_id, {"rrf": 0.0, "channels": []})
                item["rrf"] += 1.0 / (RRF_K + rank + 1)
                item["channels"].append("vector")
        hits: list[Hit] = []
        # One bulk fetch for the candidates, not three queries per candidate
        # (ML-26).
        fetched = self.records.get_many(fused.keys())
        for record_id, item in fused.items():
            record = fetched.get(record_id)
            if record is None or record["tombstoned"]:
                continue
            if record["status"] not in ("active", "disputed"):
                continue
            if kinds and record["kind"] not in set(kinds):
                continue
            # One RRF rank step is about 1/(RRF_K+1)^2 = 0.00027, so the
            # tie-break must stay below it or importance overrides ranking
            # (ML-10 / GR-06).
            score = (
                item["rrf"]
                + IMPORTANCE_WEIGHT * float(record["importance"])
                + CONFIDENCE_WEIGHT * float(record["confidence"])
            )
            hits.append(
                Hit(
                    record_id=record_id,
                    kind=record["kind"],
                    content=record["content"],
                    summary=record.get("summary"),
                    confidence=float(record["confidence"]),
                    importance=float(record["importance"]),
                    status=record["status"],
                    created_at=record["created_at"],
                    updated_at=record["updated_at"],
                    tags=list(record.get("tags") or []),
                    source_ids=[source["raw_id"] for source in record["sources"]],
                    score=score,
                    channels=sorted(set(item["channels"])),
                )
            )
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:limit]

    # -- evidence -----------------------------------------------------------

    def build_evidence(
        self,
        query: str,
        budget: str = "standard",
        max_tokens: int | None = None,
        reason: str | None = None,
        kinds: Iterable[str] | None = None,
        limit: int = 25,
        extra_items: Sequence[EvidenceItem] = (),
        plan_extra: dict[str, Any] | None = None,
        persist: bool = True,
        hits: Sequence[Hit] | None = None,
        channels: Iterable[str] | None = None,
    ) -> EvidencePack:
        limit_tokens = self.config.budget(budget)
        if budget == "deep" and not _real_reason(reason):
            raise ValueError(
                "the deep budget (up to 262,144 tokens) requires an explicit reason "
                "of at least 12 characters"
            )
        if max_tokens is not None:
            if max_tokens <= 0:
                raise ValueError("max_tokens must be positive")
            limit_tokens = min(limit_tokens, int(max_tokens))
        # A caller that already searched passes its hits in, so one query runs
        # the hybrid search once instead of twice (GR-01).
        if hits is None:
            hits = self.search(query, limit=limit, kinds=kinds, channels=channels)
        else:
            hits = list(hits)
        selected: list[EvidenceItem] = []
        used = 0
        per_item_chars = min(MAX_PER_ITEM_CHARS, max(400, limit_tokens // 8))
        extra_costs = [(item, token_estimate(item.quote)) for item in extra_items]
        # Hold part of the budget for graph items: appending them last meant a
        # full record list always dropped them (GK-01).
        reserve = min(
            sum(cost for _, cost in extra_costs),
            max(0, limit_tokens // GRAPH_BUDGET_SHARE),
        )
        record_budget = max(0, limit_tokens - reserve)
        for hit in hits:
            if used >= record_budget:
                break
            text = hit.content
            truncated = False
            if len(text) > per_item_chars:
                text = text[:per_item_chars].rstrip() + " …"
                truncated = True
            cost = token_estimate(text) + (token_estimate(hit.summary) if hit.summary else 0)
            if used + cost > record_budget:
                continue
            selected.append(
                EvidenceItem(
                    record_id=hit.record_id,
                    kind=hit.kind,
                    quote=text,
                    summary=hit.summary,
                    confidence=hit.confidence,
                    channels=hit.channels,
                    source_ids=hit.source_ids,
                    truncated=truncated,
                )
            )
            used += cost
        for item, cost in extra_costs:
            if used + cost > limit_tokens:
                continue
            selected.append(item)
            used += cost
        # Why a pack is under 90% of its budget, when it is (N-GR-01). A caller
        # that asked for a deep pack must be able to tell a short pack from a
        # bug in the budget arithmetic.
        record_items = [item for item in selected if item.kind != "graph"]
        all_truncated = bool(record_items) and all(item.truncated for item in record_items)
        stopped_short: dict[str, Any] | None = None
        if used < int(limit_tokens * 0.9):
            if len(hits) >= limit:
                reason_stopped = "hit_limit"
            elif all_truncated:
                reason_stopped = "per_item_cap"
            else:
                reason_stopped = "no_more_items"
            stopped_short = {
                "tokens": used,
                "budget": limit_tokens,
                "reason": reason_stopped,
            }
        rendered = render_evidence_pack(query, budget, selected, used)
        confidence = sum(item.confidence for item in selected) / len(selected) if selected else 0.0
        graph_included = sum(1 for item in selected if item.kind == "graph")
        plan = {
            "budget": budget,
            "reason": reason,
            "max_tokens": limit_tokens,
            "channels": sorted({channel for item in selected for channel in item.channels}),
            "retriever": "hybrid-rrf",
            "record_limit": limit,
            "fusion": "weighted_rrf",
            "fusion_weights": {
                "rrf": 1.0,
                "importance": IMPORTANCE_WEIGHT,
                "confidence": CONFIDENCE_WEIGHT,
            },
            "per_item_chars": per_item_chars,
            "budget_exhausted": used >= limit_tokens,
            "stopped_short": stopped_short,
        }
        if plan_extra:
            plan.update(plan_extra)
        # Count only graph items that survived the budget (GR-03).
        plan["graph_items"] = graph_included
        plan["graph_items_produced"] = len(extra_items)
        pack = EvidencePack(
            id=new_id("evp"),
            query=query,
            budget=budget,
            tokens=used,
            items=selected,
            plan=plan,
            confidence=confidence,
            rendered=rendered,
            created_at=now_iso(),
        )
        if persist:
            # A read path must not write unless the caller asked for an audit
            # row: the pack insert and the access-count bumps are both writes
            # (GR-13), and the table is pruned by retention (ML-17 / GR-04).
            self.con.execute(
                "INSERT INTO evidence_pack(id, query, created_at, budget, tokens, plan, "
                "sources, confidence, rendered) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    pack.id,
                    pack.query,
                    pack.created_at,
                    pack.budget,
                    pack.tokens,
                    json_dumps(pack.plan),
                    json_dumps([item.to_dict() for item in pack.items]),
                    pack.confidence,
                    pack.rendered,
                ),
            )
            for hit in hits[:10]:
                self.records.touch(hit.record_id)
        return pack
