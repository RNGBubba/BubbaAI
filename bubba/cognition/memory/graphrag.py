"""GraphRAG: bounded graph expansion on top of hybrid retrieval.

The graph is a retrieval aid, not a graph dump. Vector and keyword seeds are
expanded for at most two hops, capped by node and edge counts, then every graph
item keeps the edge/node id and its immutable raw blob ids so an answer can cite
a resolvable path.

``hybrid()`` is the honest baseline: lexical plus vector fusion, no graph.
``vector_only()`` is the vector channel alone. ``compare()`` returns both plus
the graph arm at the same budget; a GraphRAG win is not assumed.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .graph import GraphStore, graph_evidence_items
from .retrieval import EvidencePack, Retriever

# Caps, named so a reader can see why each exists (GR-17).
DEFAULT_HIT_LIMIT = 25  # records fused per query; enough to fill a standard pack
# A deep pack has 253,952 tokens; 25 records capped at 31,744 characters can only
# reach about 198k, so the hit cap must grow with the budget (N-GR-01).
DEEP_HIT_LIMIT = 120
SEED_RECORDS = 12  # record ids used as graph seeds; more seeds widen the walk
DEFAULT_MAX_GRAPH_ITEMS = 6  # graph items per pack; the graph stays an aid
# The walk itself is capped inside ``graph_evidence_items`` (60 nodes, 100 edges).


class GraphRAG:
    def __init__(
        self,
        retriever: Retriever,
        graph: GraphStore,
        *,
        max_hops: int = 2,
        max_graph_items: int = DEFAULT_MAX_GRAPH_ITEMS,
        raw_store=None,
    ) -> None:
        if max_hops < 1:
            raise ValueError("max_hops must be positive")
        if max_graph_items < 0:
            raise ValueError("max_graph_items must be non-negative")
        self.retriever = retriever
        self.graph = graph
        self.max_hops = int(max_hops)
        self.max_graph_items = int(max_graph_items)
        self.raw_store = raw_store

    def _graph_items(self, query: str, hits, as_of: str | None = None):
        if not hits:
            return []
        return graph_evidence_items(
            self.graph,
            query,
            [hit.record_id for hit in hits[:SEED_RECORDS]],
            max_hops=self.max_hops,
            max_items=self.max_graph_items,
            raw_store=self.raw_store,
            as_of=as_of,
        )

    @staticmethod
    def _hit_limit(budget: str, limit: int | None) -> int:
        """Resolve the hit cap: the caller's value, else the budget's own cap."""

        if limit is not None:
            return max(1, int(limit))
        return DEEP_HIT_LIMIT if budget == "deep" else DEFAULT_HIT_LIMIT

    def _caps(self, limit: int) -> dict[str, int]:
        return {
            "hits": int(limit),
            "seeds": SEED_RECORDS,
            "graph_items": self.max_graph_items,
            "graph_hops": self.max_hops,
        }

    def retrieve(
        self,
        query: str,
        *,
        budget: str = "standard",
        max_tokens: int | None = None,
        reason: str | None = None,
        kinds: Iterable[str] | None = None,
        limit: int | None = None,
        persist: bool = True,
        as_of: str | None = None,
    ) -> EvidencePack:
        if not str(query).strip():
            raise ValueError("query must not be empty")
        limit = self._hit_limit(budget, limit)
        # Search once and pass the hits in: build_evidence must not search
        # again (GR-01).
        hits = self.retriever.search(query, limit=limit, kinds=kinds)
        graph_items = self._graph_items(query, hits, as_of=as_of)
        return self.retriever.build_evidence(
            query,
            budget=budget,
            max_tokens=max_tokens,
            reason=reason,
            kinds=kinds,
            limit=limit,
            extra_items=graph_items,
            hits=hits,
            plan_extra={
                "retriever": "graphrag",
                "graph_hops": self.max_hops,
                "graph_items_produced": len(graph_items),
                "caps": self._caps(limit),
            },
            persist=persist,
        )

    def hybrid(
        self,
        query: str,
        *,
        budget: str = "standard",
        max_tokens: int | None = None,
        reason: str | None = None,
        kinds: Iterable[str] | None = None,
        limit: int | None = None,
        persist: bool = True,
    ) -> EvidencePack:
        """Lexical plus vector fusion with no graph expansion: the baseline."""

        limit = self._hit_limit(budget, limit)
        hits = self.retriever.search(query, limit=limit, kinds=kinds)
        return self.retriever.build_evidence(
            query,
            budget=budget,
            max_tokens=max_tokens,
            reason=reason,
            kinds=kinds,
            limit=limit,
            hits=hits,
            plan_extra={
                "retriever": "hybrid-rrf",
                "graph_hops": 0,
                "graph_items_produced": 0,
                "caps": self._caps(limit),
            },
            persist=persist,
        )

    def vector_only(
        self,
        query: str,
        *,
        budget: str = "standard",
        max_tokens: int | None = None,
        reason: str | None = None,
        kinds: Iterable[str] | None = None,
        limit: int | None = None,
        persist: bool = True,
    ) -> EvidencePack:
        """The vector channel alone, with no lexical hits and no graph (GR-02)."""

        limit = self._hit_limit(budget, limit)
        hits = self.retriever.search(query, limit=limit, kinds=kinds, channels=("vector",))
        return self.retriever.build_evidence(
            query,
            budget=budget,
            max_tokens=max_tokens,
            reason=reason,
            kinds=kinds,
            limit=limit,
            hits=hits,
            plan_extra={
                "retriever": "vector-only",
                "graph_hops": 0,
                "graph_items_produced": 0,
                "caps": self._caps(limit),
            },
            persist=persist,
        )

    def compare(
        self,
        query: str,
        *,
        budget: str = "standard",
        max_tokens: int | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        """Return the graph arm, the hybrid baseline and the vector arm.

        No quality claim is inferred. The graph comparison is ``graphrag``
        against ``hybrid``; ``vector_only`` is reported for reference.
        """

        # A comparison is not an answer: no arm writes an audit row.
        hits = self.retriever.search(query, limit=DEFAULT_HIT_LIMIT)
        graph_items = self._graph_items(query, hits)
        graph = self.retriever.build_evidence(
            query,
            budget=budget,
            max_tokens=max_tokens,
            reason=reason,
            limit=DEFAULT_HIT_LIMIT,
            extra_items=graph_items,
            hits=hits,
            plan_extra={"retriever": "graphrag", "graph_hops": self.max_hops},
            persist=False,
        )
        hybrid = self.retriever.build_evidence(
            query,
            budget=budget,
            max_tokens=max_tokens,
            reason=reason,
            limit=DEFAULT_HIT_LIMIT,
            hits=hits,
            plan_extra={"retriever": "hybrid-rrf", "graph_hops": 0},
            persist=False,
        )
        vector_hits = self.retriever.search(query, limit=DEFAULT_HIT_LIMIT, channels=("vector",))
        vector = self.retriever.build_evidence(
            query,
            budget=budget,
            max_tokens=max_tokens,
            reason=reason,
            limit=DEFAULT_HIT_LIMIT,
            hits=vector_hits,
            plan_extra={"retriever": "vector-only", "graph_hops": 0},
            persist=False,
        )
        graph_ids = [item.record_id for item in graph.items if item.kind == "graph"]
        limit_tokens = graph.plan.get("max_tokens", 0)
        return {
            "query": query,
            "budget": budget,
            "max_tokens": max_tokens,
            "graphrag": {
                "tokens": graph.tokens,
                "items": len(graph.items),
                "graph_items": len(graph_ids),
                "graph_ids": graph_ids,
                "confidence": graph.confidence,
            },
            "hybrid": {
                "tokens": hybrid.tokens,
                "items": len(hybrid.items),
                "graph_items": 0,
                "confidence": hybrid.confidence,
            },
            "vector_only": {
                "tokens": vector.tokens,
                "items": len(vector.items),
                "graph_items": 0,
                "confidence": vector.confidence,
            },
            "same_budget": all(
                arm.tokens <= (max_tokens or limit_tokens) for arm in (graph, hybrid, vector)
            ),
            "note": (
                "graphrag vs hybrid is the graph comparison; vector_only is the "
                "vector channel alone; no quality claim is inferred"
            ),
        }


__all__ = ["GraphRAG"]
