"""GraphRAG correctness: one search, honest comparison, fillable budgets."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pytest

from bubba.cognition.memory.api import MemoryFabric
from bubba.cognition.memory.config import MemoryConfig
from bubba.cognition.memory.retrieval import (
    CONFIDENCE_WEIGHT,
    IMPORTANCE_WEIGHT,
    RRF_K,
    EvidenceItem,
    render_evidence_pack,
)
from bubba.config import ProjectPaths


@pytest.fixture()
def fabric():
    root = Path(tempfile.mkdtemp(prefix="bubba-graphrag-test-"))
    instance = MemoryFabric(MemoryConfig.from_paths(ProjectPaths.from_env(root)))
    try:
        yield instance
    finally:
        instance.close()
        shutil.rmtree(root, ignore_errors=True)


def _seed(fabric: MemoryFabric, text: str, **kwargs) -> str:
    return fabric.observe(text, kind="semantic", **kwargs)["record_id"]


def _graph_item(
    record_id: str = "graph:edge-1", quote: str = "Alice --knows--> Bob"
) -> EvidenceItem:
    return EvidenceItem(
        record_id=record_id,
        kind="graph",
        quote=quote,
        summary=None,
        confidence=0.9,
        channels=["graph"],
        source_ids=["a" * 64],
    )


def test_gr01_one_query_runs_the_hybrid_search_once(fabric, monkeypatch):
    _seed(fabric, "The retriever fuses lexical and vector hits with RRF.")
    calls: list[str] = []
    original = fabric.retriever.search

    def counting(query, *args, **kwargs):
        calls.append(query)
        return original(query, *args, **kwargs)

    monkeypatch.setattr(fabric.retriever, "search", counting)
    fabric.graphrag.retrieve("lexical vector RRF", budget="cheap")
    assert calls == ["lexical vector RRF"]


def test_gr02_vector_only_excludes_lexical_only_hits(fabric, monkeypatch):
    record_id = _seed(fabric, "A record that only the lexical channel finds.")
    monkeypatch.setattr(fabric.retriever.lexical, "search", lambda *a, **k: [(record_id, 1.0)])
    monkeypatch.setattr(fabric.retriever.vector_index, "search", lambda *a, **k: [])

    vector = fabric.graphrag.vector_only("lexical channel", budget="cheap")
    hybrid = fabric.graphrag.hybrid("lexical channel", budget="cheap")

    assert vector.items == []
    assert vector.plan["retriever"] == "vector-only"
    assert [item.record_id for item in hybrid.items] == [record_id]
    assert hybrid.plan["retriever"] == "hybrid-rrf"


def test_gr02_vector_only_score_is_one_rrf_term(fabric, monkeypatch):
    record_id = _seed(fabric, "A record both channels find.")
    monkeypatch.setattr(fabric.retriever.lexical, "search", lambda *a, **k: [(record_id, 1.0)])
    monkeypatch.setattr(fabric.retriever.vector_index, "search", lambda *a, **k: [(record_id, 1.0)])

    vector_hits = fabric.retriever.search("both channels", limit=1, channels=("vector",))
    hybrid_hits = fabric.retriever.search("both channels", limit=1)

    assert vector_hits[0].channels == ["vector"]
    # The lexical channel must contribute no RRF term, not just no label.
    assert hybrid_hits[0].score - vector_hits[0].score == pytest.approx(1.0 / 61, abs=1e-9)


def test_gr02_compare_reports_graph_hybrid_and_vector_arms(fabric):
    _seed(fabric, "Alice knows Bob. Bob works on retrieval.")
    comparison = fabric.graphrag.compare("Alice Bob", budget="cheap")
    assert set(comparison) >= {"graphrag", "hybrid", "vector_only", "same_budget"}
    assert comparison["hybrid"]["graph_items"] == 0
    assert comparison["vector_only"]["graph_items"] == 0
    assert comparison["same_budget"] is True


def test_gr03_graph_items_counts_only_what_survives_the_budget(fabric):
    _seed(fabric, "A record that fills the cheap budget on its own. " * 40)
    pack = fabric.retriever.build_evidence(
        "cheap budget", budget="cheap", max_tokens=3, extra_items=[_graph_item()]
    )
    assert pack.plan["graph_items"] == 0
    assert pack.plan["graph_items_produced"] == 1
    assert not [item for item in pack.items if item.kind == "graph"]


def test_gr05_deep_budget_holds_more_than_the_old_eight_thousand_chars(fabric):
    _seed(fabric, "deep evidence " * 1400)
    pack = fabric.graphrag.retrieve(
        "deep evidence",
        budget="deep",
        reason="the caller asked for the widest window on a long document",
    )
    assert pack.plan["per_item_chars"] > 8000
    assert pack.items
    assert len(pack.items[0].quote) > 8000
    assert pack.items[0].truncated is False


def test_gr06_tie_break_weights_stay_below_one_rank_step(fabric):
    one_step = 1.0 / (RRF_K + 1) ** 2
    assert IMPORTANCE_WEIGHT + CONFIDENCE_WEIGHT < one_step
    _seed(fabric, "Ranking weights are documented in the plan.")
    pack = fabric.graphrag.hybrid("ranking weights", budget="cheap")
    assert pack.plan["fusion"] == "weighted_rrf"
    assert pack.plan["fusion_weights"]["importance"] == IMPORTANCE_WEIGHT


def test_gr07_answered_needs_retrieved_text_not_the_header(fabric):
    _seed(fabric, "Alice knows Bob and works on retrieval.")
    from bubba.cognition.runtime import CognitionRuntime

    result = CognitionRuntime(fabric=fabric).unbounded_context("zzzqqq nonexistentterm")
    assert result["status"] == "insufficient"
    assert "zzzqqq" in result["missing_terms"]


def test_gr08_deep_budget_refuses_a_placeholder_reason(fabric):
    with pytest.raises(ValueError):
        fabric.retriever.build_evidence("query", budget="deep", reason="x")
    pack = fabric.retriever.build_evidence(
        "query", budget="deep", reason="a real sentence that explains the widening"
    )
    assert pack.budget == "deep"


def test_gr16_every_source_id_survives_rendering():
    item = EvidenceItem(
        record_id="rec-1",
        kind="semantic",
        quote="quote",
        summary=None,
        confidence=0.5,
        channels=["vector"],
        source_ids=[f"{index:064d}" for index in range(40)],
    )
    rendered = render_evidence_pack("query", "cheap", [item], 10)
    for source in item.source_ids:
        assert source in rendered


def test_gr17_caps_are_named_and_reported(fabric):
    _seed(fabric, "Caps are reported in the evidence plan.")
    pack = fabric.graphrag.retrieve("caps plan", budget="cheap")
    caps = pack.plan["caps"]
    assert caps["hits"] >= 1
    assert caps["seeds"] >= 1
    assert caps["graph_items"] >= 0
    assert caps["graph_hops"] >= 1


def test_gk01_a_graph_item_survives_a_full_record_budget(fabric):
    for index in range(4):
        _seed(fabric, f"record {index} " + "filler text " * 400)
    pack = fabric.retriever.build_evidence(
        "record filler", budget="cheap", extra_items=[_graph_item()]
    )
    graph_items = [item for item in pack.items if item.kind == "graph"]
    assert graph_items, "the graph item was dropped although budget was reserved"
    assert pack.plan["graph_items"] == 1


def test_n_gr01_a_deep_pack_fills_its_budget_or_says_why_it_stopped(fabric):
    """N-GR-01: a deep pack must reach 90% of its budget or report the cap."""

    long_text = "Retrieval notes " + " ".join(f"item{index}" for index in range(1200))
    for index in range(60):
        _seed(fabric, f"record {index}: {long_text}")

    pack = fabric.graphrag.retrieve(
        "retrieval notes",
        budget="deep",
        reason="a long answer needs every recall note in the pack",
        persist=False,
    )

    limit = pack.plan["max_tokens"]
    stopped = pack.plan.get("stopped_short")
    assert pack.tokens >= int(limit * 0.9) or stopped is not None, (
        pack.tokens,
        limit,
        stopped,
    )
    if stopped is not None:
        assert stopped["reason"] in {"no_more_items", "hit_limit", "per_item_cap"}
        assert stopped["tokens"] == pack.tokens
        assert stopped["budget"] == limit
    assert pack.plan["budget_exhausted"] is True or stopped is not None


def test_n_gr01_a_deep_pack_reaches_ninety_percent_of_the_budget(fabric):
    """The hit cap no longer binds before the budget: 40 long records fill 91%."""

    long_text = "Retrieval notes " + " ".join(f"item{index}" for index in range(2700))
    for index in range(40):
        _seed(fabric, f"record {index}: {long_text}")

    pack = fabric.graphrag.retrieve(
        "retrieval notes",
        budget="deep",
        reason="a long answer needs every recall note in the pack",
        persist=False,
    )

    limit = pack.plan["max_tokens"]
    assert limit == 253952
    assert pack.tokens >= int(limit * 0.9), (pack.tokens, limit)
    assert pack.plan["stopped_short"] is None
