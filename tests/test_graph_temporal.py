"""Graph temporal, alias and evidence tests (phase 4.9).

Every test builds its own store under ``tmp_path``. Nothing here opens the live
``store/memory.sqlite3``.
"""

from __future__ import annotations

from pathlib import Path

from bubba.cognition.memory import db
from bubba.cognition.memory.contradictions import normalize_entity
from bubba.cognition.memory.graph import (
    GraphStore,
    graph_evidence_items,
    is_graph_citation,
    normalize_name,
    seed_nodes,
)

ROOT = Path(__file__).resolve().parents[1]


class _RawStore:
    """Every raw id the tests write is present on disk."""

    def exists(self, raw_id: str) -> bool:
        return bool(raw_id)


def _store(tmp_path: Path):
    connection = db.connect(tmp_path / "memory.sqlite3")
    return connection, GraphStore(connection)


def _record(connection, record_id: str) -> str:
    """A present raw blob plus a record that points at it."""

    raw_id = "a" * 60 + record_id[-4:]
    connection.execute(
        "INSERT OR IGNORE INTO raw_blob(sha256, media_type, size, path, ingested_at, status) "
        "VALUES (?, 'text/plain', 1, ?, '2026-01-01', 'present')",
        (raw_id, f"raw/{raw_id}"),
    )
    connection.execute(
        "INSERT INTO memory_record(id, kind, created_at, updated_at, content, content_hash, "
        "status, raw_id) VALUES (?, 'semantic', '2026-01-01', '2026-01-01', ?, ?, 'active', ?)",
        (record_id, f"content {record_id}", f"hash-{record_id}", raw_id),
    )
    return raw_id


# -- GK-04: a fact can be closed, and re-asserted after the close ---------------


def test_gk04_a_fact_can_be_closed_and_reasserted(tmp_path: Path) -> None:
    connection, graph = _store(tmp_path)
    alpha = graph.upsert_node("concept", "alpha")
    beta = graph.upsert_node("concept", "beta")

    edge = graph.add_edge(alpha, beta, "links", valid_from="2026-01-01")
    closed = graph.add_edge(alpha, beta, "links", valid_from="2026-01-01", valid_to="2026-06-01")
    assert closed == edge
    row = connection.execute("SELECT valid_to FROM graph_edge WHERE id = ?", (edge,)).fetchone()
    assert row["valid_to"] == "2026-06-01"

    again = graph.add_edge(alpha, beta, "links", valid_from="2026-01-01")
    assert again != edge
    assert connection.execute("SELECT COUNT(*) FROM graph_edge").fetchone()[0] == 2


def test_gk04_a_status_change_reaches_the_existing_edge(tmp_path: Path) -> None:
    connection, graph = _store(tmp_path)
    alpha = graph.upsert_node("concept", "alpha")
    beta = graph.upsert_node("concept", "beta")

    edge = graph.add_edge(alpha, beta, "links")
    graph.add_edge(alpha, beta, "links", status="retracted")
    row = connection.execute("SELECT status FROM graph_edge WHERE id = ?", (edge,)).fetchone()
    assert row["status"] == "retracted"


# -- GK-12: the seeded numbers match the repository ----------------------------


def test_gk12_seeded_parameter_counts_match_the_config() -> None:
    from bubba.config import CORE_1_785B, CORE_154M

    source = (ROOT / "scripts" / "seed_memory.py").read_text(encoding="utf-8")
    assert f"{CORE_1_785B.param_count():,}" in source
    assert f"{CORE_154M.param_count():,}" in source
    assert "1,785,200,640" not in source
    assert "154,140,672" not in source


# -- ML-16: a typed lookup never crosses types --------------------------------


def test_ml16_typed_resolve_never_crosses_types(tmp_path: Path) -> None:
    _connection, graph = _store(tmp_path)
    model = graph.upsert_node("model", "Bubba")
    person = graph.upsert_node("person", "Bubba")
    assert model != person
    assert graph.resolve("Bubba", "model") == model
    assert graph.resolve("Bubba", "person") == person
    assert graph.resolve("Bubba", "tool") is None


# -- GR-09: graph citations are labelled and deduped --------------------------


def test_gr09_graph_items_are_labelled_as_graph_citations(tmp_path: Path) -> None:
    connection, graph = _store(tmp_path)
    alpha = graph.upsert_node("concept", "alpha")
    beta = graph.upsert_node("concept", "beta")
    _record(connection, "rec_gr09")
    graph.add_edge(alpha, beta, "links", source_record="rec_gr09")

    items = graph_evidence_items(graph, "alpha", [], max_items=10, raw_store=_RawStore())
    assert items
    assert all(is_graph_citation(item.record_id) for item in items)
    assert not is_graph_citation("rec_gr09")


def test_gr09_a_node_already_named_by_an_edge_is_not_repeated(tmp_path: Path) -> None:
    connection, graph = _store(tmp_path)
    alpha = graph.upsert_node("concept", "alpha", source_record="rec_gr09b")
    beta = graph.upsert_node("concept", "beta", source_record="rec_gr09b")
    _record(connection, "rec_gr09b")
    graph.add_edge(alpha, beta, "links", source_record="rec_gr09b", confidence=0.9)

    items = graph_evidence_items(graph, "alpha", [], max_items=10, raw_store=_RawStore())
    quotes = [item.quote for item in items]
    assert any("--links-->" in quote for quote in quotes)
    assert not any("--" not in quote for quote in quotes)


def test_gr09_existing_record_sources_suppress_node_items(tmp_path: Path) -> None:
    connection, graph = _store(tmp_path)
    alpha = graph.upsert_node("concept", "alpha", source_record="rec_gr09c")
    beta = graph.upsert_node("concept", "beta", source_record="rec_gr09c")
    raw_id = _record(connection, "rec_gr09c")
    graph.add_edge(alpha, beta, "links", source_record="rec_gr09c")

    items = graph_evidence_items(
        graph,
        "alpha",
        [],
        max_items=10,
        raw_store=_RawStore(),
        existing_source_ids={raw_id},
    )
    assert items
    assert all("--" in item.quote for item in items)


# -- GR-15: the sort happens before the cut -----------------------------------


def test_gr15_the_highest_confidence_edge_survives_the_cut(tmp_path: Path) -> None:
    connection, graph = _store(tmp_path)
    hub = graph.upsert_node("concept", "hub")
    low = graph.upsert_node("concept", "low")
    high = graph.upsert_node("concept", "high")
    _record(connection, "rec_gr15")
    graph.add_edge(hub, low, "links", source_record="rec_gr15", confidence=0.2)
    graph.add_edge(hub, high, "links", source_record="rec_gr15", confidence=0.9)

    items = graph_evidence_items(graph, "hub", [], max_items=1, raw_store=_RawStore())
    assert len(items) == 1
    assert "high" in items[0].quote


# -- GK-13: record seeding first, multi-word names resolve --------------------


def test_gk13_record_seeding_runs_before_token_matching(tmp_path: Path) -> None:
    connection, graph = _store(tmp_path)
    alpha = graph.upsert_node("concept", "alpha")
    beta = graph.upsert_node("concept", "beta")
    _record(connection, "rec_seed")
    graph.add_edge(alpha, beta, "links", source_record="rec_seed")

    seeds = seed_nodes(graph, "nothing matches this query", ["rec_seed"])
    assert alpha in seeds
    assert beta in seeds


def test_gk13_a_multi_word_name_resolves_as_one_candidate(tmp_path: Path) -> None:
    _connection, graph = _store(tmp_path)
    node = graph.upsert_node("model", "Bubba Core")
    seeds = seed_nodes(graph, "what is Bubba Core", [])
    assert node in seeds


# -- GK-14: duplicate inserts and the missing indexes ------------------------


def test_gk14_a_duplicate_edge_insert_returns_one_edge(tmp_path: Path) -> None:
    connection, graph = _store(tmp_path)
    alpha = graph.upsert_node("concept", "alpha")
    beta = graph.upsert_node("concept", "beta")

    first = graph.add_edge(alpha, beta, "links")
    second = graph.add_edge(alpha, beta, "links")
    assert first == second
    assert connection.execute("SELECT COUNT(*) FROM graph_edge").fetchone()[0] == 1


def test_gk14_the_scan_indexes_exist(tmp_path: Path) -> None:
    connection, _graph = _store(tmp_path)
    names = {
        row["name"]
        for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'index'")
    }
    assert {"idx_assertion_record", "idx_edge_fact"} <= names


# -- GK-15: one fact, two records, one edge, one item ------------------------


def test_gk15_two_records_one_fact_one_edge_one_item(tmp_path: Path) -> None:
    connection, graph = _store(tmp_path)
    alpha = graph.upsert_node("concept", "alpha")
    beta = graph.upsert_node("concept", "beta")
    _record(connection, "rec_one")
    _record(connection, "rec_two")

    first = graph.add_edge(alpha, beta, "links", source_record="rec_one")
    second = graph.add_edge(alpha, beta, "links", source_record="rec_two")
    assert first == second
    assert graph.edge_sources(first) == ["rec_one", "rec_two"]

    items = graph_evidence_items(graph, "alpha", [], max_items=10, raw_store=_RawStore())
    assert sum(1 for item in items if "--links-->" in item.quote) == 1


# -- GK-16: one normaliser ---------------------------------------------------


def test_gk16_graph_and_assertions_share_one_normaliser() -> None:
    for name in ["Bubba-Core 1.785B", "  Alpha, Beta. ", "Ünïcode Name", "a  b"]:
        assert normalize_entity(name) == normalize_name(name)


# -- GK-18: traversal fetches nodes in one query -----------------------------


def test_gk18_traverse_does_not_fetch_nodes_one_by_one(tmp_path: Path, monkeypatch) -> None:
    _connection, graph = _store(tmp_path)
    alpha = graph.upsert_node("concept", "alpha")
    beta = graph.upsert_node("concept", "beta")
    graph.add_edge(alpha, beta, "links")

    def boom(*_args, **_kwargs):
        raise AssertionError("traverse must not call node() per id")

    monkeypatch.setattr(GraphStore, "node", boom)
    result = graph.traverse([alpha], max_hops=1)
    assert {node["id"] for node in result["nodes"]} == {alpha, beta}
