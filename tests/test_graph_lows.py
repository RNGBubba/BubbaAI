"""Graph lows: truncation, one-open-fact key, GNN export and extractor registry.

Every test builds its own store under ``tmp_path``. Nothing here opens the live
``store/memory.sqlite3``.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from bubba.cognition.gnn import from_graph
from bubba.cognition.memory import db
from bubba.cognition.memory import graph as graph_module
from bubba.cognition.memory.contradictions import EXTRACTORS, extract_assertions
from bubba.cognition.memory.graph import GraphStore


def _store(tmp_path: Path):
    connection = db.connect(tmp_path / "memory.sqlite3")
    return connection, GraphStore(connection)


def _chain(graph: GraphStore, count: int) -> list[str]:
    nodes = [graph.upsert_node("concept", f"node-{index}") for index in range(count + 1)]
    for index in range(count):
        graph.add_edge(nodes[index], nodes[index + 1], "links")
    return nodes


# -- ML-15: truncation is explicit -------------------------------------------


def test_ml15_edges_page_reports_the_cut(tmp_path: Path) -> None:
    connection, graph = _store(tmp_path)
    try:
        _chain(graph, 5)

        page = graph.edges_page(limit=2)
        assert len(page["edges"]) == 2
        assert page["truncated"] is True
        assert page["total"] == 5
        assert page["limit"] == 2
    finally:
        connection.close()


def test_ml15_edges_all_returns_every_edge(tmp_path: Path) -> None:
    connection, graph = _store(tmp_path)
    try:
        _chain(graph, 5)
        assert len(graph.edges_all()) == 5
        assert len(graph.edges(limit=2)) == 2
    finally:
        connection.close()


def test_ml15_edges_logs_a_warning_when_it_cuts(tmp_path: Path, monkeypatch) -> None:
    connection, graph = _store(tmp_path)
    warnings: list[str] = []
    monkeypatch.setattr(graph_module.LOG, "warning", lambda message, *a: warnings.append(message))
    try:
        _chain(graph, 3)
        graph.edges(limit=1)
        assert len(warnings) == 1
        assert "truncated" in warnings[0]
    finally:
        connection.close()


# -- GK-14: one open fact is one edge ---------------------------------------


def _raw_edge(connection: sqlite3.Connection, edge_id: str, src: str, dst: str) -> None:
    connection.execute(
        "INSERT INTO graph_edge(id, src, dst, relation, qualifiers, valid_from, valid_to, "
        "source_record, confidence, status, created_at) "
        "VALUES (?, ?, ?, 'links', '{}', NULL, NULL, NULL, 0.5, 'asserted', '2026-01-01')",
        (edge_id, src, dst),
    )


def test_gk14_duplicate_open_fact_is_rejected_by_the_index(tmp_path: Path) -> None:
    connection, graph = _store(tmp_path)
    try:
        alpha = graph.upsert_node("concept", "alpha")
        beta = graph.upsert_node("concept", "beta")
        graph.add_edge(alpha, beta, "links")

        with pytest.raises(sqlite3.IntegrityError):
            _raw_edge(connection, "edg_duplicate", alpha, beta)
    finally:
        connection.close()


def test_gk14_add_edge_merges_into_the_open_fact(tmp_path: Path) -> None:
    connection, graph = _store(tmp_path)
    try:
        alpha = graph.upsert_node("concept", "alpha")
        beta = graph.upsert_node("concept", "beta")
        first = graph.add_edge(alpha, beta, "links", source_record="rec_one")
        again = graph.add_edge(
            alpha, beta, "links", valid_from="2026-02-02", source_record="rec_two"
        )

        assert again == first
        rows = connection.execute("SELECT COUNT(*) AS n FROM graph_edge").fetchone()["n"]
        assert rows == 1
        assert graph.edge_sources(first) == ["rec_one", "rec_two"]
    finally:
        connection.close()


# -- GK-17: the GNN consumes the real graph ---------------------------------


def test_gk17_from_graph_exports_real_nodes_and_edges(tmp_path: Path) -> None:
    connection, graph = _store(tmp_path)
    try:
        nodes = _chain(graph, 2)

        data = from_graph(graph)
        assert len(data.node_ids) == 3
        assert data.features.shape[0] == 3
        assert data.edges.shape[0] == 2

        subset = from_graph(graph, [nodes[1], nodes[2]])
        assert len(subset.node_ids) == 2
        assert subset.edges.shape[0] == 1
        assert set(subset.edges.flatten().tolist()) == {0, 1}
    finally:
        connection.close()


# -- AI-15: the extractor is labelled and pluggable --------------------------


def test_ai15_extraction_names_its_extractor() -> None:
    items = extract_assertions("Bubba is fast.")
    assert items
    assert items[0]["extractor"] == "regex-is-v1"
    assert set(EXTRACTORS) == {"regex"}


def test_ai15_unknown_extractor_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown extractor"):
        extract_assertions("Bubba is fast.", extractor="model")
