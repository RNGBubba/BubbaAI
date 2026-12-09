"""Vector-shard durability and graph-integrity tests (phase 3.5)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bubba.cognition.memory import db, embeddings
from bubba.cognition.memory.contradictions import add_assertion, detect, resolve
from bubba.cognition.memory.embeddings import VectorIndex
from bubba.cognition.memory.graph import GraphStore
from bubba.cognition.memory.integrity import IntegrityService

DIM = 8


def _service(tmp_path: Path):
    """IntegrityService needs only a connection and a reports directory here."""

    connection = db.connect(tmp_path / "memory.sqlite3")
    reports = tmp_path / "reports"
    reports.mkdir(exist_ok=True)
    stub = SimpleNamespace(con=connection, config=SimpleNamespace(reports=reports))
    return connection, IntegrityService(stub)


def _record(connection, record_id: str, content: str) -> None:
    connection.execute(
        "INSERT INTO memory_record(id, kind, created_at, updated_at, content, "
        "content_hash, status) VALUES (?, 'semantic', '2026-01-01', '2026-01-01', ?, ?, "
        "'active')",
        (record_id, content, f"hash-{record_id}"),
    )


def _vector(index: int) -> np.ndarray:
    vector = np.zeros(DIM, dtype=np.float32)
    vector[index % DIM] = 1.0
    return vector


def _index(tmp_path: Path, connection) -> VectorIndex:
    return VectorIndex(tmp_path, connection, "hashing-8", DIM)


# -- ML-13: compaction must not race an append ---------------------------------


def test_ml13_concurrent_append_and_compact_keep_rows_inside_the_shard(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.sqlite3"
    setup = db.connect(db_path)
    _index(tmp_path, setup)
    setup.close()

    errors: list[BaseException] = []
    stop = threading.Event()

    def writer(worker: int) -> None:
        connection = db.connect(db_path)
        try:
            local = _index(tmp_path, connection)
            for step in range(30):
                local.upsert(f"rec-{worker}-{step}", _vector(worker + step), f"h{worker}-{step}")
        except BaseException as exc:  # noqa: BLE001 - pragma: no cover - failure path
            errors.append(exc)
        finally:
            connection.close()

    def compactor() -> None:
        connection = db.connect(db_path)
        try:
            local = _index(tmp_path, connection)
            while not stop.is_set():
                local.compact()
                time.sleep(0.001)
        except BaseException as exc:  # noqa: BLE001 - pragma: no cover - failure path
            errors.append(exc)
        finally:
            connection.close()

    workers = [threading.Thread(target=writer, args=(number,)) for number in range(2)]
    compactor_thread = threading.Thread(target=compactor)
    compactor_thread.start()
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    stop.set()
    compactor_thread.join()

    assert not errors, errors
    connection = db.connect(db_path)
    try:
        index = _index(tmp_path, connection)
        total = index._row_count()
        rows = [
            int(row["row"]) for row in connection.execute("SELECT row FROM vector_entry").fetchall()
        ]
        assert len(rows) == 60
        assert max(rows) < total
        assert index.search(_vector(0), limit=5)
    finally:
        connection.close()


# -- ML-21: a read must not rewrite meta.json ---------------------------------


def test_ml21_opening_an_index_does_not_rewrite_meta(tmp_path: Path) -> None:
    connection = db.connect(tmp_path / "memory.sqlite3")
    try:
        first = _index(tmp_path, connection)
        before = first.meta_path.stat().st_mtime_ns
        time.sleep(0.01)
        _index(tmp_path, connection)
        assert first.meta_path.stat().st_mtime_ns == before
        payload = json.loads(first.meta_path.read_text(encoding="utf-8"))
        assert payload["model"] == "hashing-8"
        assert payload["dim"] == DIM
    finally:
        connection.close()


# -- GR-10: a corrupt shard has a repair path ---------------------------------


def test_gr10_repair_truncates_a_partial_row_and_drops_dangling_entries(
    tmp_path: Path,
) -> None:
    connection = db.connect(tmp_path / "memory.sqlite3")
    try:
        index = _index(tmp_path, connection)
        for step in range(3):
            index.upsert(f"rec-{step}", _vector(step), f"h{step}")
        with open(index.path, "ab") as handle:
            handle.write(b"\x00\x00\x00")
        with pytest.raises(RuntimeError):
            index._row_count()

        report = index.repair()
        assert report["truncated_bytes"] == 3
        assert report["rows_after"] == 3
        assert report["entries_dropped"] == 0
        assert index._row_count() == 3

        with open(index.path, "r+b") as handle:
            handle.truncate(2 * DIM * 4)
        report = index.repair()
        assert report["entries_dropped"] == 1
        assert report["rows_after"] == 2
        assert index._row_count() == 2
    finally:
        connection.close()


# -- GR-11: bounded reads, same scores ----------------------------------------


def test_gr11_chunked_scoring_matches_a_whole_matrix_product(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    connection = db.connect(tmp_path / "memory.sqlite3")
    try:
        index = _index(tmp_path, connection)
        expected: dict[str, float] = {}
        for step in range(40):
            vector = np.random.default_rng(step).normal(size=DIM).astype(np.float32)
            index.upsert(f"rec-{step}", vector, f"h{step}")
            expected[f"rec-{step}"] = float((vector / np.linalg.norm(vector)) @ _query())
        monkeypatch.setattr(embeddings, "_BLOCK_BYTES", DIM * 4 * 3)
        hits = index.search(_query(), limit=40)
        assert len(hits) == 40
        for record_id, score in hits:
            assert score == pytest.approx(expected[record_id], abs=1e-6)
    finally:
        connection.close()


def _query() -> np.ndarray:
    vector = np.random.default_rng(999).normal(size=DIM).astype(np.float32)
    return vector / np.linalg.norm(vector)


# -- GK-06: one name, two types ------------------------------------------------


def test_gk06_same_name_different_type_stays_two_nodes(tmp_path: Path) -> None:
    connection = db.connect(tmp_path / "memory.sqlite3")
    try:
        graph = GraphStore(connection)
        person = graph.upsert_node("person", "Ada")
        company = graph.upsert_node("company", "Ada")
        assert person != company
        assert graph.resolve("Ada", "person") == person
        assert graph.resolve("Ada", "company") == company
        assert graph.resolve("Ada", "place") is None

        graph.add_alias(person, "Ada Lovelace")
        other = graph.upsert_node("company", "Ada Lovelace")
        assert other != person
        assert graph.resolve("Ada Lovelace", "company") == other
        assert graph.resolve("Ada Lovelace", "person") == person
    finally:
        connection.close()


# -- GK-08: duplicates can be merged -------------------------------------------


def test_gk08_merge_moves_edges_and_aliases(tmp_path: Path) -> None:
    connection = db.connect(tmp_path / "memory.sqlite3")
    try:
        graph = GraphStore(connection)
        keep = graph.upsert_node("person", "Ada Lovelace")
        duplicate = graph.upsert_node("person", "A. Lovelace")
        engine = graph.upsert_node("technology", "Analytical Engine")
        graph.add_edge(duplicate, engine, "worked_on", source_record="rec-1")
        graph.add_alias(duplicate, "Countess of Lovelace")

        result = graph.merge_nodes(duplicate, keep)
        assert result["edges_moved"] == 1
        assert graph.node(duplicate) is None
        assert graph.resolve("A. Lovelace", "person") == keep
        assert graph.resolve("Countess of Lovelace", "person") == keep
        assert [edge["relation"] for edge in graph.neighbors(keep)] == ["worked_on"]
    finally:
        connection.close()


# -- GK-09: temporal filter before the limit -----------------------------------


def test_gk09_expired_edges_are_filtered_before_the_limit(tmp_path: Path) -> None:
    connection = db.connect(tmp_path / "memory.sqlite3")
    try:
        graph = GraphStore(connection)
        left = graph.upsert_node("person", "A")
        right = graph.upsert_node("person", "B")
        expired = graph.add_edge(
            left, right, "knows", valid_from="2020-01-01", valid_to="2020-06-01"
        )
        live = graph.add_edge(left, right, "works_with", valid_from="2020-01-01")
        connection.execute(
            "UPDATE graph_edge SET created_at = ? WHERE id = ?",
            ("2026-01-01T00:00:00Z", expired),
        )
        connection.execute(
            "UPDATE graph_edge SET created_at = ? WHERE id = ?",
            ("2025-01-01T00:00:00Z", live),
        )
        edges = graph.edges(as_of="2026-06-01T00:00:00Z", limit=1)
        assert [edge["id"] for edge in edges] == [live]
    finally:
        connection.close()


# -- GK-10: one fact, several sources ------------------------------------------


def test_gk10_removing_one_source_keeps_the_edge(tmp_path: Path) -> None:
    connection = db.connect(tmp_path / "memory.sqlite3")
    try:
        graph = GraphStore(connection)
        left = graph.upsert_node("person", "A", source_record="rec-1")
        right = graph.upsert_node("person", "B", source_record="rec-1")
        edge = graph.add_edge(left, right, "knows", source_record="rec-1")
        same = graph.add_edge(left, right, "knows", source_record="rec-2")
        assert same == edge
        assert graph.edge_sources(edge) == ["rec-1", "rec-2"]

        removed = graph.remove_record_mentions("rec-1")
        assert removed["edges"] == 0
        assert graph.edge_sources(edge) == ["rec-2"]

        removed = graph.remove_record_mentions("rec-2")
        assert removed["edges"] == 1
        assert connection.execute("SELECT COUNT(*) AS n FROM graph_edge").fetchone()["n"] == 0
    finally:
        connection.close()


# -- GK-11: graph invariants in the audit --------------------------------------


def test_gk11_audit_reports_graph_violations(tmp_path: Path) -> None:
    connection, service = _service(tmp_path)
    connection.execute(
        "INSERT INTO graph_node(id, type, name, name_key, aliases, attributes, "
        "confidence, created_at, updated_at) VALUES "
        "('nod_a', 'person', 'A', 'a', '[]', '{}', 0.5, '2026-01-01', '2026-01-01')"
    )
    connection.execute(
        "INSERT INTO graph_edge(id, src, dst, relation, qualifiers, valid_from, "
        "valid_to, confidence, status, created_at) VALUES "
        "('edg_self', 'nod_a', 'nod_a', 'self', '{}', NULL, NULL, 0.5, 'asserted', "
        "'2026-01-01')"
    )
    connection.execute(
        "INSERT INTO graph_edge(id, src, dst, relation, qualifiers, valid_from, "
        "valid_to, confidence, status, created_at) VALUES "
        "('edg_missing', 'nod_a', 'nod_ghost', 'x', '{}', NULL, NULL, 0.5, "
        "'asserted', '2026-01-01')"
    )
    connection.execute(
        "INSERT INTO graph_edge(id, src, dst, relation, qualifiers, valid_from, "
        "valid_to, confidence, status, created_at) VALUES "
        "('edg_time', 'nod_a', 'nod_a', 't', '{}', '2026-05-01', '2026-01-01', 0.5, "
        "'asserted', '2026-01-01')"
    )
    connection.execute("INSERT INTO graph_alias(node_id, alias_key) VALUES ('nod_ghost', 'ghost')")

    report = service.graph_invariants()
    assert report["ok"] is False
    assert "edg_self" in report["violations"]["self_edges"]
    assert "edg_missing" in report["violations"]["missing_endpoints"]
    assert "edg_time" in report["violations"]["invalid_validity"]
    assert any(item.startswith("nod_ghost:") for item in report["violations"]["orphan_aliases"])
    connection.close()


def test_gk11_clean_store_passes(tmp_path: Path) -> None:
    connection, service = _service(tmp_path)
    try:
        assert service.graph_invariants()["ok"] is True
    finally:
        connection.close()


# -- GK-07: already fixed by ML-04, proved here --------------------------------


def test_gk07_resolving_a_contradiction_activates_the_winner(tmp_path: Path) -> None:
    connection = db.connect(tmp_path / "memory.sqlite3")
    try:
        _record(connection, "rec_left", "Ada wrote notes on the Analytical Engine.")
        _record(connection, "rec_right", "Ada did not write notes on the Analytical Engine.")
        winner = add_assertion(
            connection, "rec_left", "Ada", "wrote", "notes", polarity=1, confidence=0.8
        )
        add_assertion(connection, "rec_right", "Ada", "wrote", "notes", polarity=-1, confidence=0.6)
        created = detect(connection)
        assert created
        resolve(connection, created[0]["id"], "the first source is authoritative", winner=winner)
        statuses = {
            row["id"]: row["status"]
            for row in connection.execute("SELECT id, status FROM memory_record").fetchall()
        }
        assert statuses["rec_left"] == "active"
        assert statuses["rec_right"] == "disputed"
    finally:
        connection.close()


# -- T-15: the integrity report is written atomically --------------------------


def test_t15_integrity_report_is_written_atomically(tmp_path: Path) -> None:
    connection, service = _service(tmp_path)
    try:
        path = Path(
            service.write_report({"ok": True, "checks": {"graph_invariants": {"ok": True}}})
        )
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["checks"]["graph_invariants"]["ok"] is True
        leftovers = [item.name for item in path.parent.iterdir() if item.name.startswith(".tmp-")]
        assert leftovers == []
    finally:
        connection.close()
