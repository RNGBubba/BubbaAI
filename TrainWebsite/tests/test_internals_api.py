"""Routes for the internals viewer (Phase 0/1 of TrainWebsiteExpansion.md).

Every test builds its own SQLite fixture under ``tmp_path``. Nothing here opens
``store/`` or the real ``data/`` folder.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import config, internals  # noqa: E402
from app.main import app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

SCHEMA = """
CREATE TABLE graph_node(
  id TEXT PRIMARY KEY, type TEXT NOT NULL, name TEXT NOT NULL, name_key TEXT NOT NULL DEFAULT '',
  aliases TEXT NOT NULL DEFAULT '[]', attributes TEXT NOT NULL DEFAULT '{}',
  confidence REAL NOT NULL DEFAULT 0.5, source_record TEXT,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL DEFAULT '');
CREATE TABLE graph_edge(
  id TEXT PRIMARY KEY, src TEXT NOT NULL, dst TEXT NOT NULL, relation TEXT NOT NULL,
  qualifiers TEXT NOT NULL DEFAULT '{}', valid_from TEXT, valid_to TEXT,
  source_record TEXT, confidence REAL NOT NULL DEFAULT 0.5,
  status TEXT NOT NULL DEFAULT 'asserted', created_at TEXT NOT NULL DEFAULT '');
CREATE TABLE assertion(
  id TEXT PRIMARY KEY, record_id TEXT NOT NULL, subject TEXT NOT NULL, predicate TEXT NOT NULL,
  object TEXT NOT NULL, polarity INTEGER NOT NULL DEFAULT 1,
  confidence REAL NOT NULL DEFAULT 0.5, created_at TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'asserted', meta TEXT NOT NULL DEFAULT '{}');
CREATE TABLE contradiction(
  id TEXT PRIMARY KEY, subject TEXT NOT NULL, predicate TEXT NOT NULL,
  assertion_a TEXT NOT NULL, assertion_b TEXT NOT NULL, created_at TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'disputed', resolution TEXT);
CREATE TABLE memory_record(
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
  confidence REAL NOT NULL DEFAULT 0.5, status TEXT NOT NULL DEFAULT 'active',
  summary TEXT, content TEXT NOT NULL, content_hash TEXT NOT NULL DEFAULT '');
"""

NODES = [
    ("nod_model", "model", "Bubba 1.785B", ["1.785B"], "{}", "rec_a", "2024-01-01T00:00:00Z"),
    (
        "nod_fabric",
        "component",
        "Memory Fabric",
        [],
        '{"writes": true}',
        "rec_b",
        "2024-01-01T00:00:00Z",
    ),
    ("nod_store", "artifact", "Memory Store", [], "{}", "rec_c", "2024-01-01T00:00:00Z"),
]

# e1 is open, e2 expired on 2025-06-01, e3 starts on 2026-01-01.
EDGES = [
    ("edg_1", "nod_model", "nod_fabric", "uses", "2025-01-01T00:00:00Z", None),
    ("edg_2", "nod_model", "nod_store", "owns", "2025-01-01T00:00:00Z", "2025-06-01T00:00:00Z"),
    ("edg_3", "nod_fabric", "nod_store", "contains", "2026-01-01T00:00:00Z", None),
]

RECORDS = [
    ("rec_a", "semantic", "2026-12-06T02:49:38Z", "Bubba-Core-1.785B has 1,785,312,768 params"),
    ("rec_b", "semantic", "2026-12-06T02:49:38Z", "Memory Fabric persists to the store"),
    ("rec_c", "semantic", "2026-12-06T02:49:38Z", "Memory Store is SQLite"),
]


def build_store(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path))
    try:
        connection.executescript(SCHEMA)
        for node in NODES:
            connection.execute(
                "insert into graph_node(id, type, name, name_key, aliases, attributes,"
                " confidence, source_record, created_at, updated_at)"
                " values (?, ?, ?, ?, ?, ?, 0.99, ?, ?, ?)",
                (
                    node[0],
                    node[1],
                    node[2],
                    node[2].lower(),
                    json.dumps(node[3]),
                    node[4],
                    node[5],
                    node[6],
                    node[6],
                ),
            )
        for edge in EDGES:
            connection.execute(
                "insert into graph_edge(id, src, dst, relation, valid_from, valid_to,"
                " source_record, confidence, status, created_at)"
                " values (?, ?, ?, ?, ?, ?, 'rec_a', 0.9, 'asserted', '2024-01-01T00:00:00Z')",
                edge,
            )
        for record in RECORDS:
            connection.execute(
                "insert into memory_record(id, kind, created_at, updated_at, confidence,"
                " status, summary, content) values (?, ?, ?, ?, 0.9, 'active', NULL, ?)",
                (record[0], record[1], record[2], record[2], record[3]),
            )
        connection.execute(
            "insert into assertion(id, record_id, subject, predicate, object, polarity,"
            " confidence, created_at) values"
            " ('asm_a', 'rec_a', 'Bubba 1.785B', 'has_parameters', '1785312768', 1, 0.9,"
            " '2026-12-06T02:49:38Z')"
        )
        connection.execute(
            "insert into assertion(id, record_id, subject, predicate, object, polarity,"
            " confidence, created_at) values"
            " ('asm_b', 'rec_c', 'Bubba 1.785B', 'has_parameters', '154000000', -1, 0.4,"
            " '2026-12-06T02:49:38Z')"
        )
        connection.execute(
            "insert into contradiction(id, subject, predicate, assertion_a, assertion_b,"
            " created_at, status, resolution) values"
            " ('con_1', 'Bubba 1.785B', 'has_parameters', 'asm_a', 'asm_b',"
            " '2026-12-06T03:00:00Z', 'disputed', NULL)"
        )
        connection.commit()
    finally:
        connection.close()
    return path


@pytest.fixture()
def fixture_store(tmp_path, monkeypatch):
    build_store(tmp_path / "store" / "memory.sqlite3")
    monkeypatch.setattr(config, "PROJECT", tmp_path)
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    return tmp_path / "store" / "memory.sqlite3"


def client() -> TestClient:
    return TestClient(app)


# --------------------------------------------------------------------- status
def test_status_reports_counts_and_the_trainer(fixture_store):
    response = client().get("/api/internals/status")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["store"]["present"] is True
    assert body["store"]["read_only"] is True
    assert body["graph"] == {
        "nodes": 3,
        "edges": 3,
        "contradictions": 1,
        "assertions": 2,
        "records": 3,
    }
    assert body["snapshot"]["present"] is True
    assert body["views"]["graph"]["available"] is True
    # Phase 3/4 added the capture, so the J-Space tab is available now; the
    # reason says why not when it is not (a run holds the GPU, or a capture runs).
    assert body["views"]["jspace"]["available"] is True
    assert body["views"]["jspace"]["reason"]
    assert body["views"]["jspace"]["running_capture"] is False
    assert "trainer" in body
    assert body["trainer"]["active"] is None


def test_status_is_503_without_a_store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROJECT", tmp_path)
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    response = client().get("/api/internals/status")
    assert response.status_code == 503
    body = response.json()
    assert body["error"]["code"] == "http_503"
    assert "memory store not found" in body["detail"]


# ---------------------------------------------------------------------- graph
def test_graph_returns_every_edge_endpoint_in_nodes(fixture_store):
    response = client().get("/api/internals/graph")
    assert response.status_code == 200, response.text
    body = response.json()
    ids = {node["id"] for node in body["nodes"]}
    assert ids == {"nod_model", "nod_fabric", "nod_store"}
    assert len(body["edges"]) == 3
    for edge in body["edges"]:
        assert edge["src"] in ids
        assert edge["dst"] in ids
    assert body["meta"]["node_count"] == 3
    assert body["meta"]["edge_count"] == 3
    assert body["meta"]["truncated"] is False
    assert body["meta"]["shadow"] is True
    # Aliases and attributes are decoded for the page.
    model = next(node for node in body["nodes"] if node["id"] == "nod_model")
    assert model["aliases"] == ["1.785B"]
    assert model["degree"] == 2


def test_graph_type_filter_keeps_one_type(fixture_store):
    body = client().get("/api/internals/graph?types=model").json()
    assert [node["id"] for node in body["nodes"]] == ["nod_model"]
    assert body["edges"] == []
    assert body["meta"]["types"] == ["model"]


def test_graph_accepts_a_comma_separated_type_list(fixture_store):
    body = client().get("/api/internals/graph?types=model,artifact").json()
    assert {node["id"] for node in body["nodes"]} == {"nod_model", "nod_store"}
    assert [edge["id"] for edge in body["edges"]] == ["edg_2"]


def test_as_of_keeps_an_expired_edge_before_it_expires(fixture_store):
    body = client().get("/api/internals/graph?as_of=2025-03-01").json()
    assert {edge["id"] for edge in body["edges"]} == {"edg_1", "edg_2"}


def test_as_of_drops_the_edge_after_it_expired(fixture_store):
    body = client().get("/api/internals/graph?as_of=2025-07-01").json()
    assert {edge["id"] for edge in body["edges"]} == {"edg_1"}


def test_expired_false_drops_closed_edges(fixture_store):
    body = client().get("/api/internals/graph?expired=false").json()
    assert {edge["id"] for edge in body["edges"]} == {"edg_1", "edg_3"}


def test_limit_marks_the_result_truncated(fixture_store):
    body = client().get("/api/internals/graph?limit=1").json()
    assert body["meta"]["truncated"] is True
    assert body["meta"]["node_count"] == 1


def test_bad_as_of_is_400(fixture_store):
    response = client().get("/api/internals/graph?as_of=yesterday")
    assert response.status_code == 400
    assert "ISO-8601" in response.json()["detail"]


# ----------------------------------------------------------------------- node
def test_node_detail_lists_neighbours_and_records(fixture_store):
    response = client().get("/api/internals/graph/node/nod_model")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["node"]["name"] == "Bubba 1.785B"
    assert {item["edge_id"] for item in body["neighbours"]} == {"edg_1", "edg_2"}
    assert all(item["direction"] == "out" for item in body["neighbours"])
    assert any(record["id"] == "rec_a" for record in body["records"])
    assert [item["id"] for item in body["assertions"]] == ["asm_a", "asm_b"]


def test_unknown_node_is_404(fixture_store):
    response = client().get("/api/internals/graph/node/nod_missing")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "http_404"


# ------------------------------------------------------------- contradictions
def test_contradictions_join_both_assertions(fixture_store):
    body = client().get("/api/internals/contradictions").json()
    assert body["meta"]["count"] == 1
    item = body["items"][0]
    assert item["id"] == "con_1"
    assert item["a"]["object"] == "1785312768"
    assert item["b"]["polarity"] == -1
    assert body["meta"]["statuses"] == {"disputed": 1}


def test_contradictions_status_all_is_an_alias(fixture_store):
    body = client().get("/api/internals/contradictions?status=all").json()
    assert body["meta"]["count"] == 1
    assert body["meta"]["status"] == "all"


# ------------------------------------------------------------------- snapshot
def test_snapshot_post_needs_the_ui_header(fixture_store):
    assert client().post("/api/internals/snapshot").status_code == 403


def test_snapshot_post_copies_the_store(fixture_store):
    response = client().post("/api/internals/snapshot", headers={"X-TrainWebsite": "1"})
    assert response.status_code == 200, response.text
    assert response.json()["ok"] is True
    assert internals.shadow_path().is_file()


# ------------------------------------------------------------------- safety
def test_the_fixture_store_is_untouched_by_every_route(fixture_store):
    before = fixture_store.stat()
    for path in (
        "/api/internals/status",
        "/api/internals/graph",
        "/api/internals/graph?types=model&as_of=2025-03-01",
        "/api/internals/graph/node/nod_model",
        "/api/internals/contradictions",
    ):
        assert client().get(path).status_code == 200, path
    client().post("/api/internals/snapshot", headers={"X-TrainWebsite": "1"})
    after = fixture_store.stat()
    assert after.st_size == before.st_size
    assert after.st_mtime_ns == before.st_mtime_ns
    assert not fixture_store.with_name(fixture_store.name + "-wal").exists()
    assert not fixture_store.with_name(fixture_store.name + "-shm").exists()
