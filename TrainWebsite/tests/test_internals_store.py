"""Tests for the read-only memory-store views (internals Phase 0).

Every test builds its own WAL store under ``tmp_path`` and points
``config.PROJECT``/``config.DATA`` at it. Nothing here reads the real
``store/`` or the real ``data/`` folder.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

import pytest

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import config, internals  # noqa: E402

SCHEMA = """
CREATE TABLE graph_node(
  id TEXT PRIMARY KEY, type TEXT NOT NULL, name TEXT NOT NULL,
  name_key TEXT NOT NULL, aliases TEXT NOT NULL DEFAULT '[]',
  attributes TEXT NOT NULL DEFAULT '{}', confidence REAL NOT NULL DEFAULT 0.5,
  source_record TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE graph_edge(
  id TEXT PRIMARY KEY, src TEXT NOT NULL, dst TEXT NOT NULL, relation TEXT NOT NULL,
  qualifiers TEXT NOT NULL DEFAULT '{}', valid_from TEXT, valid_to TEXT,
  source_record TEXT, confidence REAL NOT NULL DEFAULT 0.5,
  status TEXT NOT NULL DEFAULT 'asserted', created_at TEXT NOT NULL
);
CREATE TABLE assertion(
  id TEXT PRIMARY KEY, record_id TEXT NOT NULL, subject TEXT NOT NULL,
  predicate TEXT NOT NULL, object TEXT NOT NULL, polarity INTEGER NOT NULL DEFAULT 1,
  confidence REAL NOT NULL DEFAULT 0.5, created_at TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'asserted', meta TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE contradiction(
  id TEXT PRIMARY KEY, subject TEXT NOT NULL, predicate TEXT NOT NULL,
  assertion_a TEXT NOT NULL, assertion_b TEXT NOT NULL, created_at TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'disputed', resolution TEXT
);
CREATE TABLE memory_record(
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL, confidence REAL NOT NULL DEFAULT 0.5,
  status TEXT NOT NULL DEFAULT 'active', summary TEXT, content TEXT NOT NULL
);
"""

LONG = "x" * 500


def _write(connection: sqlite3.Connection, sql: str, rows: list[tuple]) -> None:
    connection.executemany(sql, rows)


@pytest.fixture()
def store(tmp_path, monkeypatch):
    """A WAL store with 3 nodes, 2 edges, 3 assertions and 2 contradictions.

    The writer connection stays open for the whole test, so the ``-wal`` and
    ``-shm`` files exist on disk and the copy path is exercised for real.
    """

    project = tmp_path / "project"
    (project / "store").mkdir(parents=True)
    database = project / "store" / "memory.sqlite3"
    writer = sqlite3.connect(str(database))
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("PRAGMA wal_autocheckpoint=0")
    writer.executescript(SCHEMA)
    _write(
        writer,
        "insert into graph_node values (?,?,?,?,?,?,?,?,?,?)",
        [
            (
                "nod_alpha",
                "model",
                "Alpha",
                "alpha",
                json.dumps(["A1"]),
                json.dumps({"width": 10}),
                0.9,
                "rec_a",
                "2026-01-01T00:00:00Z",
                "2026-01-01T00:00:00Z",
            ),
            (
                "nod_beta",
                "component",
                "Beta",
                "beta",
                "[]",
                "{}",
                0.7,
                "rec_b",
                "2026-02-01T00:00:00Z",
                "2026-02-01T00:00:00Z",
            ),
            (
                "nod_gamma",
                "technology",
                "Gamma",
                "gamma",
                "[]",
                "{}",
                0.5,
                None,
                "2026-12-01T00:00:00Z",
                "2026-12-01T00:00:00Z",
            ),
        ],
    )
    _write(
        writer,
        "insert into graph_edge values (?,?,?,?,?,?,?,?,?,?,?)",
        [
            (
                "edg_open",
                "nod_alpha",
                "nod_beta",
                "uses",
                "{}",
                "2026-02-01T00:00:00Z",
                None,
                "rec_b",
                0.8,
                "asserted",
                "2026-02-01T00:00:00Z",
            ),
            (
                "edg_closed",
                "nod_beta",
                "nod_alpha",
                "depends_on",
                "{}",
                "2026-02-01T00:00:00Z",
                "2026-05-01T00:00:00Z",
                "rec_c",
                0.6,
                "asserted",
                "2026-02-01T00:00:00Z",
            ),
        ],
    )
    _write(
        writer,
        "insert into assertion values (?,?,?,?,?,?,?,?,?,?)",
        [
            (
                "asy_1",
                "rec_a",
                "Alpha",
                "has_width",
                "10",
                1,
                0.9,
                "2026-03-01T00:00:00Z",
                "asserted",
                "{}",
            ),
            (
                "asy_2",
                "rec_b",
                "Alpha",
                "has_width",
                "11",
                0,
                0.6,
                "2026-03-02T00:00:00Z",
                "asserted",
                "{}",
            ),
            (
                "asy_3",
                "rec_c",
                "Beta",
                "is_a",
                "component",
                1,
                0.8,
                "2026-03-01T00:00:00Z",
                "asserted",
                "{}",
            ),
        ],
    )
    _write(
        writer,
        "insert into contradiction values (?,?,?,?,?,?,?,?)",
        [
            (
                "con_1",
                "Alpha",
                "has_width",
                "asy_1",
                "asy_2",
                "2026-03-03T00:00:00Z",
                "disputed",
                None,
            ),
            (
                "con_2",
                "Beta",
                "is_a",
                "asy_3",
                "asy_1",
                "2026-03-04T00:00:00Z",
                "resolved",
                "kept asy_3",
            ),
        ],
    )
    _write(
        writer,
        "insert into memory_record values (?,?,?,?,?,?,?,?)",
        [
            (
                "rec_a",
                "semantic",
                "2026-01-01T00:00:00Z",
                "2026-01-01T00:00:00Z",
                0.9,
                "active",
                "the model",
                LONG,
            ),
            (
                "rec_b",
                "semantic",
                "2026-02-01T00:00:00Z",
                "2026-02-01T00:00:00Z",
                0.7,
                "active",
                "a part",
                "short",
            ),
            (
                "rec_c",
                "episodic",
                "2026-02-02T00:00:00Z",
                "2026-02-02T00:00:00Z",
                0.6,
                "active",
                "a note",
                "note",
            ),
        ],
    )
    writer.commit()

    monkeypatch.setattr(config, "PROJECT", project)
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    yield database
    writer.close()


def _snapshot(database: Path) -> dict[str, tuple[int, int] | None]:
    parent = database.parent
    seen: dict[str, tuple[int, int] | None] = {}
    for name in ("memory.sqlite3", "memory.sqlite3-wal", "memory.sqlite3-shm"):
        path = parent / name
        try:
            stat = path.stat()
        except OSError:
            seen[name] = None
        else:
            seen[name] = (int(stat.st_size), int(stat.st_mtime_ns))
    return seen


def _names(database: Path) -> set[str]:
    return {path.name for path in database.parent.iterdir()}


# ------------------------------------------------------------------ snapshot
def test_refresh_leaves_every_source_file_untouched(store):
    before = _snapshot(store)
    before_names = _names(store)

    payload = internals.refresh()

    assert payload["ok"] is True
    assert payload["method"] == "copy"
    assert payload["source_bytes"] > 0
    assert payload["source_path"] in {"store/memory.sqlite3", str(store.as_posix())}
    assert _snapshot(store) == before
    assert _names(store) == before_names
    # The WAL held every committed row, so a copy that dropped it would be empty.
    shadow = internals.shadow_path()
    connection = sqlite3.connect(str(shadow))
    try:
        assert connection.execute("select count(*) from graph_node").fetchone()[0] == 3
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    finally:
        connection.close()
    assert not shadow.with_name(shadow.name + "-wal").exists()


def test_refresh_without_a_store_raises(store, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PROJECT", tmp_path / "nowhere")
    with pytest.raises(FileNotFoundError):
        internals.refresh()


def test_the_shadow_opens_read_only(store):
    internals.ensure_shadow()
    with internals._connect() as connection:
        assert connection.execute("PRAGMA query_only").fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError):
            connection.execute("insert into graph_node (id) values ('nod_new')")


def test_ensure_shadow_reuses_a_fresh_copy_and_refreshes_an_old_one(store):
    first = internals.ensure_shadow()
    taken = internals.snapshot_info()["taken_at"]
    assert first == internals.shadow_path()

    again = internals.ensure_shadow()
    assert again == first
    assert internals.snapshot_info()["taken_at"] == taken

    time.sleep(0.05)
    internals.ensure_shadow(max_age=-1.0)
    assert internals.snapshot_info()["present"] is True
    changed = json.loads((internals.shadow_dir() / "snapshot.json").read_text(encoding="utf-8"))
    assert changed["taken_epoch"] > 0


def test_ensure_shadow_creates_a_missing_copy(store):
    assert not internals.shadow_path().exists()
    path = internals.ensure_shadow()
    assert path.is_file()
    assert internals.snapshot_info()["present"] is True


# --------------------------------------------------------------------- graph
def test_graph_reports_every_node_and_edge_with_degrees(store):
    data = internals.graph()
    nodes = {node["id"]: node for node in data["nodes"]}
    assert set(nodes) == {"nod_alpha", "nod_beta", "nod_gamma"}
    assert {edge["id"] for edge in data["edges"]} == {"edg_open", "edg_closed"}
    for edge in data["edges"]:
        assert edge["src"] in nodes and edge["dst"] in nodes
    assert nodes["nod_alpha"]["degree"] == 2
    assert nodes["nod_gamma"]["degree"] == 0
    assert nodes["nod_alpha"]["aliases"] == ["A1"]
    assert nodes["nod_alpha"]["attributes"] == {"width": 10}
    assert data["meta"]["node_count"] == 3
    assert data["meta"]["edge_count"] == 2
    assert data["meta"]["truncated"] is False
    assert data["meta"]["types"] == ["component", "model", "technology"]


def test_graph_as_of_drops_an_expired_edge_and_a_later_node(store):
    later = internals.graph(as_of="2026-07-01T00:00:00Z")
    assert {node["id"] for node in later["nodes"]} == {"nod_alpha", "nod_beta"}
    assert {edge["id"] for edge in later["edges"]} == {"edg_open"}

    earlier = internals.graph(as_of="2026-03-01T00:00:00Z")
    assert {edge["id"] for edge in earlier["edges"]} == {"edg_open", "edg_closed"}


def test_graph_can_hide_expired_edges(store):
    live = internals.graph(include_expired=False)
    assert {edge["id"] for edge in live["edges"]} == {"edg_open"}
    closed = next(edge for edge in internals.graph()["edges"] if edge["id"] == "edg_closed")
    assert closed["valid_to"] == "2026-05-01T00:00:00Z"


def test_graph_types_filter_keeps_only_those_types(store):
    data = internals.graph(types=["model"])
    assert [node["id"] for node in data["nodes"]] == ["nod_alpha"]
    assert data["edges"] == []
    assert data["meta"]["matching_node_count"] == 1
    assert data["meta"]["total_node_count"] == 3


def test_graph_limit_keeps_room_for_edges_and_sets_the_flag(store):
    data = internals.graph(limit=4)
    counts = data["meta"]
    # The budget is not spent on nodes alone: a graph with no edges is useless.
    assert counts["node_count"] + counts["edge_count"] <= 4
    assert counts["node_count"] >= 1
    assert counts["edge_count"] >= 1
    assert counts["truncated"] is True
    assert counts["matching_node_count"] == 3
    assert counts["total_edge_count"] == 2

    tight = internals.graph(limit=2)
    assert tight["meta"]["node_count"] == 1
    assert tight["meta"]["edge_count"] == 0
    assert tight["meta"]["truncated"] is True


# ------------------------------------------------------------------- as_of
def test_as_of_date_only_covers_that_day(store):
    # A text comparison puts "2026-02-01T00:00:00Z" after "2026-02-15" because
    # "T" sorts above "5", so this used to return an empty graph.
    data = internals.graph(as_of="2026-02-15")
    assert {node["id"] for node in data["nodes"]} == {"nod_alpha", "nod_beta"}
    assert {edge["id"] for edge in data["edges"]} == {"edg_open", "edg_closed"}


def test_as_of_offset_is_read_as_the_instant_it_names(store):
    # 02:00+02:00 is 00:00Z, the exact start of both edges.
    data = internals.graph(as_of="2026-02-01T02:00:00+02:00")
    assert {node["id"] for node in data["nodes"]} == {"nod_alpha", "nod_beta"}
    assert {edge["id"] for edge in data["edges"]} == {"edg_open", "edg_closed"}


def test_parse_stamp_normalises_and_rejects():
    assert internals.parse_stamp("2026-12-08") == internals.datetime(
        2026, 12, 8, tzinfo=internals.timezone.utc
    )
    assert internals.parse_stamp("2026-12-08T10:00:00+02:00") == internals.datetime(
        2026, 12, 8, 8, tzinfo=internals.timezone.utc
    )
    assert internals.parse_stamp("  ") is None
    with pytest.raises(ValueError):
        internals.parse_stamp("not a date")


# --------------------------------------------------------------- node detail
def test_node_detail_returns_neighbours_records_and_assertions(store):
    detail = internals.node_detail("nod_alpha")
    assert detail["node"]["name"] == "Alpha"
    assert detail["node"]["source_record"] == "rec_a"
    directions = {item["edge_id"]: item["direction"] for item in detail["neighbours"]}
    assert directions == {"edg_open": "out", "edg_closed": "in"}
    assert all(item["name"] == "Beta" for item in detail["neighbours"])
    assert {record["id"] for record in detail["records"]} == {"rec_a", "rec_b", "rec_c"}
    long_record = next(record for record in detail["records"] if record["id"] == "rec_a")
    assert long_record["content_length"] == 500
    assert long_record["excerpt"].endswith("…")
    assert {item["id"] for item in detail["assertions"]} == {"asy_1", "asy_2"}
    assert detail["meta"]["neighbour_count"] == 2


def test_node_detail_refuses_an_unknown_or_unsafe_id(store):
    with pytest.raises(LookupError):
        internals.node_detail("nod_missing")
    for bad in ("../x", "", "a/b", "x" * 200):
        with pytest.raises(LookupError):
            internals.node_detail(bad)


# ------------------------------------------------------------ contradictions
def test_contradictions_join_both_assertions(store):
    data = internals.contradictions()
    assert data["meta"]["count"] == 1
    assert data["items"][0]["id"] == "con_1"
    assert data["items"][0]["a"]["id"] == "asy_1"
    assert data["items"][0]["b"]["id"] == "asy_2"
    assert data["items"][0]["a"]["object"] == "10"
    assert data["meta"]["statuses"] == {"disputed": 1, "resolved": 1}


def test_contradictions_all_and_unknown_status(store):
    everything = internals.contradictions(status="all")
    assert {item["id"] for item in everything["items"]} == {"con_1", "con_2"}
    nothing = internals.contradictions(status="settled")
    assert nothing["items"] == []
    assert nothing["meta"]["count"] == 0
    assert nothing["meta"]["statuses"] == {"disputed": 1, "resolved": 1}


# -------------------------------------------------------------------- status
def test_status_counts_match_the_store_and_names_the_empty_views(store):
    before = _snapshot(store)
    payload = internals.status()
    assert _snapshot(store) == before
    assert payload["error"] is None
    assert payload["store"]["present"] is True
    assert payload["store"]["bytes"] > 0
    assert payload["store"]["read_only"] is True
    assert payload["graph"] == {
        "nodes": 3,
        "edges": 2,
        "contradictions": 2,
        "assertions": 3,
        "records": 3,
    }
    assert payload["snapshot"]["present"] is True
    assert payload["views"]["graph"] == {"available": True, "reason": ""}
    assert payload["views"]["jspace"]["available"] is False
    assert "Phase 3" in payload["views"]["jspace"]["reason"]
    # Phase 2: a trace only reads a copy, so this view is available here.
    assert payload["views"]["rag"]["available"] is True


def test_status_without_a_store_reports_the_reason(store, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PROJECT", tmp_path / "nowhere")
    payload = internals.status()
    assert payload["store"]["present"] is False
    assert "not found" in (payload["error"] or "")
    assert payload["views"]["graph"]["available"] is False
