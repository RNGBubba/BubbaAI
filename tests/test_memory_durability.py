"""Durability, retention and graph-consistency tests for the memory store.

Each test covers one finding from the audit register: ML-11, ML-12, ML-14,
ML-17/GR-04/GR-13, ML-19, ML-20, GR-14, GK-02, GK-05 and AI-27.
"""

from __future__ import annotations

import os
import sqlite3
import time
from dataclasses import replace
from pathlib import Path

import pytest

from bubba.cognition.memory.api import MemoryFabric
from bubba.cognition.memory.config import MemoryConfig
from bubba.cognition.memory.consolidation import PassLock
from bubba.cognition.memory.db import SCHEMA_PATH, connect, migrate, schema_version
from bubba.config import ProjectPaths


def make_fabric(root: Path, **overrides) -> MemoryFabric:
    config = MemoryConfig.from_paths(ProjectPaths.from_env(root))
    if overrides:
        config = replace(config, **overrides)
    return MemoryFabric(config)


def raw_files(root: Path) -> list[Path]:
    return [path for path in (root / "store" / "raw").rglob("*") if path.is_file()]


# -- ML-14: schema version and migrations -----------------------------------


def test_schema_version_is_recorded_and_a_reopen_is_a_noop(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.sqlite3"
    connection = connect(db_path)
    try:
        assert schema_version(connection) == 1
        row = connection.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        assert row["value"] == "1"
    finally:
        connection.close()

    again = connect(db_path)
    try:
        assert schema_version(again) == 1
    finally:
        again.close()


def test_a_store_without_a_version_upgrades_in_place(tmp_path: Path) -> None:
    db_path = tmp_path / "old.sqlite3"
    connection = sqlite3.connect(str(db_path), isolation_level=None)
    connection.row_factory = sqlite3.Row
    try:
        connection.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        connection.execute("INSERT INTO meta(key, value) VALUES ('keep', 'yes')")
        assert schema_version(connection) == 0

        assert migrate(connection) == 1
        assert schema_version(connection) == 1
        kept = connection.execute("SELECT value FROM meta WHERE key = 'keep'").fetchone()
        assert kept["value"] == "yes"
        # A second migration is a no-op, not an error.
        assert migrate(connection) == 1
    finally:
        connection.close()


# -- ML-11: no orphan raw blob after a rollback ------------------------------


def test_a_rolled_back_observe_leaves_no_raw_blob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fabric = make_fabric(tmp_path)
    try:

        def boom(*args, **kwargs):
            raise RuntimeError("forced failure after the raw write")

        monkeypatch.setattr(fabric.records, "create", boom)
        with pytest.raises(RuntimeError):
            fabric.observe("A record that must not survive the rollback.", kind="semantic")

        count = fabric.con.execute("SELECT COUNT(*) AS n FROM raw_blob").fetchone()["n"]
        assert count == 0
        assert raw_files(tmp_path) == []
    finally:
        fabric.close()


# -- ML-12: a nested transaction is a savepoint ------------------------------


def test_a_nested_transaction_is_a_savepoint(tmp_path: Path) -> None:
    fabric = make_fabric(tmp_path)
    try:
        with fabric.transaction():
            fabric.observe("Outer record survives the inner rollback.", kind="semantic")
            with pytest.raises(RuntimeError):
                with fabric.transaction():
                    fabric.observe("Inner record is rolled back.", kind="semantic")
                    raise RuntimeError("inner failure")

        texts = [record["content"] for record in fabric.records.list_records(limit=20)]
        assert any("Outer record" in text for text in texts)
        assert not any("Inner record" in text for text in texts)
    finally:
        fabric.close()


# -- ML-17 / GR-04 / GR-13: pack retention and read-only retrieval -----------


def test_persist_false_writes_no_pack_and_no_access_bump(tmp_path: Path) -> None:
    fabric = make_fabric(tmp_path)
    try:
        fabric.observe("Alpha beta gamma delta.", kind="semantic")
        before = fabric.con.execute("SELECT COUNT(*) AS n FROM evidence_pack").fetchone()["n"]

        pack = fabric.pack("alpha", persist=False)
        assert pack.items

        after = fabric.con.execute("SELECT COUNT(*) AS n FROM evidence_pack").fetchone()["n"]
        assert after == before
        access = fabric.con.execute(
            "SELECT COALESCE(SUM(access_count), 0) AS n FROM memory_record"
        ).fetchone()["n"]
        assert access == 0

        fabric.pack("alpha")
        assert (
            fabric.con.execute("SELECT COUNT(*) AS n FROM evidence_pack").fetchone()["n"]
            == before + 1
        )
    finally:
        fabric.close()


def test_pruning_keeps_the_newest_packs(tmp_path: Path) -> None:
    fabric = make_fabric(tmp_path, evidence_pack_retention=3)
    try:
        fabric.observe("Prune me please.", kind="semantic")
        for _ in range(6):
            fabric.pack("prune")
        assert fabric.con.execute("SELECT COUNT(*) AS n FROM evidence_pack").fetchone()["n"] == 6

        removed = fabric.prune_evidence_packs()
        assert removed == 3
        assert fabric.con.execute("SELECT COUNT(*) AS n FROM evidence_pack").fetchone()["n"] == 3
    finally:
        fabric.close()


def test_a_comparison_writes_no_pack_rows(tmp_path: Path) -> None:
    fabric = make_fabric(tmp_path)
    try:
        fabric.observe("Compare both retrievers on this sentence.", kind="semantic")
        fabric.graphrag.compare("compare")
        assert fabric.con.execute("SELECT COUNT(*) AS n FROM evidence_pack").fetchone()["n"] == 0
    finally:
        fabric.close()


# -- ML-19: idle sessions are closed and promoted ----------------------------


def test_an_idle_session_is_closed_and_its_working_memory_promoted(tmp_path: Path) -> None:
    fabric = make_fabric(tmp_path, session_idle_seconds=1)
    try:
        session = fabric.start_session(label="agent")
        fabric.put_working(session, "goal", "finish the audit")
        fabric.con.execute(
            "UPDATE session SET started_at = ? WHERE id = ?",
            ("2000-01-01T00:00:00Z", session),
        )

        report = fabric.pass_("test")

        assert report["stats"]["sessions_closed"] >= 1
        assert report["stats"]["working_promoted"] >= 1
        assert fabric.records.session(session)["status"] == "ended"
        assert fabric.working(session) == {}
    finally:
        fabric.close()


# -- ML-20: the pass lock can be renewed -------------------------------------


def test_the_pass_lock_can_be_renewed(tmp_path: Path) -> None:
    lock = PassLock(tmp_path, stale_seconds=1)
    with lock:
        old = time.time() - 10
        os.utime(lock.path, (old, old))
        lock.renew()
        assert time.time() - lock.path.stat().st_mtime < 1
        with pytest.raises(RuntimeError):
            with PassLock(tmp_path, stale_seconds=1):
                pass
    assert not lock.path.exists()


# -- GR-14: one vector index per fabric --------------------------------------


def test_one_vector_index_per_fabric(tmp_path: Path) -> None:
    fabric = make_fabric(tmp_path)
    try:
        assert fabric.retriever.vector_index is fabric.vector
    finally:
        fabric.close()


# -- GK-02: a resolved contradiction closes the losing edge ------------------


def test_resolving_a_contradiction_closes_the_losing_edge(tmp_path: Path) -> None:
    fabric = make_fabric(tmp_path)
    try:
        fabric.observe(
            "The sky is blue.",
            kind="semantic",
            facts=[{"subject": "sky", "predicate": "is", "object": "blue", "polarity": 1}],
        )
        fabric.observe(
            "The sky is not blue.",
            kind="semantic",
            facts=[{"subject": "sky", "predicate": "is", "object": "blue", "polarity": -1}],
        )
        fabric.pass_("test")

        open_items = fabric.contradictions()
        assert open_items, "the two opposite facts must contradict"
        item = open_items[0]
        result = fabric.resolve_contradiction(
            item["id"], "blue is correct", winner=item["assertion_a"]
        )

        assert result["edges_contradicted"] >= 1
        statuses = {
            row["status"] for row in fabric.con.execute("SELECT status FROM graph_edge").fetchall()
        }
        assert "contradicted" in statuses
    finally:
        fabric.close()


# -- GK-05: a duplicate observation still ingests its claims ----------------


def test_a_duplicate_observation_still_adds_its_entities(tmp_path: Path) -> None:
    fabric = make_fabric(tmp_path)
    try:
        fabric.observe(
            "The same sentence, twice.",
            kind="semantic",
            entities=[{"type": "concept", "name": "Alpha"}],
        )
        second = fabric.observe(
            "The same sentence, twice.",
            kind="semantic",
            entities=[{"type": "concept", "name": "Beta"}],
        )

        assert second["duplicate"] is True
        assert second["nodes"], "the new entity must be ingested"
        assert fabric.graph.resolve("Beta", "concept") is not None
    finally:
        fabric.close()


# -- AI-27: truncation uses characters, not a chars-times-four tautology -----


def test_a_long_record_is_truncated_to_the_per_item_limit(tmp_path: Path) -> None:
    fabric = make_fabric(tmp_path)
    try:
        fabric.observe("word " * 4000, kind="semantic")
        pack = fabric.pack("word", persist=False)
        assert pack.items
        assert pack.items[0].truncated is True
        assert len(pack.items[0].quote) <= 8001
    finally:
        fabric.close()
