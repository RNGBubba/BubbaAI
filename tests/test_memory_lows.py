"""Tests for the memory lows closed in the final run.

One test per finding: ML-08, ML-18, ML-23, ML-26, ML-27, ML-30, GR-12, AI-14.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

from bubba.cognition.memory.api import MemoryFabric
from bubba.cognition.memory.config import MemoryConfig
from bubba.cognition.memory.embeddings import HashingEmbedder, VectorIndex, get_embedder
from bubba.cognition.memory.vault_mirror import CONTENT_END, CONTENT_START
from bubba.config import ProjectPaths


@pytest.fixture()
def fabric():
    root = Path(tempfile.mkdtemp(prefix="bubba-memory-lows-"))
    instance = MemoryFabric(MemoryConfig.from_paths(ProjectPaths.from_env(root)))
    try:
        yield instance
    finally:
        instance.close()
        shutil.rmtree(root, ignore_errors=True)


def _note_path(fabric: MemoryFabric, record_id: str) -> Path:
    record = fabric.records.require(record_id)
    stem = fabric.vault._memory_stem(record)
    return fabric.config.vault / "01-Memory" / f"{stem}.md"


def test_ml08_a_vault_edit_refreshes_the_vector(fabric: MemoryFabric) -> None:
    record_id = fabric.observe(
        "The memory store keeps vectors in an append-only shard.",
        kind="semantic",
        summary="Vectors live in a shard",
    )["record_id"]
    fabric.pass_(reason="seed vault")
    note = _note_path(fabric, record_id)
    text = note.read_text(encoding="utf-8")
    start = text.index(CONTENT_START) + len(CONTENT_START)
    end = text.index(CONTENT_END)
    edited = text[:start] + "\n> The vault now says vectors refresh on edit.\n" + text[end:]
    note.write_text(edited, encoding="utf-8")

    assert fabric.vault.import_edits() == 1

    record = fabric.records.require(record_id)
    row = fabric.con.execute(
        "SELECT content_hash FROM vector_entry WHERE record_id = ?", (record_id,)
    ).fetchone()
    assert "refresh on edit" in record["content"]
    assert row is not None
    assert row["content_hash"] == record["content_hash"]


def test_ml18_a_near_duplicate_is_marked(fabric: MemoryFabric) -> None:
    first = fabric.observe(
        "The scheduler runs one pass at a time and writes a heartbeat file.",
        kind="semantic",
        summary="One pass at a time",
    )["record_id"]
    second = fabric.observe(
        "The scheduler runs one pass at a time and writes a heartbeat file today.",
        kind="semantic",
        summary="One pass at a time today",
    )["record_id"]

    meta = fabric.records.require(second)["meta"]
    assert meta.get("near_duplicate_of") == first
    assert meta.get("near_duplicate_similarity", 0.0) >= 0.9


def test_ml23_rebuild_restores_a_corrupt_shard(tmp_path: Path) -> None:
    from bubba.cognition.memory import db

    connection = db.connect(tmp_path / "memory.sqlite3")
    try:
        index = VectorIndex(tmp_path, connection, get_embedder().name, get_embedder().dim)
        index.path.write_bytes(b"\x00" * 13)  # a partial row, not a multiple of dim*4
        result = index.rebuild(
            [
                ("rec_a", "alpha beta gamma"),
                ("rec_b", "delta epsilon zeta"),
            ]
        )
        assert result["rows"] == 2
        assert index._row_count() == 2
        rows = connection.execute("SELECT COUNT(*) AS n FROM vector_entry").fetchone()["n"]
        assert rows == 2
        hits = index.search(np.asarray(get_embedder().embed(["alpha beta gamma"])[0]), limit=2)
        assert hits[0][0] == "rec_a"
    finally:
        connection.close()


def test_ml26_get_many_uses_two_queries(fabric: MemoryFabric) -> None:
    ids = [
        fabric.observe(f"Record number {number} about the memory index.", kind="semantic")[
            "record_id"
        ]
        for number in range(5)
    ]
    statements: list[str] = []
    fabric.con.set_trace_callback(statements.append)
    try:
        fetched = fabric.records.get_many(ids)
    finally:
        fabric.con.set_trace_callback(None)

    assert len(fetched) == 5
    assert len(statements) == 2, statements


def test_ml27_notes_and_project_documents_are_counted_apart(fabric: MemoryFabric) -> None:
    fabric.observe("A record that becomes one memory note.", kind="semantic")
    fabric.pass_(reason="vault")

    project = fabric.config.vault / "05-Project"
    project.mkdir(parents=True, exist_ok=True)
    (project / "a-project-document.md").write_text("# doc\n", encoding="utf-8")

    notes = fabric.vault.note_count()
    project_docs = fabric.vault.project_document_count()
    total = sum(1 for _ in fabric.config.vault.rglob("*.md"))
    # The record note plus the automatic session summary, and not the project copy.
    assert notes == 2
    assert project_docs == 1
    # Index and pass notes are neither memory notes nor project documents.
    assert notes + project_docs < total


def test_ml30_report_path_uses_forward_slashes(fabric: MemoryFabric) -> None:
    report = fabric.pass_(reason="path check")
    assert "\\" not in report["stats"]["report"]
    row = fabric.con.execute("SELECT report_path FROM pass_run ORDER BY id DESC LIMIT 1").fetchone()
    assert "\\" not in row["report_path"]


def test_gr12_shingles_every_three_gram_and_caps_loudly() -> None:
    embedder = HashingEmbedder()
    assert embedder.name.endswith("-v3")
    features = embedder._features("abcdef")
    shingles = [key for key in features if key.startswith("c:")]
    assert len(shingles) == 4  # abc, bcd, cde, def

    long_text = "word " * 12_000  # 60,000 characters, above the 24,000 cap
    capped = embedder._features(long_text)
    assert len([key for key in capped if key.startswith("c:")]) <= 24_000


def test_ml28_the_heartbeat_has_a_reader(tmp_path: Path) -> None:
    from bubba.cognition.memory.daemon import heartbeat_status

    assert heartbeat_status(tmp_path) is None
    beat = tmp_path / "daemon.json"
    beat.write_text('{"status": "ok", "pass": 3}', encoding="utf-8")
    payload = heartbeat_status(tmp_path)
    assert payload is not None
    assert payload["status"] == "ok"
    assert payload["age_seconds"] >= 0.0


def test_ai14_semantic_embedder_is_refused_until_registered() -> None:
    with pytest.raises(KeyError) as caught:
        get_embedder("semantic")
    assert "not configured" in str(caught.value)
