"""N-ML-02: a stale embedder shard is reported at open and can be retired safely."""

from __future__ import annotations

import logging
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from bubba.cognition.memory.api import MemoryFabric
from bubba.cognition.memory.config import MemoryConfig
from bubba.cognition.memory.embeddings import VectorIndex
from bubba.config import ProjectPaths

ROOT = Path(__file__).resolve().parents[1]
OLD = "hashing-1024"
ACTIVE = "hashing-1024-v3"


@pytest.fixture()
def store(tmp_path: Path) -> Path:
    fabric = MemoryFabric(MemoryConfig.from_paths(ProjectPaths.from_env(tmp_path)))
    fabric.close()
    return tmp_path / "store"


def _add_vector_row(root: Path, model: str, record_id: str) -> None:
    con = sqlite3.connect(root / "memory.sqlite3")
    try:
        con.execute(
            "INSERT OR REPLACE INTO vector_entry"
            "(model, record_id, content_hash, dim, row, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (model, record_id, "h" * 64, 1024, 0, "2026-01-01T00:00:00Z"),
        )
        con.commit()
    finally:
        con.close()


def _add_shard_dir(root: Path, model: str) -> Path:
    folder = root / "vectors" / model
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "vectors.f32").write_bytes(b"\0" * 4096)
    (folder / "meta.json").write_text(f'{{"model": "{model}", "dim": 1024}}', encoding="utf-8")
    return folder


def _open_index(root: Path, caplog: pytest.LogCaptureFixture) -> list[str]:
    con = sqlite3.connect(root / "memory.sqlite3")
    try:
        with caplog.at_level(logging.WARNING, logger="memory.embeddings"):
            VectorIndex(root, con, ACTIVE, 1024)
    finally:
        con.close()
    return [record.message for record in caplog.records]


def test_opening_a_store_whose_vectors_are_old_warns(store: Path, caplog) -> None:
    _add_vector_row(store, OLD, "rec_" + "a" * 12)
    _add_shard_dir(store, OLD)

    messages = _open_index(store, caplog)

    joined = " ".join(messages)
    assert OLD in joined, messages
    assert ACTIVE in joined, messages
    assert "1" in joined, messages  # the row count


def test_opening_a_store_that_has_active_vectors_is_quiet(store: Path, caplog) -> None:
    _add_vector_row(store, OLD, "rec_" + "b" * 12)
    _add_vector_row(store, ACTIVE, "rec_" + "c" * 12)
    _add_shard_dir(store, OLD)

    messages = _open_index(store, caplog)

    assert not any("no vectors for the active embedder" in message for message in messages)


def test_retire_script_is_a_dry_run_by_default(store: Path) -> None:
    folder = _add_shard_dir(store, OLD)

    result = subprocess.run(
        [
            sys.executable,
            "scripts/retire_embedder_shard.py",
            "--store",
            str(store),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "dry run" in (result.stdout + result.stderr).lower()
    assert OLD in result.stdout
    assert folder.is_dir(), "a dry run must not delete anything"
    assert (folder / "vectors.f32").is_file()


def test_retire_script_refuses_the_live_store() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/retire_embedder_shard.py", "--store", "store"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )

    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "copy" in output.lower(), output
