"""A backup copy must carry the last WAL frames (N-R-03)."""

from __future__ import annotations

import sqlite3
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:  # the script imports `_bootstrap` by name
    sys.path.insert(0, str(ROOT / "scripts"))

from backup_memory import backup, verify  # noqa: E402


@pytest.fixture
def wal_store(tmp_path: Path) -> Iterator[Path]:
    """A store whose newest rows sit in the WAL, not in the main file."""

    store = tmp_path / "store"
    store.mkdir()
    connection = sqlite3.connect(store / "memory.sqlite3")
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA wal_autocheckpoint=0")
    connection.execute("CREATE TABLE record (id INTEGER PRIMARY KEY, body TEXT)")
    connection.executemany("INSERT INTO record (body) VALUES (?)", [("a",), ("b",), ("c",)])
    connection.commit()  # committed, but deliberately left in the -wal file
    try:
        # The open connection keeps the frames in the WAL while the backup reads.
        yield store
    finally:
        connection.close()


def test_a_backup_carries_the_wal_frames_and_leaves_no_wal(tmp_path: Path, wal_store: Path) -> None:
    wal = wal_store / "memory.sqlite3-wal"
    assert wal.is_file() and wal.stat().st_size > 0, "the fixture must leave WAL frames"

    payload = backup(wal_store, tmp_path / "backups", stamp="test")

    copy = Path(payload["database"])
    assert payload["tables"]["record"] == 3, payload
    assert payload["source_tables"]["record"] == 3, payload
    assert not payload["wal_left_behind"], payload
    assert not Path(str(copy) + "-wal").exists()
    assert not Path(str(copy) + "-shm").exists()
    # A read would create -wal/-shm if the copy were still in WAL mode, so read
    # it first and check again: the reviewer of N-R-03 asked for this.
    reader = sqlite3.connect(str(copy))
    try:
        assert reader.execute("select count(*) from record").fetchone()[0] == 3
    finally:
        reader.close()
    assert not Path(str(copy) + "-wal").exists()
    assert not Path(str(copy) + "-shm").exists()

    result = verify(copy, source=wal_store / "memory.sqlite3")
    assert result["ok"], result
    assert result["tables"]["record"] == 3


def test_verify_fails_when_the_copy_lost_rows(tmp_path: Path, wal_store: Path) -> None:
    payload = backup(wal_store, tmp_path / "backups", stamp="test")
    copy = Path(payload["database"])

    # Simulate the old defect: a copy that does not match the source.
    connection = sqlite3.connect(copy)
    connection.execute("DELETE FROM record WHERE id = 1")
    connection.commit()
    connection.close()

    result = verify(copy, source=wal_store / "memory.sqlite3")

    assert not result["ok"], result
    assert any("rows" in problem for problem in result["problems"]), result
