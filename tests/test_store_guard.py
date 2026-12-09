"""The live memory store must never be opened read-write by a test.

``store/memory.sqlite3`` is the owner's data. Every test here works on a copy.
The byte-identical test proves that the query verbs and the retrieval read path
do not change the store they are pointed at.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from bubba.cognition.memory import guard

ROOT = Path(__file__).resolve().parents[1]
LIVE = guard.live_store_paths(ROOT)[0]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(path: Path) -> tuple[str, int]:
    return _sha256(path), path.stat().st_mtime_ns


def _copy_store(dest_dir: Path) -> Path:
    """Copy the live store with SQLite's backup API, read-only and immutable.

    ``immutable=1`` tells SQLite the source will not change, so it creates no
    ``-shm`` or ``-wal`` beside the live file. The copy is a normal database.
    """

    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / "memory.sqlite3"
    # The vector shard and the raw blobs live beside the database, so a copy of
    # the database alone cannot answer a query.
    for name in ("vectors", "raw"):
        source_dir = LIVE.parent / name
        if source_dir.is_dir():
            shutil.copytree(source_dir, dest_dir / name, dirs_exist_ok=True)
    uri = f"file:{LIVE.as_posix()}?mode=ro&immutable=1"
    source = sqlite3.connect(uri, uri=True)
    try:
        sink = sqlite3.connect(str(target))
        try:
            source.backup(sink)
        finally:
            sink.close()
    finally:
        source.close()
    return target


def _table_count(path: Path) -> int:
    connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        row = connection.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table'"
        ).fetchone()
        return int(row[0])
    finally:
        connection.close()


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env[guard.GUARD_ENV] = "1"
    env.pop(guard.ALLOW_ENV, None)
    return subprocess.run(
        [sys.executable, "-m", "bubba", *args],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )


def _fabric(tmp_path: Path, db: Path):
    from bubba.cognition.memory import MemoryConfig, MemoryFabric

    store = db.parent
    config = MemoryConfig(
        root=tmp_path,
        store=store,
        vault=tmp_path / "vault",
        inbox=tmp_path / "inbox",
        reports=tmp_path / "reports",
        db_path=db,
    )
    return MemoryFabric(config)


def test_the_guard_refuses_a_read_write_open_of_the_live_store():
    with pytest.raises(guard.LiveStoreAccessError):
        guard.assert_not_live_store(LIVE)
    # The conftest fixture installed the sqlite3 wrapper for the session.
    with pytest.raises(guard.LiveStoreAccessError):
        sqlite3.connect(str(LIVE))


def test_the_guard_allows_a_temp_store(tmp_path):
    guard.assert_not_live_store(tmp_path / "memory.sqlite3")
    connection = sqlite3.connect(str(tmp_path / "memory.sqlite3"))
    connection.close()


def test_a_read_only_uri_is_passed_through(monkeypatch):
    seen: list[str] = []

    def fake_connect(database, *args, **kwargs):
        seen.append(str(database))
        raise RuntimeError("stopped before the real open")

    monkeypatch.setattr(guard, "_real_connect", fake_connect)
    with pytest.raises(RuntimeError, match="stopped before"):
        sqlite3.connect(f"file:{LIVE.as_posix()}?mode=ro", uri=True)
    assert seen and "mode=ro" in seen[0]


def test_the_allow_switch_disables_the_guard(monkeypatch):
    monkeypatch.setenv(guard.ALLOW_ENV, "1")
    guard.assert_not_live_store(LIVE)


def test_ask_route_and_retrieval_leave_the_store_byte_identical(tmp_path):
    db = _copy_store(tmp_path / "store")
    assert _table_count(db) > 0, "the copy of the live store is not readable"

    # Warm-up: one open and close absorbs the one-time WAL header write, so the
    # fingerprint below measures the query, not the connection setup.
    _fabric(tmp_path, db).close()
    before = _fingerprint(db)

    result = _run_cli(["ask", "what is bubba", "--memory-store", str(db.parent)])
    assert result.returncode == 0, result.stderr
    assert _fingerprint(db) == before, "bubba ask changed the store"

    result = _run_cli(["route", "what is bubba"])
    assert result.returncode == 0, result.stderr
    assert _fingerprint(db) == before, "bubba route changed the store"

    from bubba.cognition.runtime import CognitionRuntime

    fabric = _fabric(tmp_path, db)
    try:
        pack = CognitionRuntime(fabric=fabric).evidence_pack("what is bubba", persist=False)
    finally:
        fabric.close()
    assert pack is not None
    assert _fingerprint(db) == before, "the retrieval read path changed the store"


def test_ask_writes_no_evidence_pack(tmp_path):
    db = _copy_store(tmp_path / "store")
    assert _table_count(db) > 0

    result = _run_cli(["ask", "what is bubba", "--memory-store", str(db.parent)])
    assert result.returncode == 0, result.stderr

    connection = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        packs = connection.execute("SELECT COUNT(*) FROM evidence_pack").fetchone()[0]
        touched = connection.execute(
            "SELECT COUNT(*) FROM memory_record WHERE last_access_at IS NOT NULL"
        ).fetchone()[0]
    finally:
        connection.close()
    assert packs == 0, "bubba ask wrote an evidence pack"
    assert touched == 0, "bubba ask bumped an access counter"
