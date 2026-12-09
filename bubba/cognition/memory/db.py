"""SQLite connection, pragmas and the ordered schema migrations.

The schema is versioned with ``PRAGMA user_version``. A store created before
versioning reports 0 and is upgraded in place; every migration is additive and
idempotent, so opening a store twice changes nothing. ``schema.sql`` stays the
single description of the current shape and is applied first (it is written with
``CREATE ... IF NOT EXISTS``), then the version is recorded.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from .guard import assert_not_live_store, guard_enabled

SCHEMA_PATH = Path(__file__).with_name("schema.sql")

# Bump this when a migration is added below.
SCHEMA_VERSION = 1


def _migration_1(connection: sqlite3.Connection) -> None:
    """Version 1 is the baseline schema; nothing to add for an existing store."""

    return None


MIGRATIONS: dict[int, Callable[[sqlite3.Connection], None]] = {
    1: _migration_1,
}


def schema_version(connection: sqlite3.Connection) -> int:
    row = connection.execute("PRAGMA user_version").fetchone()
    return int(row[0]) if row is not None else 0


def migrate(connection: sqlite3.Connection) -> int:
    """Apply every pending migration inside one ``BEGIN IMMEDIATE`` block."""

    current = schema_version(connection)
    if current >= SCHEMA_VERSION:
        return current
    connection.execute("BEGIN IMMEDIATE")
    try:
        for version in range(current + 1, SCHEMA_VERSION + 1):
            migration = MIGRATIONS.get(version)
            if migration is None:
                raise RuntimeError(f"no migration registered for schema version {version}")
            migration(connection)
            # PRAGMA does not accept a bound parameter; the value is an int.
            connection.execute(f"PRAGMA user_version = {int(version)}")
        connection.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
        connection.execute("COMMIT")
    except BaseException:
        connection.execute("ROLLBACK")
        raise
    return SCHEMA_VERSION


def connect(db_path: str | Path) -> sqlite3.Connection:
    """Open the memory database, apply pragmas, create the schema and migrate."""

    db_path = Path(db_path)
    # Opt-in: a test process sets BUBBA_STORE_GUARD=1 so a read-write open of
    # the owner's live store fails loudly instead of changing it.
    if guard_enabled():
        assert_not_live_store(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(db_path), timeout=30.0, isolation_level=None)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA busy_timeout=30000")
    connection.execute("PRAGMA temp_store=MEMORY")
    connection.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    migrate(connection)
    return connection


@contextmanager
def transaction(connection: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """An explicit, rollback-safe write transaction (``BEGIN IMMEDIATE``)."""

    connection.execute("BEGIN IMMEDIATE")
    try:
        yield connection
        connection.execute("COMMIT")
    except BaseException:
        connection.execute("ROLLBACK")
        raise


def table_counts(connection: sqlite3.Connection) -> dict[str, int]:
    names = (
        "raw_blob",
        "memory_record",
        "record_revision",
        "session",
        "assertion",
        "contradiction",
        "graph_node",
        "graph_edge",
        "procedure",
        "evidence_pack",
        "pass_run",
        "vector_entry",
    )
    counts: dict[str, int] = {}
    for name in names:
        row = connection.execute(f"SELECT COUNT(*) AS n FROM {name}").fetchone()
        counts[name] = int(row["n"])
    return counts
