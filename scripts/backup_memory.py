"""Back up the live memory store (audit R-19).

The database is copied with the SQLite backup API, which is safe while the
daemon writes, and ``store/raw`` is archived next to it. The source store is
opened read-only and is never modified.

Usage::

    python scripts/backup_memory.py --verify
    python scripts/backup_memory.py --store store --out backups
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import tarfile
import time
from pathlib import Path

from _bootstrap import ROOT


def _table_counts(connection: sqlite3.Connection) -> dict[str, int]:
    """Row count per user table, so a verify can prove nothing went missing."""

    names = [
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name"
        )
    ]
    return {
        name: connection.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0] for name in names
    }


def backup(store: Path, out: Path, *, stamp: str | None = None) -> dict:
    """Copy ``store/memory.sqlite3`` and ``store/raw`` into ``out/<stamp>``."""

    database = store / "memory.sqlite3"
    if not database.is_file():
        raise FileNotFoundError(f"no memory database at {database}")
    target = out / (stamp or time.strftime("%Y%m%d-%H%M%S"))
    target.mkdir(parents=True, exist_ok=True)

    copy = target / "memory.sqlite3"
    source = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
    try:
        destination = sqlite3.connect(copy)
        try:
            # The backup API reads through the source's WAL, so the last frames
            # are in the copy (N-R-03).
            source.backup(destination)
            # A WAL-mode copy leaves `-wal`/`-shm` beside it, and a restore that
            # takes only the database would then miss the last frames. Folding
            # the copy back into rollback-journal mode closes that gap.
            destination.execute("PRAGMA journal_mode=DELETE")
            tables = _table_counts(destination)
        finally:
            destination.close()
        tables_in_source = _table_counts(source)
    finally:
        source.close()

    raw = store / "raw"
    archive = None
    if raw.is_dir():
        archive = target / "raw.tar"
        with tarfile.open(archive, "w") as tar:
            tar.add(raw, arcname="raw")

    return {
        "target": str(target),
        "database": str(copy),
        "database_bytes": copy.stat().st_size,
        "tables": tables,
        "source_tables": tables_in_source,
        "wal_left_behind": Path(str(copy) + "-wal").exists(),
        "raw_archive": str(archive) if archive else None,
        "raw_bytes": archive.stat().st_size if archive else 0,
    }


def verify(path: Path, *, source: Path | None = None) -> dict:
    """Check a backup copy: integrity, no stray WAL, and the source's row counts."""

    problems: list[str] = []
    for suffix in ("-wal", "-shm"):
        if Path(str(path) + suffix).exists():
            problems.append(f"a {suffix} file sits beside the copy; a restore may miss frames")

    connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        row = connection.execute("PRAGMA integrity_check").fetchone()
        tables = _table_counts(connection)
    finally:
        connection.close()
    result = row[0] if row else None
    if result != "ok":
        problems.append(f"integrity_check said {result!r}")

    if source is not None:
        origin = sqlite3.connect(f"file:{source.as_posix()}?mode=ro", uri=True)
        try:
            expected = _table_counts(origin)
        finally:
            origin.close()
        for name, count in expected.items():
            if tables.get(name) != count:
                problems.append(
                    f"table {name!r} has {tables.get(name)} rows in the copy, {count} in the source"
                )

    return {
        "database": str(path),
        "ok": result == "ok" and not problems,
        "result": result,
        "tables": tables,
        "problems": problems,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Back up the Bubba memory store")
    parser.add_argument("--store", default=str(ROOT / "store"), help="store directory")
    parser.add_argument("--out", default=str(ROOT / "backups"), help="backup root")
    parser.add_argument(
        "--verify", action="store_true", help="run PRAGMA integrity_check on the copy"
    )
    args = parser.parse_args(argv)

    payload = backup(Path(args.store), Path(args.out))
    if args.verify:
        payload["verify"] = verify(
            Path(payload["database"]), source=Path(args.store) / "memory.sqlite3"
        )
    print(json.dumps(payload, indent=2))
    return 0 if payload.get("verify", {"ok": True})["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
