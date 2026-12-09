"""Content-addressed, immutable raw evidence store.

Raw bytes are written once at ``store/raw/<ab>/<cd>/<sha256>`` and never
rewritten. SQLite holds the index. Derived records (summaries, assertions,
embeddings, graph mentions) point back to these ids; deletion purges the bytes
and every derived view.

The write is atomic (temp file, fsync, replace), so an interrupted ingest leaves
the previous state readable and no half file at the final path.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from ...util import (
    atomic_write_bytes,
    human_bytes,
    json_dumps,
    now_iso,
    sha256_bytes,
    sha256_file,
    token_estimate,
)


class MissingRawError(KeyError):
    pass


class RawStore:
    def __init__(self, store_dir: Path, connection: sqlite3.Connection) -> None:
        self.root = Path(store_dir) / "raw"
        self.root.mkdir(parents=True, exist_ok=True)
        self.con = connection
        # Files written since the current transaction began. A rollback must
        # remove them, or the store keeps bytes that no row points at (ML-11).
        self.pending: list[Path] = []

    def path_for(self, sha256: str) -> Path:
        if len(sha256) != 64:
            raise ValueError("raw ids are 64 hexadecimal characters")
        return self.root / sha256[:2] / sha256[2:4] / sha256

    def put(
        self,
        data: bytes,
        media_type: str = "text/plain",
        meta: dict[str, Any] | None = None,
    ) -> str:
        if not isinstance(data, bytes):
            raise TypeError("raw data must be bytes")
        if not data:
            raise ValueError("refusing to store an empty raw blob")
        sha256 = sha256_bytes(data)
        path = self.path_for(sha256)
        if not path.exists():
            atomic_write_bytes(path, data)
            self.pending.append(path)
        self.con.execute(
            "INSERT OR IGNORE INTO raw_blob(sha256, media_type, size, path, ingested_at, meta) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                sha256,
                media_type,
                len(data),
                str(path.relative_to(self.root.parent.parent)),
                now_iso(),
                json_dumps(meta or {}),
            ),
        )
        return sha256

    def put_text(
        self,
        text: str,
        media_type: str = "text/plain",
        meta: dict[str, Any] | None = None,
    ) -> str:
        if not isinstance(text, str):
            raise TypeError("raw text must be a string")
        return self.put(text.encode("utf-8"), media_type=media_type, meta=meta)

    def exists(self, sha256: str) -> bool:
        row = self.con.execute(
            "SELECT 1 FROM raw_blob WHERE sha256 = ? AND status = 'present'", (sha256,)
        ).fetchone()
        return bool(row) and self.path_for(sha256).exists()

    def get(self, sha256: str) -> bytes:
        row = self.con.execute(
            "SELECT sha256, status FROM raw_blob WHERE sha256 = ?", (sha256,)
        ).fetchone()
        if row is None or row["status"] != "present":
            raise MissingRawError(f"raw blob {sha256} is not present")
        path = self.path_for(sha256)
        if not path.exists():
            raise MissingRawError(f"raw blob {sha256} is indexed but missing on disk")
        return path.read_bytes()

    def get_text(self, sha256: str) -> str:
        return self.get(sha256).decode("utf-8")

    def info(self, sha256: str) -> dict[str, Any] | None:
        row = self.con.execute("SELECT * FROM raw_blob WHERE sha256 = ?", (sha256,)).fetchone()
        if row is None:
            return None
        return dict(row)

    def verify(self, sha256: str) -> bool:
        row = self.info(sha256)
        if row is None or row["status"] != "present":
            return False
        path = self.path_for(sha256)
        return path.exists() and sha256_file(path) == sha256

    def refcount(self, sha256: str) -> int:
        records = self.con.execute(
            "SELECT COUNT(*) AS n FROM memory_record WHERE raw_id = ? AND tombstoned = 0",
            (sha256,),
        ).fetchone()["n"]
        sources = self.con.execute(
            "SELECT COUNT(*) AS n FROM record_source WHERE raw_id = ?", (sha256,)
        ).fetchone()["n"]
        return int(records) + int(sources)

    def purge(self, sha256: str, force: bool = False) -> bool:
        """Delete the bytes and the index row; refused while still referenced."""

        if not force and self.refcount(sha256) > 0:
            raise ValueError(f"raw blob {sha256} is still referenced; forget the records first")
        path = self.path_for(sha256)
        if path.exists():
            path.unlink()
        self.con.execute(
            "UPDATE raw_blob SET status = 'purged', path = '' WHERE sha256 = ?", (sha256,)
        )
        return True

    def list(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self.con.execute(
            "SELECT sha256, media_type, size, ingested_at, status FROM raw_blob "
            "ORDER BY ingested_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]

    def stats(self) -> dict[str, Any]:
        row = self.con.execute(
            "SELECT COUNT(*) AS blobs, COALESCE(SUM(size), 0) AS bytes "
            "FROM raw_blob WHERE status = 'present'"
        ).fetchone()
        return {
            "blobs": int(row["blobs"]),
            "bytes": int(row["bytes"]),
            "human": human_bytes(int(row["bytes"])),
        }

    def token_estimate_of(self, sha256: str) -> int:
        try:
            return token_estimate(self.get_text(sha256))
        except MissingRawError:
            return 0
