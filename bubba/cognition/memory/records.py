"""Memory records: create, read, edit, supersede, tombstone, sessions, slots.

Every content change is an append-only revision. A tombstoned record keeps only
audit metadata (id, kind, hash, timestamps); its text, lexical document,
signature and sources are removed so no retrieval path can return it.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any

from ...minhash import MinHash
from ...util import json_dumps, new_id, normalize_text, now_iso, sha256_text

KINDS = ("working", "episodic", "semantic", "procedural", "associative", "raw")
STATUSES = ("active", "superseded", "disputed", "tombstoned")
VISIBLE_STATUSES = ("active", "disputed")

_SIGNATURE = MinHash(num_hashes=64, shingle_size=5, seed=11)
BANDS = 16


def _clean_content(content: str) -> str:
    if not isinstance(content, str):
        raise TypeError("content must be a string")
    cleaned = content.replace("\x00", "").strip()
    if not cleaned:
        raise ValueError("content must not be empty")
    return cleaned


class RecordStore:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.con = connection

    # -- create / read ------------------------------------------------------

    def create(
        self,
        kind: str,
        content: str,
        *,
        scope: str = "global",
        session_id: str | None = None,
        raw_id: str | None = None,
        confidence: float = 0.5,
        importance: float = 0.5,
        tags: Sequence[str] = (),
        meta: dict[str, Any] | None = None,
        extractor_version: str = "manual",
        summary: str | None = None,
        valid_from: str | None = None,
        valid_to: str | None = None,
        supersedes: str | None = None,
        status: str = "active",
    ) -> str:
        if kind not in KINDS:
            raise ValueError(f"unknown record kind {kind!r}")
        if status not in STATUSES:
            raise ValueError(f"unknown record status {status!r}")
        if not 0.0 <= float(confidence) <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        if not 0.0 <= float(importance) <= 1.0:
            raise ValueError("importance must be in [0, 1]")
        content = _clean_content(content)
        canonical = normalize_text(content)
        if not canonical:
            raise ValueError("content has no searchable text")
        record_id = new_id("rec")
        timestamp = now_iso()
        content_hash = sha256_text(canonical)
        # Use the stored MinHash signatures before writing a new record: a
        # near-copy is marked so a caller can merge or review it (ML-18).
        near = self.near_duplicate(canonical)
        if near is not None:
            meta = {
                **(meta or {}),
                "near_duplicate_of": near["record_id"],
                "near_duplicate_similarity": near["similarity"],
            }
        self.con.execute(
            "INSERT INTO memory_record("
            "id, kind, scope, session_id, created_at, updated_at, valid_from, valid_to,"
            "revision, status, raw_id, content, content_hash, summary, confidence,"
            "importance, extractor_version, supersedes, tags, meta, access_count,"
            "last_access_at, tombstoned) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, 0)",
            (
                record_id,
                kind,
                scope,
                session_id,
                timestamp,
                timestamp,
                valid_from,
                valid_to,
                status,
                raw_id,
                content,
                content_hash,
                summary,
                float(confidence),
                float(importance),
                extractor_version,
                supersedes,
                json_dumps(list(tags)),
                json_dumps(meta or {}),
            ),
        )
        self.con.execute(
            "INSERT INTO doc(record_id, body) VALUES (?, ?) "
            "ON CONFLICT(record_id) DO UPDATE SET body = excluded.body",
            (record_id, content),
        )
        self.con.execute(
            "INSERT INTO record_revision(record_id, revision, created_at, content, summary,"
            " confidence, reason, actor) VALUES (?, 1, ?, ?, ?, ?, 'create', 'system')",
            (record_id, timestamp, content, summary, float(confidence)),
        )
        self._store_signature(record_id, canonical)
        if raw_id is not None:
            self.add_source(record_id, raw_id)
        return record_id

    def get(self, record_id: str) -> dict[str, Any] | None:
        row = self.con.execute("SELECT * FROM memory_record WHERE id = ?", (record_id,)).fetchone()
        if row is None:
            return None
        record = dict(row)
        record["tags"] = json.loads(record.get("tags") or "[]")
        record["meta"] = json.loads(record.get("meta") or "{}")
        record["sources"] = self.sources(record_id)
        return record

    def get_many(self, record_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        """Fetch many records in two queries instead of three per record (ML-26)."""

        ids = [str(record_id) for record_id in record_ids]
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        rows = self.con.execute(
            f"SELECT * FROM memory_record WHERE id IN ({placeholders})", ids
        ).fetchall()
        records: dict[str, dict[str, Any]] = {}
        for row in rows:
            record = dict(row)
            record["tags"] = json.loads(record.get("tags") or "[]")
            record["meta"] = json.loads(record.get("meta") or "{}")
            record["sources"] = []
            records[record["id"]] = record
        if not records:
            return {}
        source_rows = self.con.execute(
            f"SELECT record_id, raw_id, weight FROM record_source "
            f"WHERE record_id IN ({placeholders}) ORDER BY raw_id",
            ids,
        ).fetchall()
        for row in source_rows:
            target = records.get(row["record_id"])
            if target is not None:
                target["sources"].append(dict(row))
        return records

    def require(self, record_id: str) -> dict[str, Any]:
        record = self.get(record_id)
        if record is None:
            raise KeyError(f"no memory record {record_id!r}")
        return record

    def list_records(
        self,
        kinds: Iterable[str] | None = None,
        *,
        statuses: Iterable[str] = VISIBLE_STATUSES,
        limit: int | None = 1000,
        session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        statuses = tuple(statuses)
        if not statuses:
            raise ValueError("statuses must not be empty")
        clauses = ["tombstoned = 0", "status IN ({})".format(",".join("?" * len(statuses)))]
        parameters: list[Any] = list(statuses)
        if kinds:
            kinds = tuple(kinds)
            clauses.append("kind IN ({})".format(",".join("?" * len(kinds))))
            parameters.extend(kinds)
        if session_id is not None:
            clauses.append("session_id = ?")
            parameters.append(session_id)
        sql = (
            f"SELECT * FROM memory_record WHERE {' AND '.join(clauses)} "
            "ORDER BY importance DESC, updated_at DESC"
        )
        if limit is not None:
            sql += " LIMIT ?"
            parameters.append(int(limit))
        rows = self.con.execute(sql, parameters).fetchall()
        records = []
        for row in rows:
            record = dict(row)
            record["tags"] = json.loads(record.get("tags") or "[]")
            record["meta"] = json.loads(record.get("meta") or "{}")
            record["sources"] = self.sources(record["id"])
            records.append(record)
        return records

    def find_by_hash(self, content_hash: str) -> dict[str, Any] | None:
        row = self.con.execute(
            "SELECT * FROM memory_record WHERE content_hash = ? AND tombstoned = 0 "
            "ORDER BY created_at LIMIT 1",
            (content_hash,),
        ).fetchone()
        return dict(row) if row is not None else None

    def sources(self, record_id: str) -> list[dict[str, Any]]:
        rows = self.con.execute(
            "SELECT raw_id, weight FROM record_source WHERE record_id = ? ORDER BY raw_id",
            (record_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def add_source(self, record_id: str, raw_id: str, weight: float = 1.0) -> None:
        self.con.execute(
            "INSERT INTO record_source(record_id, raw_id, weight) VALUES (?, ?, ?) "
            "ON CONFLICT(record_id, raw_id) DO UPDATE SET weight = excluded.weight",
            (record_id, raw_id, float(weight)),
        )
        self.con.execute(
            "UPDATE memory_record SET raw_id = COALESCE(raw_id, ?) WHERE id = ?",
            (raw_id, record_id),
        )

    def near_duplicate(self, canonical: str, threshold: float = 0.9) -> dict[str, Any] | None:
        """Find a near-identical record from the stored signatures (ML-18).

        The signatures were computed on every write and never read; this is the
        reader. Band keys prefilter, then the MinHash estimate decides.
        """

        candidate = _SIGNATURE.signature(canonical)
        bands = set(_SIGNATURE.band_keys(candidate, BANDS))
        best_id: str | None = None
        best_score = 0.0
        for row in self.signatures():
            if not bands.intersection(row["bands"]):
                continue
            score = _SIGNATURE.estimate_jaccard(candidate, row["signature"])
            if score >= threshold and score > best_score:
                best_id, best_score = row["record_id"], score
        if best_id is None:
            return None
        return {"record_id": best_id, "similarity": round(best_score, 4)}

    # -- edit / supersede ---------------------------------------------------

    def edit(
        self,
        record_id: str,
        *,
        content: str | None = None,
        summary: str | None = None,
        confidence: float | None = None,
        importance: float | None = None,
        tags: Sequence[str] | None = None,
        meta_patch: dict[str, Any] | None = None,
        reason: str = "edit",
        actor: str = "system",
    ) -> int:
        current = self.require(record_id)
        if current["kind"] == "raw":
            raise ValueError("raw records are immutable; append a new raw record instead")
        if current["tombstoned"]:
            raise ValueError(f"record {record_id} is tombstoned")
        new_content = current["content"] if content is None else _clean_content(content)
        canonical = normalize_text(new_content)
        unchanged = (
            canonical == normalize_text(current["content"])
            and summary == current.get("summary")
            and confidence is None
            and importance is None
            and tags is None
            and not meta_patch
        )
        if unchanged:
            return int(current["revision"])
        if confidence is not None and not 0.0 <= float(confidence) <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        if importance is not None and not 0.0 <= float(importance) <= 1.0:
            raise ValueError("importance must be in [0, 1]")
        revision = int(current["revision"]) + 1
        timestamp = now_iso()
        new_summary = summary if summary is not None else current.get("summary")
        new_confidence = (
            float(confidence) if confidence is not None else float(current["confidence"])
        )
        new_importance = (
            float(importance) if importance is not None else float(current["importance"])
        )
        new_tags = json_dumps(list(tags)) if tags is not None else current["tags"]
        merged_meta = dict(current.get("meta") or {})
        if meta_patch:
            merged_meta.update(meta_patch)
        self.con.execute(
            "UPDATE memory_record SET content = ?, content_hash = ?, summary = ?, "
            "confidence = ?, importance = ?, tags = ?, meta = ?, revision = ?, "
            "updated_at = ? WHERE id = ?",
            (
                new_content,
                sha256_text(canonical),
                new_summary,
                new_confidence,
                new_importance,
                json_dumps(new_tags) if isinstance(new_tags, list) else new_tags,
                json_dumps(merged_meta),
                revision,
                timestamp,
                record_id,
            ),
        )
        self.con.execute(
            "INSERT INTO doc(record_id, body) VALUES (?, ?) "
            "ON CONFLICT(record_id) DO UPDATE SET body = excluded.body",
            (record_id, new_content),
        )
        self.con.execute(
            "INSERT INTO record_revision(record_id, revision, created_at, content, summary,"
            " confidence, reason, actor) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                record_id,
                revision,
                timestamp,
                new_content,
                new_summary,
                new_confidence,
                reason,
                actor,
            ),
        )
        self._store_signature(record_id, canonical)
        return revision

    def revisions(self, record_id: str) -> list[dict[str, Any]]:
        rows = self.con.execute(
            "SELECT revision, created_at, reason, actor, confidence FROM record_revision "
            "WHERE record_id = ? ORDER BY revision",
            (record_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def supersede(self, old_id: str, new_id: str, reason: str = "superseded") -> None:
        if old_id == new_id:
            raise ValueError("a record cannot supersede itself")
        old = self.require(old_id)
        new = self.require(new_id)
        revision = int(old["revision"]) + 1
        self.con.execute(
            "UPDATE memory_record SET status = 'superseded', updated_at = ?, "
            "revision = ?, meta = ? WHERE id = ?",
            (
                now_iso(),
                revision,
                json_dumps({**(old.get("meta") or {}), "superseded_by": new_id, "reason": reason}),
                old_id,
            ),
        )
        self.con.execute(
            "INSERT INTO record_revision(record_id, revision, created_at, content, summary,"
            " confidence, reason, actor) VALUES (?, ?, ?, ?, ?, ?, ?, 'system')",
            (
                old_id,
                revision,
                now_iso(),
                old["content"],
                old.get("summary"),
                float(old["confidence"]),
                reason,
            ),
        )
        self.con.execute(
            "UPDATE memory_record SET supersedes = COALESCE(supersedes, ?), updated_at = ? "
            "WHERE id = ?",
            (old_id, now_iso(), new_id),
        )
        self.con.execute(
            "UPDATE memory_record SET meta = ? WHERE id = ?",
            (
                json_dumps({**(new.get("meta") or {}), "superseded_from": old_id}),
                new_id,
            ),
        )

    def tombstone(self, record_id: str, reason: str = "forget") -> None:
        record = self.require(record_id)
        timestamp = now_iso()
        self.con.execute("DELETE FROM doc WHERE record_id = ?", (record_id,))
        self.con.execute("DELETE FROM record_signature WHERE record_id = ?", (record_id,))
        self.con.execute("DELETE FROM record_source WHERE record_id = ?", (record_id,))
        revision = int(record["revision"]) + 1
        self.con.execute(
            "UPDATE memory_record SET content = '', summary = NULL, content_hash = ?, "
            "status = 'tombstoned', tombstoned = 1, updated_at = ?, importance = 0.0, "
            "revision = ?, meta = ? WHERE id = ?",
            (
                record["content_hash"],
                timestamp,
                revision,
                json_dumps({**(record.get("meta") or {}), "tombstone_reason": reason}),
                record_id,
            ),
        )
        self.con.execute(
            "INSERT INTO record_revision(record_id, revision, created_at, content, summary,"
            " confidence, reason, actor) VALUES (?, ?, ?, NULL, NULL, NULL, ?, 'system')",
            (record_id, revision, timestamp, reason),
        )
        # A forgotten record must not survive in its own history (N-ML-01).
        # The rows stay as an audit trail; only their text is removed.
        self.con.execute(
            "UPDATE record_revision SET content = NULL, summary = NULL "
            "WHERE record_id = ? AND revision < ?",
            (record_id, revision),
        )

    def touch(self, record_id: str) -> None:
        self.con.execute(
            "UPDATE memory_record SET access_count = access_count + 1, last_access_at = ? "
            "WHERE id = ?",
            (now_iso(), record_id),
        )

    def set_importance(self, record_id: str, importance: float) -> None:
        self.con.execute(
            "UPDATE memory_record SET importance = ? WHERE id = ?",
            (max(0.0, min(1.0, float(importance))), record_id),
        )

    # -- signatures ---------------------------------------------------------

    def _store_signature(self, record_id: str, canonical: str) -> None:
        signature = _SIGNATURE.signature(canonical)
        bands = _SIGNATURE.band_keys(signature, BANDS)
        self.con.execute(
            "INSERT INTO record_signature(record_id, signature, bands, created_at) "
            "VALUES (?, ?, ?, ?) ON CONFLICT(record_id) DO UPDATE SET "
            "signature = excluded.signature, bands = excluded.bands, "
            "created_at = excluded.created_at",
            (
                record_id,
                json.dumps(list(signature)),
                json.dumps(list(bands)),
                now_iso(),
            ),
        )

    def signatures(self) -> list[dict[str, Any]]:
        rows = self.con.execute(
            "SELECT s.record_id, s.signature, s.bands, r.kind, r.content, r.confidence "
            "FROM record_signature s JOIN memory_record r ON r.id = s.record_id "
            "WHERE r.tombstoned = 0 AND r.status IN ('active','disputed')"
        ).fetchall()
        return [
            {
                "record_id": row["record_id"],
                "signature": tuple(json.loads(row["signature"])),
                "bands": tuple(json.loads(row["bands"])),
                "kind": row["kind"],
                "content": row["content"],
                "confidence": float(row["confidence"]),
            }
            for row in rows
        ]

    # -- sessions and working memory ---------------------------------------

    def start_session(self, label: str | None = None, meta: dict[str, Any] | None = None) -> str:
        session_id = new_id("ses")
        self.con.execute(
            "INSERT INTO session(id, label, started_at, status, meta) VALUES (?, ?, ?, 'open', ?)",
            (session_id, label, now_iso(), json_dumps(meta or {})),
        )
        return session_id

    def end_session(self, session_id: str) -> None:
        self.con.execute(
            "UPDATE session SET ended_at = ?, status = 'ended' WHERE id = ?",
            (now_iso(), session_id),
        )

    def session(self, session_id: str) -> dict[str, Any] | None:
        row = self.con.execute("SELECT * FROM session WHERE id = ?", (session_id,)).fetchone()
        if row is None:
            return None
        session = dict(row)
        session["meta"] = json.loads(session.get("meta") or "{}")
        return session

    def sessions(self, status: str | None = None) -> list[dict[str, Any]]:
        if status is None:
            rows = self.con.execute("SELECT * FROM session ORDER BY started_at DESC").fetchall()
        else:
            rows = self.con.execute(
                "SELECT * FROM session WHERE status = ? ORDER BY started_at DESC", (status,)
            ).fetchall()
        result = []
        for row in rows:
            session = dict(row)
            session["meta"] = json.loads(session.get("meta") or "{}")
            result.append(session)
        return result

    def put_working(
        self,
        session_id: str,
        key: str,
        value: Any,
        ttl_seconds: int | None = None,
    ) -> None:
        if not key:
            raise ValueError("working-memory key must not be empty")
        expires = None
        if ttl_seconds is not None:
            expires = (datetime.now(timezone.utc) + timedelta(seconds=int(ttl_seconds))).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
        self.con.execute(
            "INSERT INTO working_slot(session_id, key, value, created_at, expires_at) "
            "VALUES (?, ?, ?, ?, ?) ON CONFLICT(session_id, key) DO UPDATE SET "
            "value = excluded.value, expires_at = excluded.expires_at",
            (session_id, key, json_dumps(value), now_iso(), expires),
        )

    def get_working(self, session_id: str, key: str) -> Any:
        row = self.con.execute(
            "SELECT value, expires_at FROM working_slot WHERE session_id = ? AND key = ?",
            (session_id, key),
        ).fetchone()
        if row is None:
            return None
        if row["expires_at"] and row["expires_at"] < now_iso():
            self.con.execute(
                "DELETE FROM working_slot WHERE session_id = ? AND key = ?",
                (session_id, key),
            )
            return None
        return json.loads(row["value"])

    def working(self, session_id: str) -> dict[str, Any]:
        self.expire_working()
        rows = self.con.execute(
            "SELECT key, value FROM working_slot WHERE session_id = ?", (session_id,)
        ).fetchall()
        return {row["key"]: json.loads(row["value"]) for row in rows}

    def expire_working(self) -> int:
        cursor = self.con.execute(
            "DELETE FROM working_slot WHERE expires_at IS NOT NULL AND expires_at < ?",
            (now_iso(),),
        )
        return int(cursor.rowcount)

    def clear_working(self, session_id: str) -> int:
        cursor = self.con.execute("DELETE FROM working_slot WHERE session_id = ?", (session_id,))
        return int(cursor.rowcount)

    # -- procedures ---------------------------------------------------------

    def add_procedure(
        self,
        name: str,
        steps: Sequence[str],
        trigger: str | None = None,
        preconditions: Sequence[str] = (),
    ) -> str:
        if not name.strip():
            raise ValueError("procedure name must not be empty")
        row = self.con.execute(
            "SELECT MAX(version) AS version FROM procedure WHERE name = ?", (name,)
        ).fetchone()
        version = int(row["version"] or 0) + 1
        procedure_id = new_id("prc")
        self.con.execute(
            "INSERT INTO procedure(id, name, version, trigger, steps, preconditions, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                procedure_id,
                name,
                version,
                trigger,
                json_dumps(list(steps)),
                json_dumps(list(preconditions)),
                now_iso(),
            ),
        )
        return procedure_id

    def record_procedure_outcome(self, procedure_id: str, success: bool) -> None:
        column = "success_count" if success else "failure_count"
        self.con.execute(
            f"UPDATE procedure SET {column} = {column} + 1, updated_at = ? WHERE id = ?",
            (now_iso(), procedure_id),
        )

    def procedures(self) -> list[dict[str, Any]]:
        rows = self.con.execute("SELECT * FROM procedure ORDER BY name, version DESC").fetchall()
        result = []
        for row in rows:
            procedure = dict(row)
            procedure["steps"] = json.loads(procedure["steps"])
            procedure["preconditions"] = json.loads(procedure["preconditions"])
            result.append(procedure)
        return result

    # -- stats --------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        visible_clause = "tombstoned = 0 AND status IN ('active','disputed')"
        by_kind = {
            row["kind"]: int(row["n"])
            for row in self.con.execute(
                f"SELECT kind, COUNT(*) AS n FROM memory_record WHERE {visible_clause} "
                "GROUP BY kind"
            ).fetchall()
        }
        total = self.con.execute(
            f"SELECT COUNT(*) AS n FROM memory_record WHERE {visible_clause}"
        ).fetchone()["n"]
        superseded = self.con.execute(
            "SELECT COUNT(*) AS n FROM memory_record WHERE tombstoned = 0 AND status = 'superseded'"
        ).fetchone()["n"]
        tombstoned = self.con.execute(
            "SELECT COUNT(*) AS n FROM memory_record WHERE tombstoned = 1"
        ).fetchone()["n"]
        disputed = self.con.execute(
            "SELECT COUNT(*) AS n FROM memory_record WHERE status = 'disputed'"
        ).fetchone()["n"]
        sessions = self.con.execute("SELECT COUNT(*) AS n FROM session").fetchone()["n"]
        return {
            "records": int(total),
            "superseded": int(superseded),
            "tombstoned": int(tombstoned),
            "by_kind": by_kind,
            "disputed": int(disputed),
            "sessions": int(sessions),
            "procedures": len(self.procedures()),
        }
