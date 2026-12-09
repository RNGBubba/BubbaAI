"""The automatic consolidation pass.

A pass is the unit of continuous upkeep: ingest the inbox, expire working slots,
promote ended sessions, summarise new session records, merge near duplicates,
detect contradictions, refresh embeddings, sync the graph, recompute importance,
compact vector storage, export/import the Obsidian vault, run integrity checks
and write a report.

Running a pass twice on unchanged data changes nothing: summaries are gated by
``last_summary_at``, merges supersede, embeddings are hash-gated, graph upserts
are idempotent and vault notes are written only when their bytes change.
"""

from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ...util import atomic_write_text, json_dumps, now_iso
from .contradictions import detect
from .dedupe import DuplicateDetector
from .embeddings import VectorIndex


def _timestamp(value: str) -> float:
    try:
        return (
            datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
        )
    except (ValueError, TypeError):
        return 0.0


class PassLock:
    """A single-writer lock so two passes never interleave on one store."""

    def __init__(self, store_dir: Path, stale_seconds: int = 3600) -> None:
        self.path = Path(store_dir) / "pass.lock"
        self.stale_seconds = stale_seconds
        self.started_at = now_iso()

    def __enter__(self) -> PassLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            age = time.time() - self.path.stat().st_mtime
            if age > self.stale_seconds:
                self.path.unlink(missing_ok=True)
            else:
                raise RuntimeError(f"another memory pass holds {self.path} (age {age:.0f}s)")
        handle = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            file.write(json_dumps({"pid": os.getpid(), "started_at": self.started_at}) + "\n")
        return self

    def renew(self) -> None:
        """Refresh the lock so a pass longer than ``stale_seconds`` keeps it (ML-20)."""

        if not self.path.exists():
            raise RuntimeError(f"the pass lock {self.path} disappeared")
        payload = json_dumps(
            {
                "pid": os.getpid(),
                "started_at": self.started_at,
                "renewed_at": now_iso(),
            }
        )
        with open(self.path, "w", encoding="utf-8") as file:
            file.write(payload + "\n")
        os.utime(self.path, None)

    def __exit__(self, *exc_info) -> None:
        self.path.unlink(missing_ok=True)


class Consolidator:
    def __init__(self, fabric) -> None:
        self.fabric = fabric

    # -- steps --------------------------------------------------------------

    def _ingest_inbox(self, stats: dict[str, Any]) -> None:
        inbox = Path(self.fabric.config.inbox)
        processed = inbox / "processed"
        processed.mkdir(parents=True, exist_ok=True)
        for path in sorted(inbox.iterdir()):
            if not path.is_file() or path.name.startswith("."):
                continue
            try:
                if path.suffix == ".json":
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    if not isinstance(payload, dict):
                        raise ValueError("inbox JSON must be an object")
                    text = payload.pop("text", None) or payload.pop("content", None)
                    if not text:
                        raise ValueError("inbox JSON needs 'text' or 'content'")
                    observation = payload
                    result = self.fabric.observe(text, **observation)
                elif path.suffix in (".md", ".txt"):
                    text = path.read_text(encoding="utf-8")
                    if not text.strip():
                        raise ValueError("empty inbox document")
                    result = self.fabric.observe(text, kind="episodic", tags=["inbox"])
                else:
                    raise ValueError(f"unsupported inbox type {path.suffix!r}")
                stats["ingested"] += 1 if result.get("created") else 0
                stats["duplicates_skipped"] += 0 if result.get("created") else 1
                target = processed / f"{int(time.time())}-{path.name}"
                path.replace(target)
            except Exception as exc:  # noqa: BLE001 - a bad file must not abort the pass
                stats["errors"].append({"file": path.name, "error": str(exc)[:300]})
                try:
                    path.replace(processed / f"failed-{int(time.time())}-{path.name}")
                except OSError:
                    pass

    def _close_idle_sessions(self, stats: dict[str, Any]) -> None:
        """End open sessions with no record activity for the idle TTL (ML-19).

        The automatic ``agent`` session never ends on its own, so its working
        memory was never promoted. Closing it here lets ``_promote_working``
        pick it up on the same pass.
        """

        ttl = int(self.fabric.config.session_idle_seconds)
        if ttl <= 0:
            return
        cutoff = time.time() - ttl
        rows = self.fabric.con.execute(
            "SELECT s.id, s.started_at, "
            "(SELECT MAX(r.updated_at) FROM memory_record r WHERE r.session_id = s.id) "
            "AS last_at FROM session s WHERE s.status = 'open'"
        ).fetchall()
        for row in rows:
            last = _timestamp(row["last_at"] or row["started_at"])
            if last and last < cutoff:
                self.fabric.records.end_session(row["id"])
                stats["sessions_closed"] += 1

    def _promote_working(self, stats: dict[str, Any]) -> None:
        for session in self.fabric.records.sessions(status="ended"):
            slots = self.fabric.records.working(session["id"])
            if not slots:
                continue
            text = json_dumps(slots)
            raw_id = self.fabric.raw.put_text(
                text,
                media_type="application/json",
                meta={"kind": "working_snapshot", "session": session["id"]},
            )
            content = "Working memory at session end: " + "; ".join(
                f"{key}={value}" for key, value in sorted(slots.items())
            )
            self.fabric.records.create(
                "episodic",
                content,
                session_id=session["id"],
                raw_id=raw_id,
                confidence=0.6,
                importance=0.4,
                tags=["working-snapshot"],
                meta={"slots": slots, "session": session["id"]},
                extractor_version=self.fabric.config.extractor_version,
            )
            self.fabric.records.clear_working(session["id"])
            stats["working_promoted"] += 1

    def _summarize_sessions(self, stats: dict[str, Any]) -> None:
        for session in self.fabric.records.sessions():
            meta = session.get("meta") or {}
            since = meta.get("last_summary_at") or session["started_at"]
            already = set(meta.get("last_summary_record_ids") or [])
            rows = self.fabric.con.execute(
                "SELECT * FROM memory_record WHERE session_id = ? AND tombstoned = 0 "
                "AND status IN ('active','disputed') AND created_at >= ? "
                "AND meta NOT LIKE '%session_summary%' ORDER BY created_at",
                (session["id"], since),
            ).fetchall()
            if not rows:
                continue
            records = [dict(row) for row in rows if row["id"] not in already]
            if not records:
                continue
            contents = [record["content"][:240] for record in records[:10]]
            raw_ids: list[str] = []
            for record in records:
                for source in self.fabric.records.sources(record["id"]):
                    if source["raw_id"] not in raw_ids:
                        raw_ids.append(source["raw_id"])
            label = session.get("label") or session["id"]
            content = f"Session '{label}' summary: {len(records)} new records. " + " || ".join(
                contents
            )
            raw_id = (
                raw_ids[0]
                if raw_ids
                else self.fabric.raw.put_text(
                    json_dumps(
                        {
                            "session": session["id"],
                            "records": [record["id"] for record in records],
                            "excerpts": contents,
                        }
                    ),
                    media_type="application/json",
                    meta={"kind": "session_summary_source", "session": session["id"]},
                )
            )
            summary_id = self.fabric.records.create(
                "episodic",
                content,
                session_id=session["id"],
                raw_id=raw_id,
                confidence=0.55,
                importance=0.45,
                tags=["session-summary"],
                meta={
                    "session_summary": True,
                    "session": session["id"],
                    "record_ids": [record["id"] for record in records],
                    "count": len(records),
                },
                extractor_version=self.fabric.config.extractor_version,
            )
            for source_raw in raw_ids:
                self.fabric.records.add_source(summary_id, source_raw)
            meta["last_summary_at"] = now_iso()
            meta["last_summary_records"] = len(records)
            seen = list(dict.fromkeys(list(already) + [record["id"] for record in records]))
            meta["last_summary_record_ids"] = seen[-2000:]
            self.fabric.con.execute(
                "UPDATE session SET meta = ? WHERE id = ?",
                (json_dumps(meta), session["id"]),
            )
            stats["sessions_summarized"] += 1

    def _merge_duplicates(self, stats: dict[str, Any]) -> None:
        detector = DuplicateDetector(self.fabric.records)
        results = detector.consolidate()
        stats["merged"] += len(results)
        stats["merge_pairs"] = results[:20]

    def _detect_contradictions(self, stats: dict[str, Any]) -> None:
        created = detect(self.fabric.con)
        stats["contradictions"] += len(created)
        stats["contradiction_ids"] = [item["id"] for item in created]

    def _refresh_embeddings(self, stats: dict[str, Any]) -> None:
        vector = VectorIndex(
            self.fabric.config.store,
            self.fabric.con,
            self.fabric.embedder.name,
            self.fabric.embedder.dim,
        )
        visible = self.fabric.records.list_records(limit=100_000)
        visible_ids = {record["id"] for record in visible}
        stale_entries = self.fabric.con.execute(
            "SELECT record_id FROM vector_entry WHERE model = ?",
            (self.fabric.embedder.name,),
        ).fetchall()
        for row in stale_entries:
            if row["record_id"] not in visible_ids:
                vector.delete(row["record_id"])
        embedded = 0
        for record in visible:
            if vector.missing_or_stale(record["id"], record["content_hash"]):
                text = record["content"]
                if record.get("summary"):
                    text = text + "\n" + record["summary"]
                vector.upsert(
                    record["id"],
                    self.fabric.embedder.embed([text])[0],
                    record["content_hash"],
                )
                embedded += 1
        stats["embeddings_refreshed"] = embedded
        if vector.dead_ratio() > self.fabric.config.vector_compaction_ratio:
            stats["vector_compaction"] = vector.compact()

    def _sync_graph(self, stats: dict[str, Any]) -> None:
        rows = self.fabric.con.execute(
            "SELECT a.*, r.meta AS record_meta FROM assertion a "
            "JOIN memory_record r ON r.id = a.record_id "
            "WHERE r.tombstoned = 0 AND a.status != 'rejected'"
        ).fetchall()
        for row in rows:
            meta = json.loads(row["meta"] or "{}")
            record_meta = json.loads(row["record_meta"] or "{}")
            subject_type = meta.get("subject_type") or record_meta.get("subject_type", "concept")
            object_type = meta.get("object_type") or record_meta.get("object_type", "concept")
            subject = self.fabric.graph.upsert_node(
                subject_type,
                row["subject"],
                confidence=float(row["confidence"]),
                source_record=row["record_id"],
            )
            object_node = self.fabric.graph.upsert_node(
                object_type,
                row["object"],
                confidence=float(row["confidence"]),
                source_record=row["record_id"],
            )
            relation = row["predicate"]
            if int(row["polarity"]) < 0:
                relation = "not_" + relation
            self.fabric.graph.add_edge(
                subject,
                object_node,
                relation,
                source_record=row["record_id"],
                confidence=float(row["confidence"]),
            )
            stats["assertions_synced"] += 1

    def _recompute_importance(self, stats: dict[str, Any]) -> None:
        now = time.time()
        rows = self.fabric.con.execute(
            "SELECT r.id, r.confidence, r.access_count, r.updated_at, "
            "(SELECT COUNT(*) FROM record_source s WHERE s.record_id = r.id) AS sources, "
            "(SELECT COUNT(*) FROM graph_edge e WHERE e.source_record = r.id) AS edges "
            "FROM memory_record r WHERE r.tombstoned = 0 AND r.status IN ('active','disputed')"
        ).fetchall()
        for row in rows:
            age_days = math.floor(max(0.0, (now - _timestamp(row["updated_at"])) / 86400.0))
            recency = pow(2.718281828, -age_days / 45.0)
            source_bonus = min(1.0, int(row["sources"]) / 3.0)
            access_bonus = min(1.0, (int(row["access_count"]) // 5) * 0.2)
            graph_bonus = min(1.0, int(row["edges"]) / 4.0)
            importance = (
                0.40 * float(row["confidence"])
                + 0.20 * source_bonus
                + 0.20 * recency
                + 0.10 * access_bonus
                + 0.10 * graph_bonus
            )
            self.fabric.records.set_importance(row["id"], round(importance, 4))
        stats["importance_updated"] = len(rows)

    # -- the pass -----------------------------------------------------------

    def run(self, reason: str = "manual") -> dict[str, Any]:
        config = self.fabric.config
        started_at = now_iso()
        stats: dict[str, Any] = {
            "ingested": 0,
            "duplicates_skipped": 0,
            "errors": [],
            "sessions_closed": 0,
            "working_promoted": 0,
            "sessions_summarized": 0,
            "merged": 0,
            "merge_pairs": [],
            "contradictions": 0,
            "contradiction_ids": [],
            "embeddings_refreshed": 0,
            "assertions_synced": 0,
            "associative_derived": 0,
            "importance_updated": 0,
        }
        lock = PassLock(config.store)
        with lock:
            with self.fabric.transaction():
                self.fabric.records.expire_working()
                lock.renew()
                self._close_idle_sessions(stats)
                self._ingest_inbox(stats)
                lock.renew()
                self._promote_working(stats)
                self._summarize_sessions(stats)
                self._merge_duplicates(stats)
                self._detect_contradictions(stats)
                lock.renew()
                self._refresh_embeddings(stats)
                lock.renew()
                self._sync_graph(stats)
                stats["associative_derived"] = self.fabric.rebuild_associative()["created"]
                self._recompute_importance(stats)
                stats["evidence_packs_pruned"] = self.fabric.prune_evidence_packs()
                lock.renew()
            sequence = int(
                self.fabric.con.execute(
                    "SELECT COALESCE(MAX(id), 0) + 1 AS n FROM pass_run"
                ).fetchone()["n"]
            )
            audit = self.fabric.integrity.audit(quick=True)
            report_path = config.reports / f"pass_{sequence:06d}.json"
            status = "ok" if audit["ok"] else "warn"
            self.fabric.con.execute(
                "INSERT INTO pass_run(id, started_at, finished_at, status, stats, report_path, "
                "vault_sequence) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    sequence,
                    started_at,
                    now_iso(),
                    status,
                    json_dumps(stats),
                    # Forward slashes so the path is the same on every OS (ML-30).
                    report_path.relative_to(config.root).as_posix(),
                    None,
                ),
            )
            try:
                vault_stats = self.fabric.vault.sync(pass_sequence=sequence)
            except Exception:
                self.fabric.con.execute(
                    "UPDATE pass_run SET status = 'error', finished_at = ? WHERE id = ?",
                    (now_iso(), sequence),
                )
                raise
            finished_at = now_iso()
            stats["vault"] = vault_stats
            report = {
                "pass": sequence,
                "reason": reason,
                "started_at": started_at,
                "finished_at": finished_at,
                "stats": stats,
                "vault": vault_stats,
                "integrity": {
                    "ok": audit["ok"],
                    "checks": {
                        name: bool(check.get("ok")) for name, check in audit["checks"].items()
                    },
                    "contradictions_open": audit["contradictions_open"],
                },
                "status": status,
            }
            atomic_write_text(report_path, json.dumps(report, indent=2, sort_keys=True) + "\n")
            markdown = self._markdown_report(report)
            atomic_write_text(config.reports / f"pass_{sequence:06d}.md", markdown)
            self.fabric.con.execute(
                "UPDATE pass_run SET finished_at = ?, stats = ?, report_path = ?, "
                "vault_sequence = ? WHERE id = ?",
                (
                    finished_at,
                    json_dumps(stats),
                    report_path.relative_to(config.root).as_posix(),
                    vault_stats.get("pass"),
                    sequence,
                ),
            )
            self.fabric.vault.write_pass_note(sequence)
            stats["pass"] = sequence
            stats["report"] = report_path.relative_to(config.root).as_posix()
            stats["vault"] = vault_stats
            stats["integrity_ok"] = audit["ok"]
            return report

    @staticmethod
    def _markdown_report(report: dict[str, Any]) -> str:
        stats = report["stats"]
        lines = [
            f"# Memory pass {report['pass']}",
            "",
            f"- started: {report['started_at']}",
            f"- finished: {report['finished_at']}",
            f"- reason: {report['reason']}",
            f"- status: **{report['status']}**",
            "",
            "| Step | Count |",
            "|---|---:|",
            f"| ingested | {stats['ingested']} |",
            f"| duplicates skipped | {stats['duplicates_skipped']} |",
            f"| working promoted | {stats['working_promoted']} |",
            f"| sessions summarised | {stats['sessions_summarized']} |",
            f"| duplicate records merged | {stats['merged']} |",
            f"| contradictions found | {stats['contradictions']} |",
            f"| embeddings refreshed | {stats['embeddings_refreshed']} |",
            f"| assertions synced to graph | {stats['assertions_synced']} |",
            f"| importance recomputed | {stats['importance_updated']} |",
            "",
            f"Vault changes: {report['vault'].get('changed', 0)} notes; "
            f"{report['vault'].get('imported', 0)} imported edits.",
            "",
            f"Integrity: {'PASS' if report['integrity']['ok'] else 'FAIL'}",
            "",
        ]
        if stats.get("errors"):
            lines.append("## Errors")
            for error in stats["errors"]:
                lines.append(f"- `{error['file']}`: {error['error']}")
        return "\n".join(lines) + "\n"
