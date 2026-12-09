"""The MemoryFabric: one object that owns the six stores and every operation.

Stores
------
1. raw evidence        ``store/raw`` + ``raw_blob``
2. records             ``memory_record`` + revisions + FTS5
3. vectors             append-only shard + ``vector_entry``
4. graph               ``graph_node`` / ``graph_edge`` / ``graph_alias``
5. working + sessions  ``working_slot`` / ``session``
6. procedures          ``procedure``

Nothing in this module imports torch. Subsystems (the model, J-space, an MCP
client) receive an instance and use it; they never touch SQLite directly.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ...config import ProjectPaths
from ...util import json_dumps, normalize_text, sha256_text, token_estimate
from .config import MemoryConfig
from .consolidation import Consolidator
from .contradictions import (
    add_assertion,
    assertions_for,
    extract_simple_assertions,
    list_open,
)
from .contradictions import (
    resolve as resolve_contradiction,
)
from .contradictions import (
    stats as contradiction_stats,
)
from .db import connect
from .db import transaction as db_transaction
from .dedupe import DuplicateDetector
from .embeddings import Embedder, VectorIndex, get_embedder, register_embedder
from .graph import GraphStore, graph_evidence_items
from .integrity import IntegrityService
from .lexical import LexicalIndex
from .raw_store import RawStore
from .records import KINDS, RecordStore
from .retrieval import EvidenceItem, EvidencePack, Retriever, render_evidence_pack
from .vault_mirror import VaultMirror

VERSION = "0.1.0"


# Only an explicit denial is negative. An unset polarity (0, "", None or
# unknown text) means "unspecified" and stays affirmative; it used to be read
# as a denial, which turned a missing field into a contradiction (ML-29).
_NEGATIVE_VALUES = frozenset({"-1", "false", "no", "negative", "denies", "deny"})
_POSITIVE_VALUES = frozenset({"1", "true", "yes", "positive", "affirms", "asserts"})


def _polarity(value: Any) -> int:
    """Map a stored polarity to 1 or -1; unspecified is affirmative."""

    if isinstance(value, bool):
        return 1 if value else -1
    if isinstance(value, (int, float)):
        return -1 if value < 0 else 1
    token = str(value).strip().lower()
    if token in _NEGATIVE_VALUES:
        return -1
    if token in _POSITIVE_VALUES or token == "":
        return 1
    return 1


class MemoryFabric:
    def __init__(
        self,
        config: MemoryConfig | None = None,
        connection=None,
        embedder: Embedder | None = None,
    ) -> None:
        self.config = config or MemoryConfig.from_paths()
        self.config.ensure()
        self.con = connection or connect(self.config.db_path)
        self._owns_connection = connection is None
        self._tx_depth = 0
        self.raw = RawStore(self.config.store, self.con)
        self.records = RecordStore(self.con)
        self.lexical = LexicalIndex(self.con)
        self.embedder = embedder or get_embedder(self.config.embedder or None)
        self.vector = VectorIndex(
            self.config.store, self.con, self.embedder.name, self.embedder.dim
        )
        self.graph = GraphStore(self.con)
        self.retriever = Retriever(
            self.config,
            self.records,
            self.lexical,
            self.embedder,
            self.con,
            vector_index=self.vector,
        )
        self.detector = DuplicateDetector(self.records)
        self.integrity = IntegrityService(self)
        self.vault = VaultMirror(self)
        self.consolidator = Consolidator(self)
        # One retriever pair per fabric: rebuilding GraphRAG on every access
        # threw away its configuration and made limits hard to set (XL-10).
        self._graphrag = None

    # -- lifecycle ----------------------------------------------------------

    def close(self) -> None:
        if self._owns_connection:
            self.con.close()

    def __enter__(self) -> MemoryFabric:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def _discard_pending_raw(self, mark: int = 0) -> int:
        """Remove raw files written since ``mark``; a rollback must not orphan them."""

        removed = 0
        for path in self.raw.pending[mark:]:
            try:
                path.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
        del self.raw.pending[mark:]
        return removed

    @contextmanager
    def transaction(self):
        if self._tx_depth:
            # A nested block is a SAVEPOINT, so one bad inbox file rolls back
            # only its own writes and the outer pass still commits (ML-12).
            name = f"bubba_sp_{self._tx_depth}"
            mark = len(self.raw.pending)
            self.con.execute(f"SAVEPOINT {name}")
            self._tx_depth += 1
            try:
                yield self.con
            except BaseException:
                self.con.execute(f"ROLLBACK TO {name}")
                self.con.execute(f"RELEASE {name}")
                self._discard_pending_raw(mark)
                raise
            else:
                self.con.execute(f"RELEASE {name}")
            finally:
                self._tx_depth -= 1
            return
        # A put() outside any transaction must not be deleted by a later
        # rollback: only files written inside this transaction are pending.
        self.raw.pending.clear()
        with db_transaction(self.con):
            self._tx_depth = 1
            try:
                yield self.con
            except BaseException:
                self._discard_pending_raw(0)
                raise
            else:
                self.raw.pending.clear()
            finally:
                self._tx_depth = 0

    # -- sessions -----------------------------------------------------------

    def _default_session(self) -> str:
        row = self.con.execute(
            "SELECT id FROM session WHERE status = 'open' AND label = 'agent' "
            "ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        if row is not None:
            return row["id"]
        return self.records.start_session(label="agent", meta={"auto": True})

    def start_session(self, label: str | None = None, meta: dict[str, Any] | None = None) -> str:
        return self.records.start_session(label=label, meta=meta)

    def end_session(self, session_id: str) -> None:
        self.records.end_session(session_id)

    def put_working(
        self, session_id: str, key: str, value: Any, ttl_seconds: int | None = None
    ) -> None:
        self.records.put_working(session_id, key, value, ttl_seconds=ttl_seconds)

    def working(self, session_id: str) -> dict[str, Any]:
        return self.records.working(session_id)

    # -- observation --------------------------------------------------------

    def observe(
        self,
        text: str,
        *,
        kind: str = "episodic",
        tags: Sequence[str] = (),
        facts: Sequence[dict[str, Any]] | None = None,
        entities: Sequence[dict[str, Any]] | None = None,
        relations: Sequence[dict[str, Any]] | None = None,
        session_id: str | None = None,
        scope: str = "global",
        confidence: float = 0.5,
        summary: str | None = None,
        meta: dict[str, Any] | None = None,
        raw_meta: dict[str, Any] | None = None,
        extract: bool = True,
    ) -> dict[str, Any]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("observed text must be a non-empty string")
        if kind not in KINDS:
            raise ValueError(f"unknown record kind {kind!r}")
        with self.transaction():
            raw_id = self.raw.put_text(
                text, media_type="text/plain", meta={"kind": "observation", **(raw_meta or {})}
            )
            canonical_hash = sha256_text(normalize_text(text))
            existing = self.records.find_by_hash(canonical_hash)
            if (
                existing is not None
                and not existing["tombstoned"]
                and existing["status"] in ("active", "disputed")
            ):
                # A duplicate body is not a duplicate observation: the new
                # entities, relations and facts still belong to the record
                # (GK-05). Only the record body is reused.
                self.records.add_source(existing["id"], raw_id)
                assertion_ids, node_ids, edge_ids = self._ingest_claims(
                    existing["id"],
                    text,
                    facts=facts,
                    entities=entities,
                    relations=relations,
                    confidence=confidence,
                    extract=extract,
                )
                return {
                    "record_id": existing["id"],
                    "created": False,
                    "duplicate": True,
                    "raw_id": raw_id,
                    "session_id": existing["session_id"],
                    "assertions": assertion_ids,
                    "nodes": node_ids,
                    "edges": edge_ids,
                }
            effective_session = session_id or self._default_session()
            record_id = self.records.create(
                kind,
                text,
                scope=scope,
                session_id=effective_session,
                raw_id=raw_id,
                confidence=confidence,
                tags=tags,
                summary=summary,
                meta=meta,
                extractor_version=self.config.extractor_version,
            )
            assertion_ids, node_ids, edge_ids = self._ingest_claims(
                record_id,
                text,
                facts=facts,
                entities=entities,
                relations=relations,
                confidence=confidence,
                extract=extract,
            )
            vector_text = text if not summary else f"{text}\n{summary}"
            record = self.records.require(record_id)
            self.vector.upsert(
                record_id,
                self.embedder.embed([vector_text])[0],
                record["content_hash"],
            )
            return {
                "record_id": record_id,
                "created": True,
                "duplicate": False,
                "raw_id": raw_id,
                "session_id": effective_session,
                "assertions": assertion_ids,
                "nodes": node_ids,
                "edges": edge_ids,
            }

    def _ingest_claims(
        self,
        record_id: str,
        text: str,
        *,
        facts: Sequence[dict[str, Any]] | None,
        entities: Sequence[dict[str, Any]] | None,
        relations: Sequence[dict[str, Any]] | None,
        confidence: float,
        extract: bool,
    ) -> tuple[list[str], list[str], list[str]]:
        """Attach facts, entities and relations to a record.

        Shared by the new-record path and the duplicate path, so a repeated
        observation still contributes its claims (GK-05).
        """

        assertion_ids: list[str] = []
        if extract:
            extracted = extract_simple_assertions(text)
            facts = list(facts or []) + extracted
        for fact in facts or []:
            if not isinstance(fact, dict) or "subject" not in fact or "object" not in fact:
                raise ValueError("each fact needs 'subject' and 'object'")
            fact_meta = {
                key: fact[key]
                for key in ("subject_type", "object_type", "source", "quote", "extractor")
                if key in fact
            }
            # Keep the provenance of the extraction, not just the fact: a
            # regex-derived assertion must not look like a caller-supplied one
            # (XL-07). An explicit fact is labelled as such, never as regex.
            if fact.get("extractor"):
                fact_meta["extraction"] = "regex"
            else:
                fact_meta["extraction"] = str(fact.get("extraction", "explicit"))
            assertion_ids.append(
                add_assertion(
                    self.con,
                    record_id,
                    str(fact["subject"]),
                    str(fact.get("predicate", "related_to")),
                    str(fact["object"]),
                    _polarity(fact.get("polarity", 1)),
                    float(fact.get("confidence", confidence)),
                    meta=fact_meta,
                )
            )
        node_ids: list[str] = []
        for entity in entities or []:
            if not isinstance(entity, dict) or not entity.get("name"):
                raise ValueError("each entity needs a 'name'")
            node_ids.append(
                self.graph.upsert_node(
                    str(entity.get("type", "entity")),
                    str(entity["name"]),
                    aliases=tuple(entity.get("aliases", ())),
                    attributes=dict(entity.get("attributes", {})),
                    confidence=float(entity.get("confidence", confidence)),
                    source_record=record_id,
                )
            )
        edge_ids: list[str] = []
        for relation in relations or []:
            if not isinstance(relation, dict) or "src" not in relation or "dst" not in relation:
                raise ValueError("each relation needs 'src' and 'dst'")
            source_id = self._node_for(
                relation["src"], relation.get("src_type", "entity"), record_id, confidence
            )
            target_id = self._node_for(
                relation["dst"], relation.get("dst_type", "entity"), record_id, confidence
            )
            edge_ids.append(
                self.graph.add_edge(
                    source_id,
                    target_id,
                    str(relation.get("relation", "related_to")),
                    qualifiers=dict(relation.get("qualifiers", {})),
                    valid_from=relation.get("valid_from"),
                    valid_to=relation.get("valid_to"),
                    source_record=record_id,
                    confidence=float(relation.get("confidence", confidence)),
                )
            )
        return assertion_ids, node_ids, edge_ids

    def _node_for(self, value: str, type_: str, record_id: str, confidence: float) -> str:
        if value.startswith("nod_"):
            if self.graph.node(value) is None:
                raise KeyError(f"no graph node {value!r}")
            return value
        node_id = self.graph.resolve(value, type_)
        if node_id is not None:
            return node_id
        return self.graph.upsert_node(type_, value, confidence=confidence, source_record=record_id)

    # -- retrieval ----------------------------------------------------------

    def search(
        self, query: str, limit: int = 20, kinds: Iterable[str] | None = None
    ) -> list[dict[str, Any]]:
        return [hit.to_dict() for hit in self.retriever.search(query, limit=limit, kinds=kinds)]

    def pack(
        self,
        query: str,
        budget: str = "standard",
        max_tokens: int | None = None,
        reason: str | None = None,
        kinds: Iterable[str] | None = None,
        include_graph: bool = True,
        persist: bool = True,
    ) -> EvidencePack:
        # GraphRAG owns both retrieval paths so graph expansion and the stored
        # evidence-plan metadata cannot diverge.
        if include_graph:
            return self.graphrag.retrieve(
                query,
                budget=budget,
                max_tokens=max_tokens,
                reason=reason,
                kinds=kinds,
                persist=persist,
            )
        return self.graphrag.vector_only(
            query,
            budget=budget,
            max_tokens=max_tokens,
            reason=reason,
            kinds=kinds,
            persist=persist,
        )

    def prune_evidence_packs(self, keep: int | None = None) -> int:
        """Keep the newest ``keep`` packs and delete the rest (ML-17 / GR-04)."""

        keep = self.config.evidence_pack_retention if keep is None else int(keep)
        if keep < 0:
            raise ValueError("keep must be non-negative")
        if keep == 0:
            cursor = self.con.execute("DELETE FROM evidence_pack")
            return int(cursor.rowcount)
        cursor = self.con.execute(
            "DELETE FROM evidence_pack WHERE id NOT IN ("
            "SELECT id FROM evidence_pack ORDER BY created_at DESC, rowid DESC LIMIT ?)",
            (keep,),
        )
        return int(cursor.rowcount)

    def derive_associative(self) -> dict[str, int]:
        """Derive rebuildable associative links from the typed graph.

        An associative record is a view over an edge, not a second source of
        truth: it names the edge and the source record, and it can be deleted
        and recreated without touching the graph or raw bytes.
        """

        created = 0
        skipped = 0
        edges = self.graph.edges()
        for edge in edges:
            src = self.graph.node(edge["src"])
            dst = self.graph.node(edge["dst"])
            if src is None or dst is None:
                continue
            content = f"{src['name']} ({src['type']}) --{edge['relation']}--> {dst['name']} ({dst['type']})"
            canonical = normalize_text(content)
            existing = self.records.find_by_hash(sha256_text(canonical))
            if existing is not None and not existing["tombstoned"]:
                skipped += 1
                continue
            source_record = edge.get("source_record")
            source = self.records.get(source_record) if source_record else None
            raw_id = source.get("raw_id") if source else None
            if raw_id is None:
                skipped += 1
                continue
            record_id = self.records.create(
                "associative",
                content,
                raw_id=raw_id,
                confidence=float(edge.get("confidence", 0.5)),
                importance=0.55,
                tags=["derived", "associative"],
                summary=f"Graph link {edge['relation']}",
                meta={
                    "derived": True,
                    "edge_id": edge["id"],
                    "source_record": source_record,
                    "extractor_version": self.config.extractor_version,
                },
                extractor_version=self.config.extractor_version,
            )
            record = self.records.require(record_id)
            self.vector.upsert(
                record_id,
                self.embedder.embed([content])[0],
                record["content_hash"],
            )
            created += 1
        return {"created": created, "skipped": skipped, "edges": len(edges)}

    def rebuild_associative(self) -> dict[str, int]:
        """Drop derived associative views and rebuild them from the graph."""

        rows = self.con.execute(
            "SELECT id FROM memory_record WHERE kind = 'associative' AND tombstoned = 0"
        ).fetchall()
        removed = 0
        for row in rows:
            record = self.records.get(row["id"])
            if record is None or not (record.get("meta") or {}).get("derived"):
                continue
            self.forget(row["id"], reason="rebuild-associative", purge_raw=False)
            removed += 1
        result = self.derive_associative()
        result["removed"] = removed
        return result

    @property
    def graphrag(self):
        """The bounded graph-expansion retriever over this fabric's stores."""

        if self._graphrag is None:
            from .graphrag import GraphRAG

            self._graphrag = GraphRAG(self.retriever, self.graph, raw_store=self.raw)
        return self._graphrag

    def evidence(self, query: str, **kwargs: Any) -> dict[str, Any]:
        pack = self.pack(query, **kwargs)
        payload = pack.to_dict()
        payload["rendered"] = pack.rendered
        return payload

    # -- mutation -----------------------------------------------------------

    def edit(
        self,
        record_id: str,
        *,
        content: str | None = None,
        summary: str | None = None,
        confidence: float | None = None,
        tags: Sequence[str] | None = None,
        reason: str = "edit",
        actor: str = "human",
    ) -> dict[str, Any]:
        with self.transaction():
            before = self.records.require(record_id)
            revision = self.records.edit(
                record_id,
                content=content,
                summary=summary,
                confidence=confidence,
                tags=tags,
                reason=reason,
                actor=actor,
            )
            after = self.records.require(record_id)
            changed = normalize_text(after["content"]) != normalize_text(before["content"])
            if changed:
                self.vector.upsert(
                    record_id,
                    self.embedder.embed([after["content"]])[0],
                    after["content_hash"],
                )
            return {
                "record_id": record_id,
                "revision": revision,
                "changed": changed,
                "status": after["status"],
            }

    def _purge_assertions(self, record_id: str) -> int:
        """Delete the record's assertions and any contradiction that cites them."""

        rows = self.con.execute(
            "SELECT id FROM assertion WHERE record_id = ?", (record_id,)
        ).fetchall()
        assertion_ids = [row["id"] for row in rows]
        if not assertion_ids:
            return 0
        placeholders = ",".join("?" for _ in assertion_ids)
        self.con.execute(
            f"DELETE FROM contradiction WHERE assertion_a IN ({placeholders}) "
            f"OR assertion_b IN ({placeholders})",
            (*assertion_ids, *assertion_ids),
        )
        self.con.execute("DELETE FROM assertion WHERE record_id = ?", (record_id,))
        return len(assertion_ids)

    def _redact_evidence_packs(self, record_id: str) -> int:
        """Remove a forgotten record from every stored evidence pack.

        The pack row is kept as an audit trail, but its rendered text and item
        list are rebuilt without the forgotten record. Deleting the row instead
        would hide that the pack ever existed.
        """

        rows = self.con.execute(
            "SELECT id, query, budget, tokens, sources FROM evidence_pack"
        ).fetchall()
        redacted = 0
        for row in rows:
            try:
                items = json.loads(row["sources"] or "[]")
            except (TypeError, ValueError):
                continue
            if not isinstance(items, list):
                continue
            kept = [
                item
                for item in items
                if not (isinstance(item, dict) and item.get("record_id") == record_id)
            ]
            if len(kept) == len(items):
                continue
            rebuilt = [
                EvidenceItem(
                    record_id=str(item.get("record_id") or ""),
                    kind=str(item.get("kind") or "unknown"),
                    quote=str(item.get("quote") or ""),
                    summary=item.get("summary"),
                    confidence=float(item.get("confidence") or 0.0),
                    channels=list(item.get("channels") or []),
                    source_ids=list(item.get("source_ids") or []),
                    truncated=bool(item.get("truncated")),
                )
                for item in kept
                if isinstance(item, dict)
            ]
            # The stored numbers must describe the stored text, so recompute
            # both from the surviving items with the pack builder's arithmetic.
            tokens = sum(
                token_estimate(item.quote) + (token_estimate(item.summary) if item.summary else 0)
                for item in rebuilt
            )
            confidence = sum(item.confidence for item in rebuilt) / len(rebuilt) if rebuilt else 0.0
            rendered = render_evidence_pack(row["query"], row["budget"], rebuilt, tokens)
            self.con.execute(
                "UPDATE evidence_pack SET sources = ?, rendered = ?, tokens = ?, "
                "confidence = ? WHERE id = ?",
                (
                    json_dumps([item.to_dict() for item in rebuilt]),
                    rendered,
                    tokens,
                    confidence,
                    row["id"],
                ),
            )
            redacted += 1
        return redacted

    def _vault_note_path(self, record: dict[str, Any]) -> Path | None:
        """The mirror note for a record, using the mirror's own stem rule."""

        vault = getattr(self, "vault", None)
        root = getattr(vault, "vault", None)
        stem = getattr(vault, "_memory_stem", None)
        if root is None or not callable(stem):
            return None
        try:
            return Path(root) / "01-Memory" / f"{stem(record)}.md"
        except (IndexError, KeyError, TypeError, ValueError):
            # A tombstoned record can have an empty body, so the mirror's title
            # rule cannot build a stem. There is nothing left to remove.
            return None

    @staticmethod
    def _unlink_note(path: Path | None) -> str | None:
        """Delete one mirror note; a missing file or a read-only vault is a no-op."""

        if path is None:
            return None
        try:
            if not path.is_file():
                return None
            path.unlink()
        except OSError:
            return None
        return str(path)

    def forget(
        self, record_id: str, reason: str = "forget", purge_raw: bool = True
    ) -> dict[str, Any]:
        with self.transaction():
            record = self.records.require(record_id)
            raw_ids = [source["raw_id"] for source in record.get("sources", [])]
            if record.get("raw_id") and record["raw_id"] not in raw_ids:
                raw_ids.append(record["raw_id"])
            self.records.tombstone(record_id, reason=reason)
            self.vector.delete(record_id)
            graph_result = self.graph.remove_record_mentions(record_id)
            assertions_removed = self._purge_assertions(record_id)
            packs_redacted = self._redact_evidence_packs(record_id)
            purged: list[str] = []
            if purge_raw:
                for raw_id in raw_ids:
                    if self.raw.refcount(raw_id) == 0 and self.raw.exists(raw_id):
                        self.raw.purge(raw_id, force=True)
                        purged.append(raw_id)
            audit = self.integrity.deletion_audit(record_id)
            note_path = self._vault_note_path(record)
            result = {
                "record_id": record_id,
                "deleted": True,
                "raw_purged": purged,
                "graph": graph_result,
                "assertions_removed": assertions_removed,
                "packs_redacted": packs_redacted,
                "audit": audit,
            }
        # The mirror note is removed only after the transaction commits, so a
        # rollback never leaves the store without its mirror.
        result["vault_note_removed"] = self._unlink_note(note_path)
        return result

    def supersede(self, old_id: str, new_id: str, reason: str = "superseded") -> None:
        with self.transaction():
            self.records.supersede(old_id, new_id, reason=reason)

    def add_fact(
        self,
        record_id: str,
        subject: str,
        predicate: str,
        object_: str,
        polarity: Any = 1,
        confidence: float = 0.6,
        subject_type: str = "concept",
        object_type: str = "concept",
    ) -> dict[str, Any]:
        with self.transaction():
            assertion_id = add_assertion(
                self.con,
                record_id,
                subject,
                predicate,
                object_,
                _polarity(polarity),
                confidence,
                meta={"subject_type": subject_type, "object_type": object_type},
            )
            subject_node = self.graph.upsert_node(
                subject_type, subject, confidence=confidence, source_record=record_id
            )
            object_node = self.graph.upsert_node(
                object_type, object_, confidence=confidence, source_record=record_id
            )
            relation = predicate if _polarity(polarity) > 0 else f"not_{predicate}"
            edge_id = self.graph.add_edge(
                subject_node,
                object_node,
                relation,
                source_record=record_id,
                confidence=confidence,
            )
            return {"assertion_id": assertion_id, "edge_id": edge_id}

    # -- contradictions -----------------------------------------------------

    def contradictions(self) -> list[dict[str, Any]]:
        return list_open(self.con)

    def _mark_losing_edge(self, assertion_id: str) -> int:
        """Close the graph edge that the rejected assertion created (GK-02).

        Without this the graph keeps asserting both sides of a resolved
        contradiction, because ``add_edge`` only ever raises confidence.
        """

        row = self.con.execute(
            "SELECT record_id, predicate, polarity FROM assertion WHERE id = ?",
            (assertion_id,),
        ).fetchone()
        if row is None:
            return 0
        relation = str(row["predicate"])
        if int(row["polarity"]) < 0:
            relation = "not_" + relation
        relation_key = re.sub(r"[^a-z0-9_]+", "_", relation.casefold()).strip("_")
        cursor = self.con.execute(
            "UPDATE graph_edge SET status = 'contradicted' "
            "WHERE source_record = ? AND relation = ? AND status = 'asserted'",
            (row["record_id"], relation_key),
        )
        return int(cursor.rowcount)

    def resolve_contradiction(
        self, contradiction_id: str, resolution: str, winner: str | None = None
    ) -> dict[str, Any]:
        with self.transaction():
            row = self.con.execute(
                "SELECT assertion_a, assertion_b FROM contradiction WHERE id = ?",
                (contradiction_id,),
            ).fetchone()
            result = resolve_contradiction(self.con, contradiction_id, resolution, winner)
            if row is not None and winner in (row["assertion_a"], row["assertion_b"]):
                loser = row["assertion_b"] if winner == row["assertion_a"] else row["assertion_a"]
                result["edges_contradicted"] = self._mark_losing_edge(loser)
            return result

    def assertions(self, record_id: str) -> list[dict[str, Any]]:
        return assertions_for(self.con, record_id)

    # -- procedures ---------------------------------------------------------

    def add_procedure(
        self,
        name: str,
        steps: Sequence[str],
        trigger: str | None = None,
        preconditions: Sequence[str] = (),
    ) -> str:
        return self.records.add_procedure(name, steps, trigger, preconditions)

    def record_procedure_outcome(self, procedure_id: str, success: bool) -> None:
        self.records.record_procedure_outcome(procedure_id, success)

    def procedures(self) -> list[dict[str, Any]]:
        return self.records.procedures()

    # -- upkeep -------------------------------------------------------------

    def pass_(self, reason: str = "manual") -> dict[str, Any]:
        return self.consolidator.run(reason=reason)

    def ingest_inbox(self) -> dict[str, Any]:
        stats: dict[str, Any] = {
            "ingested": 0,
            "duplicates_skipped": 0,
            "errors": [],
        }
        with self.transaction():
            self.consolidator._ingest_inbox(stats)
        return stats

    def export_vault(self) -> dict[str, Any]:
        return self.vault.sync()

    def audit(self) -> dict[str, Any]:
        result = self.integrity.audit()
        result["report"] = self.integrity.write_report(result)
        return result

    # -- stats --------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        record_stats = self.records.stats()
        open_contradictions = contradiction_stats(self.con)
        passes = self.con.execute("SELECT COUNT(*) AS n FROM pass_run").fetchone()["n"]
        vectors = self.vector.stats()
        return {
            "version": VERSION,
            "root": str(self.config.root),
            "vault": str(self.config.vault),
            "database": str(self.config.db_path),
            "embedder": self.embedder.name,
            "records": record_stats["records"],
            "by_kind": record_stats["by_kind"],
            "disputed": record_stats["disputed"],
            "sessions": record_stats["sessions"],
            "procedures": record_stats["procedures"],
            "raw": self.raw.stats(),
            "lexical_documents": self.lexical.document_count(),
            "vectors": vectors,
            "graph": self.graph.stats(),
            "contradictions": open_contradictions,
            "passes": int(passes),
            "last_pass": (self.con.execute("SELECT MAX(id) AS n FROM pass_run").fetchone()["n"]),
        }


def open_memory(root: str | Path | None = None, embedder: Embedder | None = None) -> MemoryFabric:
    paths = ProjectPaths.from_env(root) if root else ProjectPaths.from_env()
    return MemoryFabric(MemoryConfig.from_paths(paths), embedder=embedder)


__all__ = [
    "MemoryFabric",
    "open_memory",
    "register_embedder",
    "graph_evidence_items",
    "VERSION",
]
