"""A typed knowledge graph with aliases, temporal validity and bounded traversal.

Nodes and edges carry confidence and source assertions. Updates are additive;
deletion removes the mentions sourced by a forgotten record and any node that
becomes an orphan. Traversal is bounded by hops, nodes and edges.

GraphRAG is a *retrieval strategy*: seed nodes from the query and from the top
retrieved records, expand a bounded neighbourhood, and emit cited evidence
items. It is compared against vector-only retrieval at the same token budget.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import deque
from collections.abc import Iterable, Sequence
from typing import Any

from ...log import get_logger
from ...util import new_id, now_iso
from .normalize import normalize_name, normalize_relation
from .retrieval import EvidenceItem

LOG = get_logger("memory.graph")

# Graph evidence cites edges and nodes, not records. A caller can tell the two
# apart with this prefix instead of guessing from the id shape (GR-09).
GRAPH_CITATION_PREFIX = "graph:"


def is_graph_citation(value: str | None) -> bool:
    return bool(value) and str(value).startswith(GRAPH_CITATION_PREFIX)


def _valid_at(edge: dict[str, Any], as_of: str | None) -> bool:
    if as_of is None:
        return True
    if edge.get("valid_from") and edge["valid_from"] > as_of:
        return False
    if edge.get("valid_to") and edge["valid_to"] < as_of:
        return False
    return True


class GraphStore:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.con = connection

    # -- nodes --------------------------------------------------------------

    def upsert_node(
        self,
        type_: str,
        name: str,
        aliases: Sequence[str] = (),
        attributes: dict[str, Any] | None = None,
        confidence: float = 0.5,
        source_record: str | None = None,
    ) -> str:
        if not type_ or not name:
            raise ValueError("node type and name must not be empty")
        if not 0.0 <= float(confidence) <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        name_key = normalize_name(name)
        if not name_key:
            raise ValueError("node name normalises to nothing")
        existing = self.con.execute(
            "SELECT * FROM graph_node WHERE name_key = ? AND type = ?", (name_key, type_)
        ).fetchone()
        if existing is None:
            alias_hit = self._find_by_alias(name_key, type_)
            if alias_hit is not None:
                self.add_alias(alias_hit["id"], name)
                return alias_hit["id"]
            node_id = new_id("nod")
            timestamp = now_iso()
            self.con.execute(
                "INSERT INTO graph_node(id, type, name, name_key, aliases, attributes, "
                "confidence, source_record, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    node_id,
                    type_,
                    name.strip(),
                    name_key,
                    json.dumps(list(dict.fromkeys(aliases))),
                    json.dumps(attributes or {}),
                    float(confidence),
                    source_record,
                    timestamp,
                    timestamp,
                ),
            )
            for alias in aliases:
                key = normalize_name(alias)
                if key:
                    self.con.execute(
                        "INSERT OR IGNORE INTO graph_alias(node_id, alias_key) VALUES (?, ?)",
                        (node_id, key),
                    )
            return node_id
        node = dict(existing)
        merged_aliases = list(dict.fromkeys(list(json.loads(node["aliases"])) + list(aliases)))
        merged_attributes = {**json.loads(node["attributes"]), **(attributes or {})}
        if (
            merged_aliases == list(json.loads(node["aliases"]))
            and merged_attributes == json.loads(node["attributes"])
            and float(confidence) <= float(node["confidence"])
            and (node.get("source_record") is not None or source_record is None)
        ):
            return node["id"]
        self.con.execute(
            "UPDATE graph_node SET aliases = ?, attributes = ?, confidence = MAX(confidence, ?), "
            "updated_at = ?, source_record = COALESCE(source_record, ?) WHERE id = ?",
            (
                json.dumps(merged_aliases),
                json.dumps(merged_attributes),
                float(confidence),
                now_iso(),
                source_record,
                node["id"],
            ),
        )
        for alias in merged_aliases:
            key = normalize_name(alias)
            if key:
                self.con.execute(
                    "INSERT OR IGNORE INTO graph_alias(node_id, alias_key) VALUES (?, ?)",
                    (node["id"], key),
                )
        return node["id"]

    def add_alias(self, node_id: str, alias: str) -> None:
        node = self.node(node_id)
        if node is None:
            raise KeyError(f"no node {node_id!r}")
        key = normalize_name(alias)
        if not key:
            raise ValueError("alias normalises to nothing")
        # An alias key belongs to one node (GK-08): move it off any other node so
        # a lookup cannot resolve to two entities.
        others = self.con.execute(
            "SELECT node_id FROM graph_alias WHERE alias_key = ? AND node_id != ?",
            (key, node_id),
        ).fetchall()
        for other in others:
            self.con.execute(
                "DELETE FROM graph_alias WHERE node_id = ? AND alias_key = ?",
                (other["node_id"], key),
            )
            self._drop_alias_from_json(other["node_id"], key)
        self.con.execute(
            "INSERT OR IGNORE INTO graph_alias(node_id, alias_key) VALUES (?, ?)",
            (node_id, key),
        )
        aliases = list(dict.fromkeys(list(node["aliases"]) + [alias.strip()]))
        self.con.execute(
            "UPDATE graph_node SET aliases = ?, updated_at = ? WHERE id = ?",
            (json.dumps(aliases), now_iso(), node_id),
        )

    def _drop_alias_from_json(self, node_id: str, key: str) -> None:
        node = self.node(node_id)
        if node is None:
            return
        kept = [alias for alias in node["aliases"] if normalize_name(alias) != key]
        if kept != node["aliases"]:
            self.con.execute(
                "UPDATE graph_node SET aliases = ?, updated_at = ? WHERE id = ?",
                (json.dumps(kept), now_iso(), node_id),
            )

    def _find_by_alias(self, alias_key: str, type_: str | None = None) -> dict[str, Any] | None:
        sql = (
            "SELECT n.* FROM graph_alias a JOIN graph_node n ON n.id = a.node_id "
            "WHERE a.alias_key = ?"
        )
        parameters: list[Any] = [alias_key]
        if type_ is not None:
            sql += " AND n.type = ?"
            parameters.append(type_)
        sql += " ORDER BY n.confidence DESC LIMIT 1"
        row = self.con.execute(sql, parameters).fetchone()
        return dict(row) if row is not None else None

    def merge_nodes(self, source_id: str, target_id: str) -> dict[str, int]:
        """Fold ``source_id`` into ``target_id`` and remove the duplicate (GK-08)."""

        if source_id == target_id:
            raise ValueError("cannot merge a node into itself")
        source = self.node(source_id)
        target = self.node(target_id)
        if source is None or target is None:
            raise KeyError("both nodes must exist")
        moved = int(
            self.con.execute(
                "UPDATE graph_edge SET src = ? WHERE src = ?", (target_id, source_id)
            ).rowcount
        )
        moved += int(
            self.con.execute(
                "UPDATE graph_edge SET dst = ? WHERE dst = ?", (target_id, source_id)
            ).rowcount
        )
        alias_rows = self.con.execute(
            "SELECT alias_key FROM graph_alias WHERE node_id = ?", (source_id,)
        ).fetchall()
        for row in alias_rows:
            self.con.execute(
                "DELETE FROM graph_alias WHERE node_id = ? AND alias_key = ?",
                (source_id, row["alias_key"]),
            )
            self.con.execute(
                "INSERT OR IGNORE INTO graph_alias(node_id, alias_key) VALUES (?, ?)",
                (target_id, row["alias_key"]),
            )
        # The merged node answers to the old name too.
        self.con.execute(
            "INSERT OR IGNORE INTO graph_alias(node_id, alias_key) VALUES (?, ?)",
            (target_id, normalize_name(source["name"])),
        )
        merged_aliases = list(
            dict.fromkeys(list(target["aliases"]) + list(source["aliases"]) + [source["name"]])
        )
        merged_attributes = {**source["attributes"], **target["attributes"]}
        self.con.execute(
            "UPDATE graph_node SET aliases = ?, attributes = ?, "
            "confidence = MAX(confidence, ?), updated_at = ? WHERE id = ?",
            (
                json.dumps(merged_aliases),
                json.dumps(merged_attributes),
                float(source["confidence"]),
                now_iso(),
                target_id,
            ),
        )
        self.con.execute("DELETE FROM graph_alias WHERE node_id = ?", (source_id,))
        self.con.execute("DELETE FROM graph_node WHERE id = ?", (source_id,))
        # A merge can create a self-edge; drop it and any orphaned provenance.
        self.con.execute("DELETE FROM graph_edge WHERE src = ? AND dst = ?", (target_id, target_id))
        self.con.execute(
            "DELETE FROM graph_edge_source WHERE edge_id NOT IN (SELECT id FROM graph_edge)"
        )
        return {"edges_moved": moved, "aliases_moved": len(alias_rows)}

    def node(self, node_id: str) -> dict[str, Any] | None:
        row = self.con.execute("SELECT * FROM graph_node WHERE id = ?", (node_id,)).fetchone()
        if row is None:
            return None
        node = dict(row)
        node["aliases"] = json.loads(node["aliases"])
        node["attributes"] = json.loads(node["attributes"])
        return node

    def _existing_ids(self, node_ids: Sequence[str]) -> set[str]:
        ids = [node_id for node_id in node_ids if node_id]
        if not ids:
            return set()
        placeholders = ",".join("?" * len(ids))
        rows = self.con.execute(
            f"SELECT id FROM graph_node WHERE id IN ({placeholders})", tuple(ids)
        ).fetchall()
        return {row["id"] for row in rows}

    def _nodes_by_ids(self, node_ids: Sequence[str]) -> list[dict[str, Any]]:
        """Fetch many nodes in one query, in the order given (GK-18)."""

        ids = list(dict.fromkeys(node_ids))
        if not ids:
            return []
        placeholders = ",".join("?" * len(ids))
        rows = self.con.execute(
            f"SELECT * FROM graph_node WHERE id IN ({placeholders})", tuple(ids)
        ).fetchall()
        by_id: dict[str, dict[str, Any]] = {}
        for row in rows:
            node = dict(row)
            node["aliases"] = json.loads(node["aliases"])
            node["attributes"] = json.loads(node["attributes"])
            by_id[node["id"]] = node
        return [by_id[node_id] for node_id in ids if node_id in by_id]

    def resolve(self, name: str, type_: str | None = None) -> str | None:
        key = normalize_name(name)
        if not key:
            return None
        if type_ is not None:
            # A typed lookup never falls back to another type (GK-06): two
            # entities that share a name must stay two nodes.
            row = self.con.execute(
                "SELECT id FROM graph_node WHERE name_key = ? AND type = ?", (key, type_)
            ).fetchone()
            if row is not None:
                return row["id"]
            alias = self._find_by_alias(key, type_)
            return alias["id"] if alias is not None else None
        row = self.con.execute(
            "SELECT id FROM graph_node WHERE name_key = ? ORDER BY confidence DESC LIMIT 1",
            (key,),
        ).fetchone()
        if row is not None:
            return row["id"]
        alias = self._find_by_alias(key)
        return alias["id"] if alias is not None else None

    def nodes(self, limit: int = 500) -> list[dict[str, Any]]:
        rows = self.con.execute(
            "SELECT * FROM graph_node ORDER BY updated_at DESC LIMIT ?", (limit,)
        ).fetchall()
        result = []
        for row in rows:
            node = dict(row)
            node["aliases"] = json.loads(node["aliases"])
            node["attributes"] = json.loads(node["attributes"])
            result.append(node)
        return result

    # -- edges --------------------------------------------------------------

    def add_edge(
        self,
        src: str,
        dst: str,
        relation: str,
        *,
        qualifiers: dict[str, Any] | None = None,
        valid_from: str | None = None,
        valid_to: str | None = None,
        source_record: str | None = None,
        confidence: float = 0.5,
        status: str = "asserted",
    ) -> str:
        if self.node(src) is None or self.node(dst) is None:
            raise KeyError("both edge endpoints must exist")
        relation_key = normalize_relation(relation)
        if not relation_key:
            raise ValueError("relation must not be empty")
        # One fact is one edge, however many records assert it (GK-10). The key
        # is the fact and its start; a close (valid_to) or a status change is
        # applied to the existing edge instead of being dropped (GK-04).
        existing = self.con.execute(
            "SELECT * FROM graph_edge WHERE src = ? AND dst = ? AND relation = ? "
            "AND COALESCE(valid_from, '') = COALESCE(?, '') LIMIT 1",
            (src, dst, relation_key, valid_from),
        ).fetchone()
        if existing is not None:
            row = dict(existing)
            if row.get("valid_to") is not None and valid_to is None:
                # A fresh assertion after a close starts a new fact period.
                existing = None
            else:
                merged_qualifiers = {
                    **json.loads(row.get("qualifiers") or "{}"),
                    **(qualifiers or {}),
                }
                new_valid_to = valid_to if valid_to is not None else row.get("valid_to")
                new_status = status if status != "asserted" else (row.get("status") or "asserted")
                self.con.execute(
                    "UPDATE graph_edge SET confidence = MAX(confidence, ?), valid_to = ?, "
                    "status = ?, qualifiers = ? WHERE id = ?",
                    (
                        float(confidence),
                        new_valid_to,
                        new_status,
                        json.dumps(merged_qualifiers),
                        row["id"],
                    ),
                )
                if source_record:
                    self._link_source(row["id"], source_record)
                return row["id"]
        edge_id = new_id("edg")
        # INSERT ... WHERE NOT EXISTS keeps two writers in one transaction from
        # creating the same fact twice (GK-14).
        self.con.execute(
            "INSERT OR IGNORE INTO graph_edge(id, src, dst, relation, qualifiers, valid_from, valid_to, "
            "source_record, confidence, status, created_at) "
            "SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ? "
            "WHERE NOT EXISTS (SELECT 1 FROM graph_edge WHERE src = ? AND dst = ? "
            "AND relation = ? AND COALESCE(valid_from, '') = COALESCE(?, '') "
            "AND COALESCE(valid_to, '') = COALESCE(?, ''))",
            (
                edge_id,
                src,
                dst,
                relation_key,
                json.dumps(qualifiers or {}),
                valid_from,
                valid_to,
                source_record,
                float(confidence),
                status,
                now_iso(),
                src,
                dst,
                relation_key,
                valid_from,
                valid_to,
            ),
        )
        row = self.con.execute(
            "SELECT id FROM graph_edge WHERE src = ? AND dst = ? AND relation = ? "
            "AND COALESCE(valid_from, '') = COALESCE(?, '') "
            "AND COALESCE(valid_to, '') = COALESCE(?, '') LIMIT 1",
            (src, dst, relation_key, valid_from, valid_to),
        ).fetchone()
        if row is None and valid_to is None:
            # The open-fact key already exists under another valid_from; the
            # unique index kept the older row, so merge into it (GK-14).
            row = self.con.execute(
                "SELECT id FROM graph_edge WHERE src = ? AND dst = ? AND relation = ? "
                "AND valid_to IS NULL LIMIT 1",
                (src, dst, relation_key),
            ).fetchone()
        if row is not None:
            edge_id = row["id"]
        if source_record:
            self._link_source(edge_id, source_record)
        return edge_id

    def _link_source(self, edge_id: str, source_record: str) -> None:
        """Record one more record asserting an edge (GK-10)."""

        self.con.execute(
            "INSERT OR IGNORE INTO graph_edge_source(edge_id, source_record) VALUES (?, ?)",
            (edge_id, source_record),
        )
        self.con.execute(
            "UPDATE graph_edge SET source_record = COALESCE(source_record, ?) WHERE id = ?",
            (source_record, edge_id),
        )

    def edge_sources(self, edge_id: str) -> list[str]:
        rows = self.con.execute(
            "SELECT source_record FROM graph_edge_source WHERE edge_id = ? ORDER BY source_record",
            (edge_id,),
        ).fetchall()
        sources = [row["source_record"] for row in rows]
        if not sources:
            row = self.con.execute(
                "SELECT source_record FROM graph_edge WHERE id = ?", (edge_id,)
            ).fetchone()
            if row is not None and row["source_record"]:
                sources = [row["source_record"]]
        return sources

    def _edge_where(self, as_of: str | None) -> tuple[str, list[Any]]:
        # Filter on validity in SQL, before LIMIT (GK-09).
        if as_of is None:
            return "", []
        return (
            " WHERE (valid_from IS NULL OR valid_from <= ?)"
            " AND (valid_to IS NULL OR valid_to >= ?)",
            [as_of, as_of],
        )

    def _edge_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        edge = dict(row)
        edge["qualifiers"] = json.loads(edge["qualifiers"])
        edge["sources"] = self.edge_sources(edge["id"])
        return edge

    def edges_page(self, as_of: str | None = None, limit: int = 2000) -> dict[str, Any]:
        """Edges plus an explicit ``truncated`` flag (ML-15)."""

        limit = int(limit)
        if limit < 1:
            raise ValueError("limit must be at least 1")
        where, parameters = self._edge_where(as_of)
        total = int(
            self.con.execute(f"SELECT COUNT(*) AS n FROM graph_edge{where}", parameters).fetchone()[
                "n"
            ]
        )
        rows = self.con.execute(
            f"SELECT * FROM graph_edge{where} ORDER BY created_at DESC LIMIT ?",
            [*parameters, limit],
        ).fetchall()
        edges = [self._edge_dict(row) for row in rows]
        return {
            "edges": edges,
            "truncated": total > len(edges),
            "limit": limit,
            "total": total,
        }

    def edges(self, as_of: str | None = None, limit: int = 2000) -> list[dict[str, Any]]:
        """The newest ``limit`` edges. A cut is logged, never silent (ML-15)."""

        page = self.edges_page(as_of, limit)
        if page["truncated"]:
            LOG.warning(
                "graph edges truncated at %d of %d; use edges_all() for the full set",
                page["limit"],
                page["total"],
            )
        return page["edges"]

    def edges_all(self, as_of: str | None = None) -> list[dict[str, Any]]:
        """Every edge, for the canvas and the full associative view (ML-15)."""

        where, parameters = self._edge_where(as_of)
        total = int(
            self.con.execute(f"SELECT COUNT(*) AS n FROM graph_edge{where}", parameters).fetchone()[
                "n"
            ]
        )
        return self.edges_page(as_of, limit=max(1, total))["edges"]

    def neighbors(
        self, node_id: str, relation: str | None = None, as_of: str | None = None
    ) -> list[dict[str, Any]]:
        parameters: list[Any] = [node_id, node_id]
        # A resolved contradiction must stop asserting the losing side (GK-02).
        sql = (
            "SELECT * FROM graph_edge WHERE (src = ? OR dst = ?) "
            "AND COALESCE(status, 'asserted') != 'contradicted'"
        )
        if relation:
            sql += " AND relation = ?"
            parameters.append(relation)
        rows = self.con.execute(sql, parameters).fetchall()
        result = []
        for row in rows:
            edge = dict(row)
            if _valid_at(edge, as_of):
                edge["qualifiers"] = json.loads(edge["qualifiers"])
                result.append(edge)
        return result

    def degree(self, node_id: str) -> int:
        row = self.con.execute(
            "SELECT COUNT(*) AS n FROM graph_edge WHERE src = ? OR dst = ?",
            (node_id, node_id),
        ).fetchone()
        return int(row["n"])

    def traverse(
        self,
        seed_ids: Iterable[str],
        max_hops: int = 2,
        max_nodes: int = 200,
        max_edges: int = 400,
        as_of: str | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        if max_hops < 0:
            raise ValueError("max_hops must be >= 0")
        seed_list = list(dict.fromkeys(seed_ids))
        existing = self._existing_ids(seed_list)
        seeds = [seed for seed in seed_list if seed in existing]
        visited: list[str] = []
        seen: set[str] = set()
        collected_edges: list[dict[str, Any]] = []
        edge_seen: set[str] = set()
        queue: deque[tuple[str, int]] = deque((seed, 0) for seed in seeds)
        while queue and len(visited) < max_nodes:
            node_id, depth = queue.popleft()
            if node_id in seen:
                continue
            seen.add(node_id)
            visited.append(node_id)
            if depth >= max_hops:
                continue
            for edge in self.neighbors(node_id, as_of=as_of):
                if len(collected_edges) >= max_edges:
                    break
                if edge["id"] not in edge_seen:
                    edge_seen.add(edge["id"])
                    collected_edges.append(edge)
                other = edge["dst"] if edge["src"] == node_id else edge["src"]
                if other not in seen and len(visited) + len(queue) < max_nodes:
                    queue.append((other, depth + 1))
        # One query for the whole neighbourhood instead of one per node (GK-18).
        nodes = self._nodes_by_ids(visited)
        return {"nodes": nodes, "edges": collected_edges}

    def remove_record_mentions(self, record_id: str) -> dict[str, int]:
        edges = self.con.execute(
            "SELECT id, src, dst FROM graph_edge WHERE source_record = ? "
            "OR id IN (SELECT edge_id FROM graph_edge_source WHERE source_record = ?)",
            (record_id, record_id),
        ).fetchall()
        self.con.execute("DELETE FROM graph_edge_source WHERE source_record = ?", (record_id,))
        self.con.execute(
            "UPDATE graph_edge SET source_record = NULL WHERE source_record = ?",
            (record_id,),
        )
        removed_edges = 0
        for row in edges:
            remaining = self.edge_sources(row["id"])
            if remaining:
                self.con.execute(
                    "UPDATE graph_edge SET source_record = ? WHERE id = ?",
                    (remaining[0], row["id"]),
                )
            else:
                self.con.execute("DELETE FROM graph_edge WHERE id = ?", (row["id"],))
                removed_edges += 1
        removed_nodes = 0
        candidates = {row["src"] for row in edges} | {row["dst"] for row in edges}
        for node_id in candidates:
            degree = self.degree(node_id)
            node = self.node(node_id)
            if degree == 0 and node is not None and node.get("source_record") == record_id:
                self.con.execute("DELETE FROM graph_alias WHERE node_id = ?", (node_id,))
                self.con.execute("DELETE FROM graph_node WHERE id = ?", (node_id,))
                removed_nodes += 1
        return {"edges": removed_edges, "nodes": removed_nodes}

    def top_nodes(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.con.execute(
            "SELECT n.*, (SELECT COUNT(*) FROM graph_edge e WHERE e.src = n.id OR e.dst = n.id) "
            "AS degree FROM graph_node n ORDER BY degree DESC, n.confidence DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        result = []
        for row in rows:
            node = dict(row)
            node["aliases"] = json.loads(node["aliases"])
            node["attributes"] = json.loads(node["attributes"])
            result.append(node)
        return result

    def stats(self) -> dict[str, int]:
        nodes = self.con.execute("SELECT COUNT(*) AS n FROM graph_node").fetchone()["n"]
        edges = self.con.execute("SELECT COUNT(*) AS n FROM graph_edge").fetchone()["n"]
        return {"nodes": int(nodes), "edges": int(edges)}


def seed_nodes(
    graph: GraphStore, query: str, record_ids: Sequence[str], limit: int = 12
) -> list[str]:
    """Resolve the entities a query names, then the ones its records mention.

    Record-based seeding runs first so a query that matches no node still
    expands from the retrieved records (GK-13). Multi-word names are tried as
    windows before single tokens, so ``Bubba Core`` resolves as one name.
    """

    seeds: list[str] = []

    def add(node_id: str | None) -> bool:
        if node_id and node_id not in seeds:
            seeds.append(node_id)
        return len(seeds) >= limit

    if record_ids:
        placeholders = ",".join("?" * len(record_ids))
        rows = graph.con.execute(
            f"SELECT DISTINCT src, dst FROM graph_edge WHERE source_record IN ({placeholders}) "
            f"OR id IN (SELECT edge_id FROM graph_edge_source "
            f"WHERE source_record IN ({placeholders}))",
            tuple(record_ids) + tuple(record_ids),
        ).fetchall()
        for row in rows:
            for node_id in (row["src"], row["dst"]):
                if add(node_id):
                    return seeds

    words = re.findall(r"[\w.-]{2,}", query)
    candidates: list[str] = [query]
    for size in (3, 2):
        for start in range(0, max(0, len(words) - size + 1)):
            candidates.append(" ".join(words[start : start + size]))
    candidates.extend(words)
    for candidate in candidates:
        if add(graph.resolve(candidate)):
            return seeds
    return seeds


def _raw_ids_for_record(connection, record_id: str | None, raw_store=None) -> list[str]:
    """Resolve a record or raw id to the immutable raw blob ids behind it."""
    if not record_id:
        return []
    if connection.execute(
        "SELECT 1 FROM raw_blob WHERE sha256 = ? AND status = 'present'", (record_id,)
    ).fetchone():
        if raw_store is not None and not raw_store.exists(record_id):
            return []
        return [record_id]
    rows = connection.execute(
        "SELECT rs.raw_id FROM record_source rs "
        "JOIN raw_blob rb ON rb.sha256 = rs.raw_id AND rb.status = 'present' "
        "WHERE rs.record_id = ? ORDER BY rs.raw_id",
        (record_id,),
    ).fetchall()
    raw_ids = {row["raw_id"] for row in rows}
    row = connection.execute(
        "SELECT r.raw_id FROM memory_record r "
        "JOIN raw_blob rb ON rb.sha256 = r.raw_id AND rb.status = 'present' "
        "WHERE r.id = ?",
        (record_id,),
    ).fetchone()
    if row is not None and row["raw_id"]:
        raw_ids.add(row["raw_id"])
    if raw_store is not None:
        raw_ids = {raw_id for raw_id in raw_ids if raw_store.exists(raw_id)}
    return sorted(raw_ids)


def graph_evidence_items(
    graph: GraphStore,
    query: str,
    record_ids: Sequence[str],
    *,
    max_hops: int = 2,
    max_items: int = 20,
    raw_store=None,
    as_of: str | None = None,
    existing_source_ids: set[str] | None = None,
) -> list[EvidenceItem]:
    if raw_store is None:
        raise ValueError("graph evidence requires a raw store to verify every citation")
    seeds = seed_nodes(graph, query, record_ids)
    if not seeds:
        return []
    subgraph = graph.traverse(seeds, max_hops=max_hops, max_nodes=60, max_edges=100, as_of=as_of)
    nodes = {node["id"]: node for node in subgraph["nodes"]}
    candidates: list[EvidenceItem] = []
    for edge in subgraph["edges"]:
        if (edge.get("status") or "asserted") == "contradicted":
            continue
        src = nodes.get(edge["src"])
        dst = nodes.get(edge["dst"])
        if src is None or dst is None:
            continue
        raw_ids: list[str] = []
        for source in graph.edge_sources(edge["id"]):
            raw_ids.extend(_raw_ids_for_record(graph.con, source, raw_store))
        raw_ids = sorted(set(raw_ids))
        if not raw_ids:
            # Blueprint 7.6: an edge without a raw source is not evidence.
            continue
        candidates.append(
            EvidenceItem(
                record_id=f"{GRAPH_CITATION_PREFIX}{edge['id']}",
                kind="graph",
                quote=(
                    f"{src['name']} ({src['type']}) --{edge['relation']}--> "
                    f"{dst['name']} ({dst['type']})"
                ),
                summary=None,
                confidence=float(min(src["confidence"], dst["confidence"], edge["confidence"])),
                channels=["graph"],
                source_ids=raw_ids,
                truncated=False,
            )
        )
    for node in subgraph["nodes"]:
        raw_ids = _raw_ids_for_record(graph.con, node.get("source_record"), raw_store)
        if not raw_ids:
            continue
        if existing_source_ids and set(raw_ids) <= existing_source_ids:
            # A retrieved record already cites this source; the node adds only
            # a name, so it is not new evidence (GR-09).
            continue
        attributes = node.get("attributes") or {}
        descriptor = ", ".join(f"{key}={value}" for key, value in list(attributes.items())[:4])
        candidates.append(
            EvidenceItem(
                record_id=f"{GRAPH_CITATION_PREFIX}{node['id']}",
                kind="graph",
                quote=f"{node['name']} ({node['type']})"
                + (f": {descriptor}" if descriptor else ""),
                summary=None,
                confidence=float(node["confidence"]),
                channels=["graph"],
                source_ids=raw_ids,
                truncated=False,
            )
        )
    # Prefer sourced, high-confidence evidence, then cut (GR-15).
    candidates.sort(key=lambda item: (bool(item.source_ids), float(item.confidence)), reverse=True)
    items: list[EvidenceItem] = []
    seen: set[tuple[str, tuple[str, ...]]] = set()
    covered: dict[str, str] = {}
    for item in candidates:
        if len(items) >= max_items:
            break
        key = (item.quote, tuple(item.source_ids))
        if key in seen:
            continue
        if " --" not in item.quote:
            name = item.quote.split(" (", 1)[0]
            if all(source in covered and name in covered[source] for source in item.source_ids):
                # An emitted edge already names this node with the same source.
                continue
        seen.add(key)
        items.append(item)
        if " --" in item.quote:
            for source in item.source_ids:
                covered[source] = item.quote
    return items
