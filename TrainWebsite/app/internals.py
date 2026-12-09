"""Read-only views of the memory store for the internals pages.

Phase 0 of ``TrainWebsiteExpansion.md``. Nothing in this module writes to
``store/``, not even a lock or a shared-memory index:

* the store is in WAL mode; a read-only SQLite open of a WAL database still
  opens ``memory.sqlite3-shm`` read-write, and Windows refused the read-only
  open outright. So the snapshot copies the database and its ``-wal`` with a
  plain file read, then folds the WAL into the copy;
* every read then goes to ``data/internals/shadow.sqlite3``, opened ``mode=ro``
  with ``PRAGMA query_only=ON``.

The copy is refreshed by the button, and by a read that finds it older than
``SHADOW_MAX_AGE`` seconds, so a read never triggers more than one copy per
minute.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sqlite3
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from . import config

LOG = logging.getLogger("trainwebsite.internals")

SHADOW_MAX_AGE = 60.0
ELEMENT_LIMIT = 500
_NODE_ID = re.compile(r"[A-Za-z0-9._:-]{1,120}")
_LOCK = threading.Lock()


def store_path() -> Path:
    """The live store. Read here, never written here."""

    return config.PROJECT / "store" / "memory.sqlite3"


def shadow_dir() -> Path:
    return config.DATA / "internals"


def shadow_path() -> Path:
    return shadow_dir() / "shadow.sqlite3"


def _iso(stamp: float) -> str:
    return datetime.fromtimestamp(stamp, tz=timezone.utc).isoformat(timespec="seconds")


def parse_stamp(value: str | None) -> datetime | None:
    """Read an ISO-8601 date or timestamp as UTC. Raises ValueError.

    A date with no time means 00:00:00 UTC. A string comparison of ISO text
    would put ``2026-12-08`` before every row created that day and would read
    ``+02:00`` as if it were ``Z``, so both sides are parsed.
    """

    if not value or not str(value).strip():
        return None
    text = str(value).strip().replace(" ", "T")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        stamp = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"as_of must be an ISO-8601 date or timestamp, got {value!r}") from exc
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(timezone.utc)


def _row_stamp(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        return parse_stamp(str(value))
    except ValueError:
        return None


def _file_meta(path: Path) -> dict[str, Any]:
    try:
        stat = path.stat()
    except OSError:
        return {"present": False, "bytes": 0, "modified_at": None, "mtime": 0.0}
    return {
        "present": True,
        "bytes": int(stat.st_size),
        "modified_at": _iso(stat.st_mtime),
        "mtime": float(stat.st_mtime),
    }


def _relative(path: Path) -> str:
    try:
        return path.relative_to(config.PROJECT).as_posix()
    except ValueError:
        return path.as_posix()


# ------------------------------------------------------------------ snapshot
def _copy_files(source: Path, target: Path) -> None:
    """Copy the database and its WAL, then fold the WAL into the copy.

    The live files are only read. A read-only SQLite open would touch
    ``memory.sqlite3-shm``, so this module never opens the store with SQLite.
    """

    shutil.copy2(source, target)
    wal = source.with_name(source.name + "-wal")
    if wal.is_file() and wal.stat().st_size:
        shutil.copy2(wal, target.with_name(target.name + "-wal"))
    connection = sqlite3.connect(str(target))
    try:
        connection.execute("PRAGMA journal_mode=DELETE")
        # A copy taken while the store was written can carry a partial WAL.
        # CHECKPROOF: this fails loudly instead of serving torn rows.
        connection.execute("PRAGMA quick_check").fetchone()
    finally:
        connection.close()


def refresh(source: Path | None = None, target: Path | None = None) -> dict[str, Any]:
    """Take a new shadow copy of the store. Returns what was copied."""

    source = Path(source) if source is not None else store_path()
    target = Path(target) if target is not None else shadow_path()
    source_meta = _file_meta(source)
    if not source_meta["present"]:
        raise FileNotFoundError(f"memory store not found at {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    for path in (temp, temp.with_name(temp.name + "-wal"), temp.with_name(temp.name + "-shm")):
        try:
            path.unlink()
        except OSError:
            pass
    method = "copy"
    with _LOCK:
        try:
            _copy_files(source, temp)
        except (OSError, sqlite3.Error):
            temp.unlink(missing_ok=True)
            raise
        # Windows refuses to replace a file that another request still has
        # open. A reader holds the shadow for milliseconds, so retry briefly
        # instead of failing the request.
        for attempt in range(12):
            try:
                os.replace(temp, target)
                break
            except PermissionError:
                if attempt == 11:
                    temp.unlink(missing_ok=True)
                    raise RuntimeError(
                        "the snapshot copy is in use by another request; try again"
                    ) from None
                time.sleep(0.05)
            except OSError:
                temp.unlink(missing_ok=True)
                raise
    meta = _file_meta(target)
    payload = {
        "ok": True,
        "path": _relative(target),
        "bytes": meta["bytes"],
        "taken_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "taken_epoch": time.time(),
        "method": method,
        "source_path": _relative(source),
        "source_bytes": source_meta["bytes"],
        "source_modified_at": source_meta["modified_at"],
    }
    # Only the default snapshot is recorded; a caller that copies elsewhere
    # must not move what snapshot_info() describes.
    if target == shadow_path():
        config.write_json(shadow_dir() / "snapshot.json", payload)
    return payload


def snapshot_info() -> dict[str, Any]:
    """The last recorded copy, with its age and whether it is stale."""

    payload = config.read_json(shadow_dir() / "snapshot.json", {}) or {}
    meta = _file_meta(shadow_path())
    if not meta["present"] and not payload.get("taken_epoch"):
        return {
            "present": False,
            "path": _relative(shadow_path()),
            "bytes": 0,
            "taken_at": None,
            "age_s": None,
            "method": None,
            "stale": True,
            "error": None,
        }
    taken = float(payload.get("taken_epoch") or meta["mtime"])
    age = max(0.0, time.time() - taken)
    return {
        "present": meta["present"],
        "path": _relative(shadow_path()),
        "bytes": meta["bytes"] or int(payload.get("bytes") or 0),
        "taken_at": payload.get("taken_at") or meta["modified_at"],
        "age_s": round(age, 1),
        "method": payload.get("method"),
        "stale": age > SHADOW_MAX_AGE,
        "error": None,
    }


def ensure_shadow(max_age: float | None = None) -> Path:
    """Return a usable shadow copy, refreshing it when it is missing or old."""

    limit = SHADOW_MAX_AGE if max_age is None else max_age
    info = snapshot_info()
    if info["present"] and info["age_s"] is not None and info["age_s"] <= limit:
        return shadow_path()
    refresh()
    return shadow_path()


@contextmanager
def _connect(path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Open a database read-only. The shadow is opened with ``query_only``."""

    target = Path(path) if path is not None else ensure_shadow()
    # Belt and braces: the live store must never be opened by SQLite here,
    # because a read-only open of a WAL database still writes ``-shm``.
    if target.resolve() == store_path().resolve():
        raise RuntimeError("refusing to open the live store; read the snapshot copy")
    if not target.is_file():
        raise FileNotFoundError(f"no memory snapshot at {target}")
    connection = sqlite3.connect(f"file:{quote(target.as_posix())}?mode=ro", uri=True, timeout=10.0)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")
        yield connection
    finally:
        connection.close()


def _json(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return default
    return parsed


_COUNTED = ("graph_node", "graph_edge", "contradiction", "assertion", "memory_record")


def _counts(connection: sqlite3.Connection) -> dict[str, int]:
    """Row counts for the tables the viewer reports (names are fixed here)."""

    counts: dict[str, int] = {}
    for table in _COUNTED:
        try:
            row = connection.execute("select count(*) from " + table).fetchone()
        except sqlite3.Error:
            counts[table] = 0
            continue
        counts[table] = int(row[0]) if row else 0
    return counts


def status() -> dict[str, Any]:
    """What the viewer can show now, and why a view is empty."""

    source = _file_meta(store_path())
    payload: dict[str, Any] = {
        "store": {
            "path": _relative(store_path()),
            "present": source["present"],
            "bytes": source["bytes"],
            "modified_at": source["modified_at"],
            "read_only": True,
        },
        "snapshot": snapshot_info(),
        "graph": {"nodes": 0, "edges": 0, "contradictions": 0, "assertions": 0, "records": 0},
        "views": {
            "graph": {"available": True, "reason": ""},
            # Phase 2: the trace recorder runs against a throwaway copy, so this
            # view is available whenever the store is.
            "rag": {"available": True, "reason": ""},
            "jspace": {
                "available": False,
                "reason": (
                    "Phase 3 of TrainWebsiteExpansion.md: there is no capture job yet, "
                    "so no lens data is recorded while a run goes."
                ),
            },
        },
        "error": None,
    }
    if not source["present"]:
        payload["error"] = f"memory store not found at {_relative(store_path())}"
        payload["views"]["graph"] = {"available": False, "reason": payload["error"]}
        return payload
    try:
        with _connect() as connection:
            counts = _counts(connection)
            payload["graph"] = {
                "nodes": counts["graph_node"],
                "edges": counts["graph_edge"],
                "contradictions": counts["contradiction"],
                "assertions": counts["assertion"],
                "records": counts["memory_record"],
            }
        payload["snapshot"] = snapshot_info()
    except (OSError, sqlite3.Error, FileNotFoundError) as exc:
        LOG.warning("internals status could not read the snapshot: %s", exc)
        payload["error"] = f"memory snapshot unavailable: {exc}"
        payload["views"]["graph"] = {"available": False, "reason": payload["error"]}
    return payload


# --------------------------------------------------------------------- graph
def _node_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "type": row["type"],
        "name": row["name"],
        "aliases": _json(row["aliases"], []),
        "attributes": _json(row["attributes"], {}),
        "confidence": float(row["confidence"] or 0.0),
        "source_record": row["source_record"],
        "created_at": row["created_at"],
    }


def _node_existed_at(node: dict[str, Any], stamp: datetime) -> bool:
    """A row whose timestamp cannot be parsed is kept, not hidden."""

    created = _row_stamp(node["created_at"])
    return created is None or created <= stamp


def _edge_open_at(edge: dict[str, Any], stamp: datetime) -> bool:
    """True when ``stamp`` is inside the edge's validity window."""

    start = _row_stamp(edge["valid_from"])
    if start is not None and start > stamp:
        return False
    end = _row_stamp(edge["valid_to"])
    return end is None or end > stamp


def _edge_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "src": row["src"],
        "dst": row["dst"],
        "relation": row["relation"],
        "qualifiers": _json(row["qualifiers"], {}),
        "valid_from": row["valid_from"],
        "valid_to": row["valid_to"],
        "status": row["status"],
        "confidence": float(row["confidence"] or 0.0),
        "source_record": row["source_record"],
    }


def graph(
    types: Sequence[str] | None = None,
    as_of: str | None = None,
    limit: int = ELEMENT_LIMIT,
    include_expired: bool = True,
) -> dict[str, Any]:
    """Nodes and edges from the shadow copy, trimmed to ``limit`` elements.

    ``as_of`` keeps only what existed at that instant: a node created later is
    dropped and an edge is dropped when its validity window does not contain
    the date. Expired edges are otherwise kept and flagged by ``valid_to``;
    with ``include_expired=False`` an edge that already ended is dropped, also
    when ``as_of`` is set.
    """

    limit = max(1, min(int(limit), 2000))
    wanted = [value for value in (types or []) if value]
    with _connect() as connection:
        node_rows = connection.execute(
            "select id, type, name, aliases, attributes, confidence, source_record, created_at"
            " from graph_node order by name"
        ).fetchall()
        edge_rows = connection.execute(
            "select id, src, dst, relation, qualifiers, valid_from, valid_to, status,"
            " confidence, source_record from graph_edge order by relation, id"
        ).fetchall()
    nodes = [_node_row(row) for row in node_rows]
    edges = [_edge_row(row) for row in edge_rows]
    total_nodes, total_edges = len(nodes), len(edges)

    stamp = parse_stamp(as_of)
    if wanted:
        keep = set(wanted)
        nodes = [node for node in nodes if node["type"] in keep]
    if stamp is not None:
        nodes = [node for node in nodes if _node_existed_at(node, stamp)]
    node_ids = {node["id"] for node in nodes}
    edges = [edge for edge in edges if edge["src"] in node_ids and edge["dst"] in node_ids]
    if stamp is not None:
        edges = [edge for edge in edges if _edge_open_at(edge, stamp)]
    if not include_expired:
        edges = [edge for edge in edges if not edge["valid_to"]]

    degree: dict[str, int] = {}
    for edge in edges:
        degree[edge["src"]] = degree.get(edge["src"], 0) + 1
        degree[edge["dst"]] = degree.get(edge["dst"], 0) + 1
    for node in nodes:
        node["degree"] = degree.get(node["id"], 0)
    nodes.sort(key=lambda node: (-node["degree"], node["name"].lower()))

    # A budget spent only on nodes would return a graph with no edges, so
    # nodes get two thirds and the edges they connect get the rest.
    node_budget = max(1, min(len(nodes), int(limit * 0.66)))
    kept_nodes = nodes[:node_budget]
    kept_ids = {node["id"] for node in kept_nodes}
    room = max(0, limit - len(kept_nodes))
    kept_edges = [edge for edge in edges if edge["src"] in kept_ids and edge["dst"] in kept_ids]
    kept_edges = kept_edges[:room]
    info = snapshot_info()
    return {
        "nodes": kept_nodes,
        "edges": kept_edges,
        "meta": {
            "node_count": len(kept_nodes),
            "edge_count": len(kept_edges),
            "total_node_count": total_nodes,
            "total_edge_count": total_edges,
            "matching_node_count": len(nodes),
            "matching_edge_count": len(edges),
            "types": sorted({node["type"] for node in nodes}),
            "relations": sorted({edge["relation"] for edge in edges}),
            "as_of": as_of,
            "limit": limit,
            "include_expired": include_expired,
            "truncated": len(kept_nodes) < len(nodes) or len(kept_edges) < len(edges),
            "shadow": True,
            "snapshot_taken_at": info["taken_at"],
        },
    }


def _records(
    connection: sqlite3.Connection, ids: list[str], max_chars: int = 400
) -> list[dict[str, Any]]:
    if not ids:
        return []
    placeholders = ",".join("?" for _ in ids)
    rows = connection.execute(
        "select id, kind, created_at, updated_at, confidence, status, summary, content"
        " from memory_record where id in (" + placeholders + ") order by created_at desc",
        ids,
    ).fetchall()
    items: list[dict[str, Any]] = []
    for row in rows:
        content = str(row["content"] or "")
        items.append(
            {
                "id": row["id"],
                "kind": row["kind"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "confidence": float(row["confidence"] or 0.0),
                "status": row["status"],
                "summary": row["summary"],
                "excerpt": content[:max_chars] + ("…" if len(content) > max_chars else ""),
                "content_length": len(content),
            }
        )
    return items


def node_detail(node_id: str, limit: int = 200) -> dict[str, Any]:
    """Everything the detail panel shows for one node. Raises LookupError."""

    if not _NODE_ID.fullmatch(node_id or ""):
        raise LookupError("invalid node id")
    with _connect() as connection:
        row = connection.execute(
            "select id, type, name, aliases, attributes, confidence, source_record, created_at"
            " from graph_node where id = ?",
            (node_id,),
        ).fetchone()
        if row is None:
            raise LookupError(f"unknown node {node_id}")
        node = _node_row(row)
        neighbour_rows = connection.execute(
            "select id, src, dst, relation, qualifiers, valid_from, valid_to, status,"
            " confidence, source_record from graph_edge where src = ? or dst = ?"
            " order by relation, id limit ?",
            (node_id, node_id, limit + 1),
        ).fetchall()
        truncated = len(neighbour_rows) > limit
        neighbour_rows = neighbour_rows[:limit]
        other_ids = sorted(
            {row["src"] for row in neighbour_rows} | {row["dst"] for row in neighbour_rows}
        )
        names: dict[str, str] = {}
        if other_ids:
            for other in connection.execute(
                "select id, name from graph_node where id in ("
                + ",".join("?" for _ in other_ids)
                + ")",
                other_ids,
            ).fetchall():
                names[other["id"]] = other["name"]
        aliases = list(node["aliases"] or [])
        name_keys = [node["name"], *aliases]
        placeholders = ",".join("?" for _ in name_keys)
        assertion_rows = connection.execute(
            "select id, subject, predicate, object, polarity, confidence, status, created_at,"
            " record_id from assertion where subject in (" + placeholders + ")"
            " or object in (" + placeholders + ") order by created_at desc limit ?",
            (*name_keys, *name_keys, limit + 1),
        ).fetchall()
        assertions_truncated = len(assertion_rows) > limit
        assertion_rows = assertion_rows[:limit]
        record_ids = [node["source_record"]] if node["source_record"] else []
        record_ids.extend(edge["source_record"] for edge in map(_edge_row, neighbour_rows))
        record_ids.extend(row["record_id"] for row in assertion_rows)
        wanted = list(dict.fromkeys([str(value) for value in record_ids if value]))[:200]
        records = _records(connection, wanted)

    neighbours: list[dict[str, Any]] = []
    for edge_row in neighbour_rows:
        edge = _edge_row(edge_row)
        out = edge["src"] == node_id
        other = edge["dst"] if out else edge["src"]
        neighbours.append(
            {
                "edge_id": edge["id"],
                "relation": edge["relation"],
                "direction": "out" if out else "in",
                "node_id": other,
                "name": names.get(other),
                "valid_from": edge["valid_from"],
                "valid_to": edge["valid_to"],
                "status": edge["status"],
                "confidence": edge["confidence"],
                "source_record": edge["source_record"],
            }
        )
    return {
        "node": node,
        "neighbours": neighbours,
        "records": records,
        "assertions": [
            {
                "id": assertion["id"],
                "subject": assertion["subject"],
                "predicate": assertion["predicate"],
                "object": assertion["object"],
                "polarity": int(assertion["polarity"] or 0),
                "confidence": float(assertion["confidence"] or 0.0),
                "status": assertion["status"],
                "created_at": assertion["created_at"],
                "record_id": assertion["record_id"],
            }
            for assertion in assertion_rows
        ],
        "meta": {
            "neighbour_count": len(neighbours),
            "truncated": truncated,
            "assertions_truncated": assertions_truncated,
        },
    }


def contradictions(status: str | None = "disputed", limit: int = 200) -> dict[str, Any]:
    """Rows from the ``contradiction`` table with both assertions attached."""

    with _connect() as connection:
        if status and status != "all":
            rows = connection.execute(
                "select * from contradiction where status = ? order by created_at desc limit ?",
                (status, limit),
            ).fetchall()
            counts = connection.execute(
                "select status, count(*) from contradiction group by status"
            ).fetchall()
        else:
            rows = connection.execute(
                "select * from contradiction order by created_at desc limit ?", (limit,)
            ).fetchall()
            counts = connection.execute(
                "select status, count(*) from contradiction group by status"
            ).fetchall()
        ids = [value for row in rows for value in (row["assertion_a"], row["assertion_b"])]
        assertions: dict[str, dict[str, Any]] = {}
        if ids:
            for item in connection.execute(
                "select id, record_id, subject, predicate, object, polarity, confidence,"
                " created_at, status from assertion where id in ("
                + ",".join("?" for _ in ids)
                + ")",
                ids,
            ).fetchall():
                assertions[item["id"]] = {
                    "id": item["id"],
                    "record_id": item["record_id"],
                    "subject": item["subject"],
                    "predicate": item["predicate"],
                    "object": item["object"],
                    "polarity": int(item["polarity"] or 0),
                    "confidence": float(item["confidence"] or 0.0),
                    "status": item["status"],
                    "created_at": item["created_at"],
                }
    items = [
        {
            "id": row["id"],
            "subject": row["subject"],
            "predicate": row["predicate"],
            "status": row["status"],
            "created_at": row["created_at"],
            "resolution": row["resolution"],
            "a": assertions.get(row["assertion_a"]),
            "b": assertions.get(row["assertion_b"]),
        }
        for row in rows
    ]
    return {
        "items": items,
        "meta": {
            "count": len(items),
            "status": status or "all",
            "statuses": {str(row[0]): int(row[1]) for row in counts},
            "limit": limit,
        },
    }
