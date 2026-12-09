"""Graph RAG trace recorder (Phase 2 of ``TrainWebsiteExpansion.md``).

The trace answers one question: why did an answer come out the way it did. It
runs the production retrieval path -- hybrid search, two hops of graph
expansion, then the evidence pack -- and returns every step, so the page can
show the seeds, the walk, the items and the exact text the model receives.

The retrieval path writes: ``build_evidence`` inserts an ``evidence_pack`` row
and bumps access counts, and ``VectorIndex`` creates its own shard directory on
open. So the trace never runs against the live store. It copies the store (the
database, its WAL, ``raw/`` and ``vectors/``) into a throwaway directory under
``TrainWebsite/data/internals/traces/<trace_id>/``, runs the real call there
with ``persist=False``, and deletes the copy. ``persisted`` is therefore false:
no pack row and no access-count bump reaches the live store.

The trace cannot change what a real query returns: the same functions run on
the same data, and ``persist`` only controls the audit insert and the touch.
"""

from __future__ import annotations

import json
import logging
import re
import secrets
import shutil
import sqlite3
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Paths are resolved here, not imported from the console app: the app imports
# this module, so a dependency the other way would be a cycle. XL-12 also keeps
# sys.path bootstrapping out of ``app/``, which is why this recorder lives in
# ``trainer/`` beside the capture job.
ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
DATA = ROOT / "data"

LOG = logging.getLogger("trainwebsite.internals.rag")

TRACE_KEEP = 10
MAX_QUERY = 2000
MAX_QUOTE = 400
MAX_ITEMS = 60
_LOCK = threading.Lock()
_ID = re.compile(r"[A-Za-z0-9._:-]{1,120}")
# A trace id names a file, so a colon is not allowed in it.
_TRACE_ID = re.compile(r"[A-Za-z0-9._-]{1,80}")

# Cancel flags. They are events, not the ``_LOCK``: a cancel request must not
# wait for the trace it wants to stop.
_RUNNING = threading.Event()
_CANCEL = threading.Event()


class TraceCancelled(Exception):
    """The owner asked the running trace to stop."""


def request_cancel() -> bool:
    """Ask the running trace to stop. True when one was running."""

    if not _RUNNING.is_set():
        return False
    _CANCEL.set()
    return True


def _check_cancel() -> None:
    if _CANCEL.is_set():
        raise TraceCancelled("the trace was cancelled")


def traces_dir() -> Path:
    return DATA / "internals" / "traces"


def _iso(stamp: float) -> str:
    return datetime.fromtimestamp(stamp, tz=timezone.utc).isoformat(timespec="seconds")


def _new_trace_id() -> str:
    # Two processes can start a trace in the same millisecond and the module
    # lock is per process, so the id carries a random tail (the server and a
    # script do not share a lock).
    now = datetime.now(timezone.utc)
    return f"rag-{now:%Y%m%d-%H%M%S}-{now.microsecond // 1000:03d}-{secrets.token_hex(2)}"


def _relative(path: Path) -> str:
    try:
        return path.relative_to(PROJECT).as_posix()
    except ValueError:
        return path.as_posix()


def _file_meta(path: Path) -> dict[str, Any]:
    try:
        stat = path.stat()
    except OSError:
        return {"present": False, "bytes": 0, "modified_at": None}
    return {"present": True, "bytes": int(stat.st_size), "modified_at": _iso(stat.st_mtime)}


def source_store() -> Path:
    """The live store, used only as a copy source."""

    return PROJECT / "store"


def _copy_store(source: Path, target: Path) -> dict[str, Any]:
    """Copy the store, then fold the WAL into the copy.

    The live files are only read: no SQLite open touches ``store/``, because a
    WAL database still writes ``memory.sqlite3-shm`` on a read-only open.
    """

    db = source / "memory.sqlite3"
    if not db.is_file():
        raise FileNotFoundError(f"memory store not found at {db}")
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(db, target / "memory.sqlite3")
    wal = db.with_name(db.name + "-wal")
    if wal.is_file() and wal.stat().st_size:
        shutil.copy2(wal, target / "memory.sqlite3-wal")
    for folder in ("raw", "vectors"):
        origin = source / folder
        if origin.is_dir():
            shutil.copytree(origin, target / folder)
    connection = sqlite3.connect(str(target / "memory.sqlite3"))
    try:
        connection.execute("PRAGMA journal_mode=DELETE")
        # A copy taken while the store was written can carry a partial WAL. Read
        # the check: a truncated copy must fail here, not halfway through a pack.
        row = connection.execute("PRAGMA quick_check").fetchone()
        if not row or str(row[0]).lower() != "ok":
            raise sqlite3.DatabaseError(
                f"the store copy is damaged: {row[0] if row else 'no result'}"
            )
    finally:
        connection.close()
    return {
        "path": _relative(source),
        "bytes": _file_meta(db)["bytes"],
        "modified_at": _file_meta(db)["modified_at"],
        "wal_bytes": _file_meta(wal)["bytes"] if wal.is_file() else 0,
    }


def _remove_tree(path: Path) -> None:
    """Delete the copy. A file still open on Windows is retried, then left."""

    for attempt in range(4):
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except OSError:
            if attempt == 3:
                LOG.warning("could not delete the trace copy at %s", path)
                return
            time.sleep(0.1)


def _bubba():
    """Import the memory package from the repository root.

    The app runs with ``TrainWebsite`` on ``sys.path``; the memory package lives
    one level up, so the import is lazy and the path is added once.
    """

    root = str(PROJECT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from bubba.cognition.memory import api as memory_api
    from bubba.cognition.memory import config as memory_config
    from bubba.cognition.memory import graphrag as graphrag_mod
    from bubba.cognition.memory.graph import GRAPH_CITATION_PREFIX, seed_nodes
    from bubba.config import ProjectPaths

    return {
        "api": memory_api,
        "config": memory_config,
        "graphrag": graphrag_mod,
        "prefix": GRAPH_CITATION_PREFIX,
        "seed_nodes": seed_nodes,
        "paths": ProjectPaths,
    }


def _sandbox_paths(paths_cls, root: Path):
    store = root / "store"
    return paths_cls(
        root=root,
        store=store,
        raw=store / "raw",
        tokenized=root / "data" / "tokenized",
        data=root / "data",
        manifests=root / "data" / "manifests",
        checkpoints=root / "checkpoints",
        reports=root / "reports",
        docs=root / "docs",
        vault=root / "vault",
        inbox=root / "inbox",
        cache=root / ".cache",
    )


# ------------------------------------------------------------------ structure
def _quote(text: str, limit: int = MAX_QUOTE) -> str:
    value = str(text or "")
    return value if len(value) <= limit else value[: limit - 1].rstrip() + "…"


def _hop_depths(seeds: list[str], edges: list[dict[str, Any]], max_hops: int) -> dict[str, int]:
    """Depth of every node in the walk; the seeds are 0."""

    depth: dict[str, int] = {seed: 0 for seed in seeds}
    for _ in range(max(0, int(max_hops))):
        changed = False
        for edge in edges:
            src, dst = edge.get("src"), edge.get("dst")
            src_depth, dst_depth = depth.get(src), depth.get(dst)
            if src_depth is not None and (dst_depth is None or dst_depth > src_depth + 1):
                depth[dst] = src_depth + 1
                changed = True
            if dst_depth is not None and (src_depth is None or src_depth > dst_depth + 1):
                depth[src] = dst_depth + 1
                changed = True
        if not changed:
            break
    return depth


def _channel_report(retriever) -> dict[str, Any]:
    """What each channel returned, and why one may be empty.

    A store whose vectors belong to a retired embedder has no vector hits and no
    error: the index is keyed on the embedder name. Saying so is the whole point
    of a trace, so it is reported instead of hidden.
    """

    rows: list[tuple[str, int]] = []
    try:
        rows = [
            (str(row[0]), int(row[1]))
            for row in retriever.con.execute(
                "SELECT model, COUNT(*) FROM vector_entry GROUP BY model ORDER BY model"
            ).fetchall()
        ]
    except sqlite3.Error:
        rows = []
    active = retriever.embedder.name
    mine = sum(count for name, count in rows if name == active)
    others = [(name, count) for name, count in rows if name != active]
    return {
        "embedder": active,
        "dim": int(retriever.embedder.dim),
        "vector_rows": mine,
        "other_models": [{"model": name, "rows": count} for name, count in others],
        "note": (
            ""
            if mine
            else (
                f"the vector channel has no rows for {active}"
                + (
                    ": the store holds "
                    + ", ".join(f"{count} under {name}" for name, count in others)
                    + ", so the fusion is lexical only until a pass re-embeds"
                    if others
                    else "; the fusion is lexical only"
                )
            )
        ),
    }


def _seed_rows(hits, seeds_used: int) -> list[dict[str, Any]]:
    return [
        {
            "record_id": hit.record_id,
            "kind": hit.kind,
            "score": round(float(hit.score), 6),
            "channels": list(hit.channels),
            "confidence": round(float(hit.confidence), 6),
            "excerpt": _quote(hit.content, 200),
            "used": index < seeds_used,
            "position": index + 1,
        }
        for index, hit in enumerate(hits)
    ]


def _node_rows(seed_ids: list[str], graph, depth: dict[str, int], prefixes: dict[str, str]):
    items: list[dict[str, Any]] = []
    for node_id in seed_ids:
        if not _ID.fullmatch(str(node_id)):
            continue
        node = graph.node(node_id)
        if node is None:
            continue
        source = node.get("source_record")
        items.append(
            {
                "id": node["id"],
                "name": node["name"],
                "type": node["type"],
                "confidence": round(float(node.get("confidence") or 0.0), 4),
                "hop": int(depth.get(node_id, 0)),
                "how": "record" if source in prefixes else "query",
                "source_record": source,
            }
        )
    return items


def _walk_items(
    items: list[Any],
    prefix: str,
    nodes: dict[str, dict[str, Any]],
    edges: dict[str, dict[str, Any]],
    depth: dict[str, int],
) -> list[dict[str, Any]]:
    """Tag each emitted graph item with the hop at which it entered the walk."""

    rows: list[dict[str, Any]] = []
    for item in items:
        item_id = str(item.record_id)
        key = item_id[len(prefix) :] if item_id.startswith(prefix) else item_id
        row: dict[str, Any] = {
            "item_id": item_id,
            "quote": _quote(item.quote),
            "confidence": round(float(item.confidence), 4),
            "source_ids": list(item.source_ids),
            "kind": "edge" if key in edges else ("node" if key in nodes else "graph"),
            "hop": None,
        }
        if key in edges:
            edge = edges[key]
            row["edge_id"] = key
            row["relation"] = edge.get("relation")
            row["src"] = edge.get("src")
            row["dst"] = edge.get("dst")
            row["src_name"] = (nodes.get(edge.get("src")) or {}).get("name")
            row["dst_name"] = (nodes.get(edge.get("dst")) or {}).get("name")
            src_depth = depth.get(edge.get("src"))
            dst_depth = depth.get(edge.get("dst"))
            known = [value for value in (src_depth, dst_depth) if value is not None]
            row["hop"] = max(known) if known else None
        elif key in nodes:
            row["node_id"] = key
            row["hop"] = depth.get(key)
        rows.append(row)
    return rows


def _pack_items(pack) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(pack.items[:MAX_ITEMS]):
        rows.append(
            {
                "index": index + 1,
                "record_id": item.record_id,
                "kind": item.kind,
                "graph": item.kind == "graph",
                "channels": list(item.channels),
                "confidence": round(float(item.confidence), 4),
                "quote": _quote(item.quote),
                "quote_length": len(item.quote),
                "summary": _quote(item.summary, 300) if item.summary else None,
                "source_ids": list(item.source_ids),
                "truncated": bool(item.truncated),
            }
        )
    return rows


# ---------------------------------------------------------------------- trace
def trace(
    query: str,
    *,
    budget: str = "standard",
    max_tokens: int | None = None,
    reason: str | None = None,
    limit: int | None = None,
    source: Path | None = None,
    keep_copy: bool = False,
) -> dict[str, Any]:
    """Run one traced retrieval against a throwaway copy of the store.

    Raises ``ValueError`` for a bad query or budget and ``FileNotFoundError``
    when there is no store to copy.
    """

    # Keep the query as given: a real call renders the text it was handed, and a
    # trace that trimmed it would not be the same query.
    text = str(query or "")
    if not text.strip():
        raise ValueError("query must not be empty")
    if len(text) > MAX_QUERY:
        raise ValueError(f"query must be at most {MAX_QUERY} characters")
    origin = Path(source) if source is not None else source_store()
    with _LOCK:
        # Set after the lock, so a queued call is not "running" and a cancel
        # aimed at the trace in flight cannot hit it.
        _RUNNING.set()
        _CANCEL.clear()
        try:
            return _trace_locked(
                text,
                budget=str(budget or "standard"),
                max_tokens=max_tokens,
                reason=reason,
                limit=limit,
                origin=origin,
                keep_copy=keep_copy,
            )
        finally:
            _RUNNING.clear()
            _CANCEL.clear()


def _trace_locked(
    text: str,
    *,
    budget: str,
    max_tokens: int | None,
    reason: str | None,
    limit: int | None,
    origin: Path,
    keep_copy: bool,
) -> dict[str, Any]:
    modules = _bubba()
    trace_id = _new_trace_id()
    root = traces_dir() / trace_id
    started = time.perf_counter()
    store_meta: dict[str, Any] = {}
    copy_ms = 0.0
    cancelled = False
    warnings: list[str] = []
    if keep_copy:
        warnings.append(f"the store copy was kept at {_relative(root / 'store')}")
    try:
        # A cancel that arrives before the copy must not leave a half copy: the
        # copy itself is inside this block, so the finally below reaches it.
        _check_cancel()
        store_meta = _copy_store(origin, root / "store")
        copy_ms = (time.perf_counter() - started) * 1000.0
        _check_cancel()
        payload = _collect(
            modules,
            text,
            budget=budget,
            max_tokens=max_tokens,
            reason=reason,
            limit=limit,
            root=root,
            trace_id=trace_id,
            store_meta=store_meta,
            warnings=warnings,
        )
    except TraceCancelled:
        cancelled = True
        raise
    finally:
        # A cancelled trace leaves nothing behind even when a copy was asked
        # for: the copy is a sandbox, not a result.
        if not keep_copy or cancelled:
            # The whole sandbox goes, not only the copy: opening the fabric also
            # creates vault/, inbox/ and reports/ in it.
            _remove_tree(root)
    payload["timings_ms"]["copy"] = round(copy_ms, 1)
    payload["timings_ms"]["total"] = round(
        copy_ms + float(payload["timings_ms"].get("retrieve", 0.0)), 1
    )
    payload["copy_kept"] = bool(keep_copy)
    payload["warnings"] = warnings
    _write_trace(payload)
    return payload


def _collect(
    modules: dict[str, Any],
    text: str,
    *,
    budget: str,
    max_tokens: int | None,
    reason: str | None,
    limit: int | None,
    root: Path,
    trace_id: str,
    store_meta: dict[str, Any],
    warnings: list[str],
) -> dict[str, Any]:
    paths = _sandbox_paths(modules["paths"], root)
    config_obj = modules["config"].MemoryConfig.from_paths(paths)
    fabric = modules["api"].MemoryFabric(config_obj)
    graphrag_mod = modules["graphrag"]
    prefix = str(modules["prefix"])
    try:
        retriever = fabric.retriever
        graph = fabric.graph
        hops = 2
        if limit is not None:
            hit_limit = max(1, int(limit))
        else:
            hit_limit = (
                graphrag_mod.DEEP_HIT_LIMIT if budget == "deep" else graphrag_mod.DEFAULT_HIT_LIMIT
            )
        caps = {
            "hits": int(hit_limit),
            "seeds": int(graphrag_mod.SEED_RECORDS),
            "graph_items": int(graphrag_mod.DEFAULT_MAX_GRAPH_ITEMS),
            "graph_hops": hops,
        }
        clock = time.perf_counter()
        hits = retriever.search(text, limit=hit_limit)
        search_ms = (time.perf_counter() - clock) * 1000.0
        _check_cancel()

        clock = time.perf_counter()
        seed_ids = modules["seed_nodes"](
            graph, text, [hit.record_id for hit in hits[: graphrag_mod.SEED_RECORDS]]
        )
        walk = graph.traverse(seed_ids, max_hops=hops, max_nodes=60, max_edges=100)
        nodes = {node["id"]: node for node in walk["nodes"]}
        edges = {edge["id"]: edge for edge in walk["edges"]}
        depth = _hop_depths(seed_ids, walk["edges"], hops)
        graph_items = graphrag_mod.graph_evidence_items(
            graph,
            text,
            [hit.record_id for hit in hits[: graphrag_mod.SEED_RECORDS]],
            max_hops=hops,
            max_items=graphrag_mod.DEFAULT_MAX_GRAPH_ITEMS,
            raw_store=fabric.raw,
        )
        graph_ms = (time.perf_counter() - clock) * 1000.0
        _check_cancel()

        clock = time.perf_counter()
        pack = retriever.build_evidence(
            text,
            budget=budget,
            max_tokens=max_tokens,
            reason=reason,
            limit=hit_limit,
            extra_items=graph_items,
            hits=hits,
            plan_extra={
                "retriever": "graphrag",
                "graph_hops": hops,
                "graph_items_produced": len(graph_items),
                "caps": caps,
            },
            persist=False,
        )
        pack_ms = (time.perf_counter() - clock) * 1000.0
        retrieve_ms = search_ms + graph_ms + pack_ms

        seed_prefixes = {hit.record_id for hit in hits[: graphrag_mod.SEED_RECORDS]}
        published = [item for item in pack.items if item.kind == "graph"]
        unplaced = [
            item
            for item in graph_items
            if item.record_id not in {row.record_id for row in published}
        ]
        channels = _channel_report(retriever)
        if not hits:
            warnings.append("the hybrid search returned no records: the pack is empty")
        if unplaced:
            warnings.append(
                f"{len(unplaced)} of {len(graph_items)} graph items did not fit the budget "
                f"of {pack.plan.get('max_tokens')} tokens"
            )
        payload: dict[str, Any] = {
            "trace_id": trace_id,
            "taken_at": _iso(time.time()),
            "query": text,
            "budget": budget,
            "persisted": False,
            "store_written": False,
            "store": store_meta,
            "embedder": {"name": channels["embedder"], "dim": channels["dim"]},
            "channels": channels,
            "caps": caps,
            "seeds": _seed_rows(hits, int(graphrag_mod.SEED_RECORDS)),
            "seed_nodes": _node_rows(seed_ids, graph, depth, seed_prefixes),
            "walk": {
                "seed_count": len(seed_ids),
                "nodes": len(walk["nodes"]),
                "edges": len(walk["edges"]),
                "max_hops": hops,
                "graph_items": _walk_items(published, prefix, nodes, edges, depth),
                "items_produced": len(graph_items),
                "items_unplaced": _walk_items(unplaced, prefix, nodes, edges, depth),
            },
            "items": _pack_items(pack),
            # The page must not print a count larger than the list it shows.
            "items_total": len(pack.items),
            "items_truncated": len(pack.items) > MAX_ITEMS,
            "pack": {
                "id": pack.id,
                "budget": pack.budget,
                "tokens": pack.tokens,
                "max_tokens": pack.plan.get("max_tokens"),
                "items": len(pack.items),
                "graph_items": sum(1 for item in pack.items if item.kind == "graph"),
                "confidence": round(float(pack.confidence), 6),
                "stopped_short": pack.plan.get("stopped_short"),
                "per_item_chars": pack.plan.get("per_item_chars"),
            },
            "plan": pack.plan,
            "prompt_block": pack.prompt_block(),
            "rendered": pack.rendered,
            "timings_ms": {
                "search": round(search_ms, 1),
                "graph": round(graph_ms, 1),
                "pack": round(pack_ms, 1),
                "retrieve": round(retrieve_ms, 1),
            },
            "copy_kept": False,
            "warnings": warnings,
        }
        return payload
    finally:
        fabric.close()


def _prune(folder: Path) -> None:
    """Keep the newest ``TRACE_KEEP`` records and drop their directories.

    A sandbox older than ten minutes with no record belongs to a trace that
    died before it wrote one, or a trace from another process that is still
    running; only the first kind is safe to remove, so the age gate keeps a
    sibling process from losing its copy.
    """

    try:
        records = sorted(folder.glob("rag-*.json"))
    except OSError:
        return
    for stale in records[:-TRACE_KEEP]:
        stale.unlink(missing_ok=True)
    kept = {path.stem for path in records[-TRACE_KEEP:]}
    try:
        entries = list(folder.iterdir())
    except OSError:
        return
    cutoff = time.time() - 600.0
    for entry in entries:
        if not entry.is_dir() or not entry.name.startswith("rag-") or entry.name in kept:
            continue
        try:
            if entry.stat().st_mtime > cutoff:
                continue
        except OSError:
            continue
        _remove_tree(entry)


def _write_trace(payload: dict[str, Any]) -> None:
    """Keep a small JSON record of each trace; prune the oldest."""

    folder = traces_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{payload['trace_id']}.json"
    try:
        path.write_text(json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")
    except OSError:
        LOG.warning("could not write the trace record at %s", path)
        return
    _prune(folder)
    _remember(payload)


def trace_path(trace_id: str) -> Path:
    """The JSON record for one trace. Raises ``LookupError`` for a bad id."""

    text = str(trace_id or "")
    if not _TRACE_ID.fullmatch(text) or text in {".", ".."}:
        raise LookupError("invalid trace id")
    folder = traces_dir().resolve()
    path = (folder / f"{text}.json").resolve()
    if not path.is_relative_to(folder):
        raise LookupError("invalid trace id")
    return path


def load_trace(trace_id: str) -> dict[str, Any] | None:
    """The record from disk, or None. Raises ``LookupError`` for a bad id."""

    path = trace_path(trace_id)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _export_stamp(value: Any) -> str:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        parsed = datetime.now(timezone.utc)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).strftime("%Y%m%d-%H%M%S")


def export_name(payload: dict[str, Any]) -> str:
    """A clear download name: the question and the time, and nothing else."""

    query = str((payload or {}).get("query") or "")
    slug = re.sub(r"[^a-z0-9]+", "-", query[:40].lower()).strip("-") or "question"
    return f"rag-trace-{slug}-{_export_stamp((payload or {}).get('taken_at'))}.json"


def _remember(payload: dict[str, Any]) -> None:
    """Add the trace to the in-memory history. Never fails a trace."""

    try:
        # Lazy: ``app`` imports this module, so a top-level import is a cycle.
        from app import history as history_mod
    except ImportError:
        return
    try:
        pack = payload.get("pack") or {}
        history_mod.remember(
            "trace",
            str(payload.get("trace_id") or ""),
            str(payload.get("query") or "")[:80],
            state="completed",
            summary=f"{pack.get('items', 0)} items, {pack.get('tokens', 0)} tokens",
            payload=payload,
        )
    except Exception:  # noqa: BLE001 - history is a convenience, not a result
        LOG.debug("could not remember the trace", exc_info=True)


def last_trace() -> dict[str, Any] | None:
    """The newest trace record on disk, or None."""

    folder = traces_dir()
    try:
        files = sorted(folder.glob("rag-*.json"))
    except OSError:
        return None
    if not files:
        return None
    try:
        return json.loads(files[-1].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def availability() -> dict[str, Any]:
    """Whether the tab can trace now, and the reason when it cannot."""

    store = source_store()
    db = store / "memory.sqlite3"
    if not db.is_file():
        return {
            "available": False,
            "reason": f"no memory store at {_relative(db)}",
            "store": _file_meta(db),
            "traces": len(list(traces_dir().glob("rag-*.json"))) if traces_dir().is_dir() else 0,
        }
    return {
        "available": True,
        "reason": "",
        "store": {
            "path": _relative(store),
            "bytes": _file_meta(db)["bytes"],
            "modified_at": _file_meta(db)["modified_at"],
        },
        "traces": len(list(traces_dir().glob("rag-*.json"))) if traces_dir().is_dir() else 0,
    }


__all__ = [
    "export_name",
    "TraceCancelled",
    "availability",
    "last_trace",
    "load_trace",
    "request_cancel",
    "source_store",
    "trace",
    "trace_path",
    "traces_dir",
]
