"""The last 20 captures and traces, held in this process only (Phase 5).

The list is a convenience, not a record: it lives in the server process, it is
lost on restart, and the files on disk (``data/internals/jobs`` and
``data/internals/traces``) stay the source of truth for anything that must last.

An entry keeps the payload of a trace so reopening it never depends on the JSON
ring, which keeps only the newest ten files. A capture entry keeps the job id
only: its events are in the job folder, and the page replays them from there.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any

LIMIT = 20
NOTE = (
    "The list lives in the server process and holds the last 20 captures and "
    "traces. Restart the server and the list is empty; the files on disk stay."
)
KINDS = ("capture", "trace")

_LOCK = threading.Lock()
_ITEMS: deque[dict[str, Any]] = deque(maxlen=LIMIT)


def _iso(stamp: float) -> str:
    return datetime.fromtimestamp(stamp, tz=timezone.utc).isoformat(timespec="seconds")


def remember(
    kind: str,
    ident: str,
    label: str,
    *,
    state: str = "",
    summary: str = "",
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Add one entry. A repeat of the same kind and id replaces the old one.

    A capture is remembered when it starts and again when it ends, so the list
    never shows the same capture twice.
    """

    if kind not in KINDS:
        raise ValueError(f"unknown history kind {kind!r}")
    entry = {
        "kind": kind,
        "id": str(ident),
        "label": str(label or ident),
        "state": str(state or ""),
        "summary": str(summary or ""),
        "at": _iso(time.time()),
        "payload": payload,
    }
    with _LOCK:
        existing = [
            item for item in _ITEMS if not (item["kind"] == kind and item["id"] == entry["id"])
        ]
        _ITEMS.clear()
        _ITEMS.extend(existing)
        _ITEMS.append(entry)
    return _public(entry)


def update(kind: str, ident: str, **fields: Any) -> dict[str, Any] | None:
    """Change one entry in place; unknown ids are ignored."""

    with _LOCK:
        for item in _ITEMS:
            if item["kind"] == kind and item["id"] == ident:
                for key, value in fields.items():
                    if key in {"kind", "id", "payload"}:
                        continue
                    item[key] = value
                return _public(item)
    return None


def _public(entry: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in entry.items() if key != "payload"}


def items() -> list[dict[str, Any]]:
    """Newest first, without the payloads."""

    with _LOCK:
        return [_public(item) for item in reversed(_ITEMS)]


def get(kind: str, ident: str) -> dict[str, Any] | None:
    """One entry with its payload, or None."""

    with _LOCK:
        for item in _ITEMS:
            if item["kind"] == kind and item["id"] == ident:
                return dict(item)
    return None


def clear() -> None:
    with _LOCK:
        _ITEMS.clear()


def snapshot() -> dict[str, Any]:
    return {"items": items(), "limit": LIMIT, "note": NOTE, "restart_loses_it": True}


__all__ = ["LIMIT", "NOTE", "clear", "get", "items", "remember", "snapshot", "update"]
