"""Stop a test or script from opening the live memory store.

``store/memory.sqlite3`` is the owner's data. A test must use a copy. This
module gives three layers of protection:

* :func:`assert_not_live_store` raises for a read-write open of a live path.
* :func:`install` wraps ``sqlite3.connect`` so every read-write open is checked,
  including opens that do not go through :mod:`bubba.cognition.memory.db`.
* ``BUBBA_STORE_GUARD=1`` makes ``db.connect`` check as well, so a process that
  never calls :func:`install` is still covered.

``BUBBA_ALLOW_LIVE_STORE=1`` is the deliberate escape hatch for the owner's own
app or a maintenance script. A read-only URI (``mode=ro``) is always allowed:
reading the store is not the risk, writing it is.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

GUARD_ENV = "BUBBA_STORE_GUARD"
ALLOW_ENV = "BUBBA_ALLOW_LIVE_STORE"

_STORE_FILES = ("memory.sqlite3", "memory.sqlite3-wal", "memory.sqlite3-shm")


class LiveStoreAccessError(RuntimeError):
    """A read-write open of the live memory store was attempted."""


def project_root() -> Path:
    """The repository root: ``bubba/cognition/memory/guard.py`` -> four levels up."""

    return Path(__file__).resolve().parents[3]


def live_store_paths(root: str | Path | None = None) -> tuple[Path, ...]:
    """The live store database and its WAL shard, resolved."""

    base = Path(root) if root is not None else project_root()
    store = (base / "store").resolve()
    return tuple(store / name for name in _STORE_FILES)


def guard_enabled() -> bool:
    return os.environ.get(GUARD_ENV) == "1"


def allow_live_store() -> bool:
    return os.environ.get(ALLOW_ENV) == "1"


def _norm(path: str | os.PathLike[str]) -> str:
    try:
        resolved = Path(path).resolve()
    except OSError:
        resolved = Path(path)
    return os.path.normcase(str(resolved))


def is_live_store_path(path: str | os.PathLike[str], root: str | Path | None = None) -> bool:
    """True when ``path`` is the live database or one of its shard files."""

    candidate = _norm(path)
    return any(candidate == _norm(live) for live in live_store_paths(root))


def assert_not_live_store(
    path: str | os.PathLike[str],
    *,
    mode: str = "rw",
    root: str | Path | None = None,
) -> None:
    """Raise when a read-write open targets the live store.

    ``mode="ro"`` is always allowed. ``BUBBA_ALLOW_LIVE_STORE=1`` disables the
    check for the owner's own process.
    """

    if mode != "rw" or allow_live_store():
        return
    if is_live_store_path(path, root):
        raise LiveStoreAccessError(
            f"refusing a read-write open of the live memory store: {path}\n"
            "Tests and scripts must use a copy. Set BUBBA_ALLOW_LIVE_STORE=1 only "
            "for the owner's own app or a deliberate maintenance run."
        )


def _is_read_only_uri(database: Any) -> bool:
    if not isinstance(database, (str, bytes, os.PathLike)):
        return False
    text = os.fspath(database)
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    return "mode=ro" in text


_real_connect = sqlite3.connect
_installed = False


def _guarded_connect(database: Any, *args: Any, **kwargs: Any) -> sqlite3.Connection:
    if not _is_read_only_uri(database):
        assert_not_live_store(database)
    return _real_connect(database, *args, **kwargs)


def install() -> None:
    """Wrap ``sqlite3.connect`` for this process. Idempotent."""

    global _installed
    if _installed:
        return
    sqlite3.connect = _guarded_connect  # type: ignore[assignment]
    _installed = True


def uninstall() -> None:
    """Restore the real ``sqlite3.connect``. Idempotent."""

    global _installed
    if not _installed:
        return
    sqlite3.connect = _real_connect  # type: ignore[assignment]
    _installed = False
