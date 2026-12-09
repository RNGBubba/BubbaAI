"""Cross-process file locks and atomic JSON writes.

The server and the trainer are separate processes that both update
``runs/<id>/status.json``. A plain read-modify-write loses fields when the two
overlap, so every update takes an exclusive lock on ``status.json.lock`` first.

The lock is an OS byte-range lock (``msvcrt.locking`` on Windows,
``fcntl.flock`` elsewhere), so it works across processes and is released by the
kernel if a process dies. This module imports only the standard library: the
trainer loads it without pulling in FastAPI.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def lock_path(path: Path | str) -> Path:
    """The sidecar lock file used for ``path``."""

    target = Path(path)
    return target.with_suffix(target.suffix + ".lock")


@contextmanager
def file_lock(path: Path | str, timeout: float = 10.0, poll: float = 0.02) -> Iterator[None]:
    """Hold an exclusive lock on ``path`` for the duration of the block.

    ``path`` is created if it does not exist. A lock that cannot be taken
    within ``timeout`` seconds raises ``TimeoutError`` rather than hanging.
    """

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle = target.open("a+b")
    deadline = time.monotonic() + timeout
    locked = False
    try:
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"could not lock {target} within {timeout:.1f}s") from None
                time.sleep(poll)
        yield
    finally:
        if locked:
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        handle.close()


def atomic_json(path: Path | str, payload: Any) -> None:
    """Write JSON through a temporary file and ``os.replace``."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, target)


def update_json(path: Path | str, **fields: Any) -> dict[str, Any]:
    """Read-modify-write a JSON object under the lock, and return the result.

    A missing or unreadable file is treated as ``{}`` so a first write works.
    """

    target = Path(path)
    with file_lock(lock_path(target)):
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        payload.update(fields)
        atomic_json(target, payload)
        return payload
