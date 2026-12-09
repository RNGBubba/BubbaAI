"""A small foreground daemon: run a memory pass on an interval, resumably.

It is deliberately not a service installer. Start it in a terminal, a tmux
session or the OS scheduler. ``store/daemon.stop`` asks it to stop; a heartbeat
with the last pass result is written to ``store/daemon.json`` after every pass.

Run: ``bubba memory daemon --interval 900``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from ...log import get_logger
from ...util import atomic_write_text, now_iso
from .api import MemoryFabric, open_memory

LOG = get_logger("memory.daemon")

# A lock untouched for this long belongs to a dead daemon (FS-14). The running
# daemon renews it after every pass, so a 30-minute pass is still "alive".
LOCK_STALE_SECONDS = 120.0


def _lock_path(store: Path) -> Path:
    return store / "daemon.lock"


def _read_lock(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _lock_is_stale(path: Path, stale_after: float) -> bool:
    try:
        return (time.time() - path.stat().st_mtime) > stale_after
    except OSError:
        return True


def acquire_lock(store: str | Path, *, stale_after: float = LOCK_STALE_SECONDS) -> Path:
    """Take the single-instance lock, or raise when another daemon holds it.

    The lock is a pid + start time and the file mtime is the heartbeat. A lock
    whose mtime is older than ``stale_after`` is treated as abandoned and
    replaced, so a crashed daemon does not block the next one forever.
    """

    path = _lock_path(Path(store))
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"pid": os.getpid(), "started_at": now_iso()}, sort_keys=True)
    for attempt in range(2):
        try:
            handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if attempt == 0 and _lock_is_stale(path, stale_after):
                path.unlink(missing_ok=True)
                continue
            holder = _read_lock(path) or {}
            raise RuntimeError(
                "another memory daemon is running "
                f"(pid {holder.get('pid')} since {holder.get('started_at')}); "
                f"stop it or remove {path}"
            ) from None
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(payload + "\n")
        return path
    raise RuntimeError(f"could not take the daemon lock at {path}")


def renew_lock(path: str | Path) -> None:
    """Touch the lock so a long pass does not look abandoned."""

    try:
        os.utime(Path(path))
    except OSError:
        pass


def release_lock(path: str | Path) -> None:
    Path(path).unlink(missing_ok=True)


def status(store: str | Path | None = None) -> dict[str, Any]:
    """Report the lock holder and the last heartbeat without opening the DB."""

    if store is None:
        from .config import MemoryConfig

        base = MemoryConfig.from_paths().store
    else:
        base = Path(store)
    lock = _lock_path(base)
    heartbeat_path = base / "daemon.json"
    heartbeat: Any = None
    if heartbeat_path.is_file():
        try:
            heartbeat = json.loads(heartbeat_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            heartbeat = None
    return {
        "store": str(base),
        "locked": lock.exists(),
        "lock": _read_lock(lock) if lock.exists() else None,
        "heartbeat": heartbeat,
    }


def _open_fabric(store: str | Path | None) -> MemoryFabric:
    if store is None:
        return open_memory()
    from .config import MemoryConfig

    base = MemoryConfig.from_paths()
    target = Path(store)
    return MemoryFabric(
        MemoryConfig(
            root=base.root,
            store=target,
            vault=base.vault,
            inbox=base.inbox,
            reports=base.reports,
            db_path=target / "memory.sqlite3",
        )
    )


def heartbeat_status(store: str | Path) -> dict[str, Any] | None:
    """Read the heartbeat written after every pass (ML-28).

    The daemon wrote ``daemon.json`` and nothing read it. This is the reader: it
    returns the payload with ``age_seconds``, or ``None`` when no daemon has run.
    """

    path = Path(store) / "daemon.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        age = max(0.0, time.time() - path.stat().st_mtime)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    return {**payload, "age_seconds": round(age, 1)}


def run(
    interval: float = 900.0,
    once: bool = False,
    reason: str = "daemon",
    stop_file: str | Path | None = None,
    store: str | Path | None = None,
) -> dict[str, Any]:
    if interval <= 0:
        raise ValueError("interval must be positive")
    fabric: MemoryFabric = _open_fabric(store)
    store = Path(fabric.config.store)
    stop = Path(stop_file) if stop_file else store / "daemon.stop"
    heartbeat = store / "daemon.json"
    previous = heartbeat_status(store)
    if previous is not None:
        LOG.info(
            "previous heartbeat status=%s age_seconds=%s",
            previous.get("status"),
            previous.get("age_seconds"),
        )
    last: dict[str, Any] = {}
    # A one-shot pass is short; the long-running daemon must be unique (FS-14).
    lock = None if once else acquire_lock(store)
    try:
        while True:
            started = now_iso()
            try:
                report = fabric.pass_(reason=reason)
                last = {
                    "status": "ok",
                    "started_at": started,
                    "finished_at": now_iso(),
                    "pass": report["pass"],
                    "records": report["stats"].get("ingested", 0),
                    "vault_changed": report["stats"].get("vault", {}).get("changed", 0),
                    "interval_seconds": interval,
                    "pid": os.getpid(),
                }
            except Exception as exc:
                last = {
                    "status": "error",
                    "started_at": started,
                    "finished_at": now_iso(),
                    "error": f"{type(exc).__name__}: {exc}",
                    "interval_seconds": interval,
                    "pid": os.getpid(),
                }
                LOG.exception("pass failed: %s", last["error"])
                if once:
                    raise
            atomic_write_text(heartbeat, json.dumps(last, indent=2, sort_keys=True) + "\n")
            if lock is not None:
                renew_lock(lock)
            LOG.info(
                "pass status=%s pass=%s records=%s",
                last.get("status"),
                last.get("pass"),
                last.get("records"),
            )
            if once:
                return last
            deadline = time.time() + interval
            while time.time() < deadline:
                if stop.exists():
                    stop.unlink(missing_ok=True)
                    return last
                time.sleep(min(1.0, max(0.05, deadline - time.time())))
    except KeyboardInterrupt:
        last = {**last, "status": "stopped", "finished_at": now_iso()}
        return last
    finally:
        if lock is not None:
            release_lock(lock)
        fabric.close()


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run or inspect the memory daemon")
    parser.add_argument("interval", nargs="?", type=float, default=900.0)
    parser.add_argument("--once", action="store_true", help="run one pass and exit")
    parser.add_argument("--status", action="store_true", help="print the lock and heartbeat")
    parser.add_argument("--store", default=None, help="store directory (default: project store)")
    args = parser.parse_args(argv)
    if args.status:
        print(json.dumps(status(args.store), indent=2, sort_keys=True))
        return 0
    stop = Path(args.store) / "daemon.stop" if args.store else None
    result = run(
        interval=args.interval,
        once=args.once,
        stop_file=stop,
        store=args.store,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
