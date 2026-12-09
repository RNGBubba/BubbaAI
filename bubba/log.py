"""One logging setup for the whole package.

``configure()`` is idempotent: it installs its handlers once per process, so a
CLI, a server and a test can all call it without duplicating lines. Every line
carries a request id, which the serving layer sets from ``X-Request-Id`` or
generates per request, so one request can be followed across modules.

Nothing here writes to the store or the checkpoint directory; the optional file
handler goes to the path the caller names.
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
import uuid
from contextvars import ContextVar
from pathlib import Path
from typing import Any

FORMAT = (
    "time=%(asctime)s level=%(levelname)s logger=%(name)s request_id=%(request_id)s msg=%(message)s"
)
DATEFMT = "%Y-%m-%dT%H:%M:%S%z"
MAX_BYTES = 10 * 1024 * 1024
BACKUP_COUNT = 3
_HANDLER_FLAG = "_bubba_handler"

_request_id: ContextVar[str] = ContextVar("bubba_request_id", default="-")


def new_request_id() -> str:
    """Return a short random id for one request."""

    return uuid.uuid4().hex[:16]


def set_request_id(value: str | None = None) -> str:
    """Set the current request id (generating one when ``value`` is empty)."""

    request_id = str(value).strip() if value else ""
    if not request_id:
        request_id = new_request_id()
    _request_id.set(request_id)
    return request_id


def get_request_id() -> str:
    """Return the current request id, or ``"-"`` outside a request."""

    return _request_id.get()


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = _request_id.get()
        return True


def _prepare(handler: logging.Handler) -> logging.Handler:
    setattr(handler, _HANDLER_FLAG, True)
    handler.addFilter(_RequestIdFilter())
    handler.setFormatter(logging.Formatter(FORMAT, DATEFMT))
    return handler


def _is_stream(handler: logging.Handler) -> bool:
    return isinstance(handler, logging.StreamHandler) and not isinstance(
        handler, logging.FileHandler
    )


def configure(
    level: str | int = "INFO",
    path: str | Path | None = None,
    *,
    stream: bool = True,
) -> logging.Logger:
    """Configure the ``bubba`` logger once and return it.

    A second call with the same arguments adds nothing. A call with a new
    ``path`` adds one file handler for that path and keeps the existing ones.
    """

    logger = logging.getLogger("bubba")
    logger.setLevel(
        level if isinstance(level, int) else getattr(logging, str(level).upper(), logging.INFO)
    )
    logger.propagate = False
    installed = [handler for handler in logger.handlers if getattr(handler, _HANDLER_FLAG, False)]

    if stream and not any(_is_stream(handler) for handler in installed):
        logger.addHandler(_prepare(logging.StreamHandler(sys.stderr)))

    if path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        resolved = str(target.resolve())
        known = {
            getattr(handler, "baseFilename", None)
            for handler in installed
            if isinstance(handler, logging.FileHandler)
        }
        if resolved not in known:
            logger.addHandler(
                _prepare(
                    logging.handlers.RotatingFileHandler(
                        resolved,
                        maxBytes=MAX_BYTES,
                        backupCount=BACKUP_COUNT,
                        encoding="utf-8",
                    )
                )
            )
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return ``bubba.<name>``; the name is not prefixed twice."""

    clean = str(name).strip()
    if clean == "bubba" or clean.startswith("bubba."):
        return logging.getLogger(clean)
    return logging.getLogger(f"bubba.{clean}")


def handlers() -> list[Any]:
    """Return the handlers ``configure`` installed (for tests and diagnostics)."""

    return [
        handler
        for handler in logging.getLogger("bubba").handlers
        if getattr(handler, _HANDLER_FLAG, False)
    ]


__all__ = [
    "BACKUP_COUNT",
    "FORMAT",
    "MAX_BYTES",
    "configure",
    "get_logger",
    "get_request_id",
    "handlers",
    "new_request_id",
    "set_request_id",
]
