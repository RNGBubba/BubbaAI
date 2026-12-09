"""Model errors that callers must see instead of a silent truncation."""

from __future__ import annotations


class ContextLengthError(ValueError):
    """A request or sequence exceeds the model's declared context window.

    Bubba never truncates a request and then calls the result 256K. The error
    carries the exact limit and the requested size so the caller can react.
    """

    def __init__(self, message: str, limit: int | None = None, requested: int | None = None):
        super().__init__(message)
        self.limit = limit
        self.requested = requested
