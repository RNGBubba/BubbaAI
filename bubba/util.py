"""Shared helpers: ids, time, hashing, normalization, atomic IO.

Everything here is deterministic across processes and restarts. Hashing never
uses Python's salted ``hash()``; it uses ``hashlib.blake2b``/``sha256`` so a
record written in one process is found by a read in the next one.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import time
import unicodedata
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_INLINE_WS_RE = re.compile(r"[ \t\f\v\u00a0]+")
_WS_AROUND_NEWLINE_RE = re.compile(r"[ \t]*\n[ \t]*")
_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def now_iso() -> str:
    """UTC timestamp in the JSON-friendly ``YYYY-MM-DDTHH:MM:SSZ`` form."""

    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def new_id(prefix: str) -> str:
    """A random but readable identifier such as ``rec_1f4c...``."""

    return f"{prefix}_{os.urandom(8).hex()}"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | os.PathLike[str], chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def blake2b_hex(data: bytes, size: int = 8) -> str:
    return hashlib.blake2b(data, digest_size=size).hexdigest()


def stable_int(text: str, digest_size: int = 8) -> int:
    """A stable 64-bit integer for ``text``; identical in every process."""

    return int.from_bytes(
        hashlib.blake2b(text.encode("utf-8"), digest_size=digest_size).digest(), "little"
    )


def normalize_text(text: str) -> str:
    """Canonical text used for content hashes and duplicate detection.

    NFC-normalizes, removes control characters except newlines, collapses
    horizontal whitespace, strips each line and drops empty lines. Two records
    that differ only in spacing or line wrapping therefore share a content hash.
    """

    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    text = unicodedata.normalize("NFC", text)
    text = _CONTROL_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WS_AROUND_NEWLINE_RE.sub("\n", text)
    text = _INLINE_WS_RE.sub(" ", text)
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line).strip()


_TOKEN_COUNTER: Callable[[str], int] | None = None


def set_token_counter(counter: Callable[[str], int] | None) -> None:
    """Install a real tokenizer counter for budgets, or ``None`` to reset.

    The serving layer installs its tokenizer here once at start-up, so every
    budget is counted in real tokens. With no counter installed the estimate
    stays a documented 4-characters-per-token heuristic, which is only a
    fallback for torch-free callers.
    """

    global _TOKEN_COUNTER
    if counter is not None and not callable(counter):
        raise TypeError("token counter must be callable")
    _TOKEN_COUNTER = counter


def token_estimate(text: str) -> int:
    """Token count for budgets: the installed counter, else 4 chars/token."""

    if _TOKEN_COUNTER is not None:
        return max(1, int(_TOKEN_COUNTER(text)))
    return max(1, math.ceil(len(text) / 4.0))


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def read_json(path: str | os.PathLike[str], default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        if default is not None:
            return default
        raise


def write_json(path: str | os.PathLike[str], obj: Any) -> str:
    return atomic_write_text(
        path, json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes) -> str:
    """Write ``data`` atomically (temp file, fsync, replace) and return its sha256.

    A crash never leaves a half-written file at ``path``; the previous file stays
    readable until the rename completes.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-")
    try:
        with os.fdopen(handle, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return sha256_bytes(data)


def atomic_write_text(path: str | os.PathLike[str], text: str) -> str:
    return atomic_write_bytes(path, text.encode("utf-8"))


def append_jsonl(path: str | os.PathLike[str], record: dict) -> None:
    """Append one durable line to a JSONL journal (used by the append-only index)."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def iter_jsonl(path: str | os.PathLike[str]) -> Iterator[dict]:
    path = Path(path)
    if not path.exists():
        return
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def read_jsonl(path: str | os.PathLike[str]) -> list[dict]:
    return list(iter_jsonl(path))


def ensure_dir(path: str | os.PathLike[str]) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_filename(name: str, max_len: int = 80) -> str:
    """A deterministic, portable file stem for a vault note."""

    name = unicodedata.normalize("NFC", name or "")
    name = name.replace(" ", "-").replace("/", "-")
    name = _SAFE_RE.sub("", name)
    name = name.strip(".-_")
    if len(name) > max_len:
        name = name[:max_len].rstrip(".-_")
    return name or "note"


def unique_slug(text: str, taken: Iterable[str] = (), max_len: int = 48) -> str:
    """A unique, stable slug: ``text`` plus a short content hash suffix."""

    base = safe_filename(text.lower(), max_len=max_len)
    taken = set(taken)
    if base not in taken:
        return base
    suffix = blake2b_hex(text.encode("utf-8"), 4)
    candidate = f"{base}-{suffix}"
    counter = 1
    while candidate in taken:
        counter += 1
        candidate = f"{base}-{suffix}-{counter}"
    return candidate


def human_bytes(count: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(count) < 1024.0 or unit == "TiB":
            return f"{count:.1f} {unit}"
        count /= 1024.0
    return f"{count:.1f} TiB"


def percent(part: float, total: float) -> float:
    return 0.0 if not total else float(part) / float(total)
