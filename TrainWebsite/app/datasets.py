"""Hugging Face dataset discovery and streaming downloads.

Rows are written as zstd parquet shards under data/datasets/<slug>/shards. A
dataset is usable for training only when manifest.json exists and is complete.
Downloads run in one background worker so a "Download all" cannot saturate the
disk with parallel streams.
"""

from __future__ import annotations

import itertools
import json
import logging
import os
import queue
import secrets
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from common.splits import split_bounds
from fastapi import HTTPException
from huggingface_hub import HfApi

from . import config
from .schemas import DatasetDownload

LOG = logging.getLogger("trainwebsite.datasets")

_FIVE = config.FIVE_DATASETS
_SCHEMA = pa.schema([("text", pa.string()), ("messages", pa.string())])
_SHARD_ROWS = 5000
_TEXT_KEYS = (
    "text",
    "content",
    "story",
    "document",
    "article",
    "body",
    "raw_content",
    "transcript",
    "context",
    "passage",
    "abstract",
)
_PROMPT_KEYS = ("question", "query", "instruction", "prompt", "input")
_CONTEXT_KEYS = ("context", "passage", "input", "document", "article", "body")
_OUTPUT_KEYS = ("answer", "answers", "output", "response", "completion")
_SUMMARY_KEYS = ("summary", "highlights", "abstract")
_SUMMARY_SOURCE_KEYS = ("article", "document", "text", "content", "body", "story", "passage")
_CHAT_KEYS = ("messages", "conversations", "conversation")

_JOBS: dict[str, dict[str, Any]] = {}
_JOB_LOCK = threading.Lock()
# A bounded queue: a burst of "Download all" clicks cannot pile up an
# unbounded number of multi-hour jobs in the API process (TW-12).
_QUEUE: queue.Queue[str] = queue.Queue(maxsize=8)
_WORKER_LOCK = threading.Lock()
_WORKER: threading.Thread | None = None
_API: HfApi | None = None
# The Hub metadata call is slow and rate-limited; cache it for 30 s (TW-12).
_INFO_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_INFO_TTL = 30.0
_INFO_LOCK = threading.Lock()


def _api() -> HfApi:
    global _API
    if _API is None:
        _API = HfApi()
    return _API


def _token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def _new_job_id() -> str:
    import secrets

    return f"dl-{_stamp()}-{secrets.token_hex(2)}"


def dataset_slug(repo: str, name: str | None, split: str) -> str:
    return config.slugify(f"{repo}__{name or 'default'}__{split}")


def _persist(job: dict[str, Any]) -> None:
    path = config.DATA_JOBS / f"{job['id']}.json"
    payload = {key: value for key, value in job.items() if not key.startswith("_")}
    config.write_json(path, payload)


def _public(job: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in job.items() if not key.startswith("_")}


# --------------------------------------------------------------------- search
def search(query: str, limit: int = 20) -> list[dict[str, Any]]:
    query = (query or "").strip()
    try:
        found = _api().list_datasets(
            search=query or None,
            sort="downloads",
            limit=max(1, min(int(limit), 50)),
            expand=["downloads", "likes", "cardData", "gated", "lastModified"],
        )
    except Exception as exc:  # noqa: BLE001 - surface a readable error
        # The Hub message can carry a token or an internal URL, so the browser
        # gets a fixed sentence plus a reference id (TW-17).
        ref = secrets.token_hex(4)
        LOG.exception("hub search failed (ref %s)", ref)
        raise HTTPException(status_code=502, detail=f"Hub search failed (ref {ref})") from exc
    items: list[dict[str, Any]] = []
    for info in found:
        card = info.cardData or {}
        items.append(
            {
                "id": info.id,
                "downloads": getattr(info, "downloads", None),
                "likes": getattr(info, "likes", None),
                "license": card.get("license") if isinstance(card, dict) else None,
                "gated": bool(getattr(info, "gated", False)),
                "updated": str(getattr(info, "lastModified", "") or ""),
            }
        )
    return items


# ----------------------------------------------------------------------- info
def _fetch_server_info(url: str) -> dict[str, Any] | None:
    request = urllib.request.Request(url, headers={"User-Agent": "TrainWebsite/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=12) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None
    return payload if isinstance(payload, dict) else None


def _server_info(repo: str) -> dict[str, Any] | None:
    url = "https://datasets-server.huggingface.co/info?dataset=" + urllib.parse.quote(repo, safe="")
    payload = _fetch_server_info(url)
    if payload is None:
        # One retry with backoff: a single dropped connection used to make the
        # whole info panel fall back to guesses (T-12).
        time.sleep(0.5)
        payload = _fetch_server_info(url)
        if payload is None:
            LOG.warning("dataset server info unavailable for %s", repo)
    return payload


def info(repo: str) -> dict[str, Any]:
    """Dataset metadata, cached for 30 s (TW-12).

    The Hub metadata call is slow and rate-limited; the preview and info panels
    used to hit it on every keystroke.
    """

    repo = (repo or "").strip()
    now = time.monotonic()
    with _INFO_LOCK:
        cached = _INFO_CACHE.get(repo)
        if cached is not None and now - cached[0] < _INFO_TTL:
            return dict(cached[1])
    result = _info_uncached(repo)
    with _INFO_LOCK:
        _INFO_CACHE[repo] = (time.monotonic(), dict(result))
    return result


def _info_uncached(repo: str) -> dict[str, Any]:
    repo = (repo or "").strip()
    if not repo or "/" not in repo:
        raise HTTPException(status_code=400, detail="dataset id must look like org/name")
    server = _server_info(repo)
    configs: list[dict[str, Any]] = []
    download_size: int | None = None
    if server:
        infos = server.get("dataset_info") or {}
        for name, meta in infos.items():
            splits = []
            for split_name, split_meta in (meta.get("splits") or {}).items():
                splits.append(
                    {
                        "name": split_name,
                        "rows": split_meta.get("num_examples"),
                        "bytes": split_meta.get("num_bytes"),
                    }
                )
            configs.append({"name": name, "splits": splits})
            if isinstance(meta.get("download_size"), int):
                download_size = (download_size or 0) + int(meta["download_size"])
        if isinstance(server.get("download_size"), int):
            download_size = int(server["download_size"])
    try:
        card = _api().dataset_info(repo, token=_token())
    except Exception:  # noqa: BLE001 - fall back to the public server data
        LOG.warning("dataset card unavailable for %s", repo, exc_info=True)
        card = None
    if not configs:
        try:
            names = _api().get_dataset_config_names(repo, token=_token())
        except Exception:  # noqa: BLE001
            LOG.warning("dataset config names unavailable for %s", repo, exc_info=True)
            names = ["default"]
        for name in names:
            try:
                splits = _api().get_dataset_split_names(repo, name, token=_token())
            except Exception:  # noqa: BLE001
                LOG.warning("dataset splits unavailable for %s/%s", repo, name, exc_info=True)
                splits = ["train"]
            configs.append(
                {
                    "name": name,
                    "splits": [{"name": split, "rows": None, "bytes": None} for split in splits],
                }
            )
    if not configs:
        configs = [{"name": "default", "splits": [{"name": "train", "rows": None, "bytes": None}]}]
    card_data = getattr(card, "cardData", None) if card is not None else None

    def card_value(key: str) -> Any:
        if card_data is None:
            return None
        getter = getattr(card_data, "get", None)
        if callable(getter):
            try:
                return getter(key)
            except Exception:  # noqa: BLE001 - card metadata is best effort
                return None
        return None

    license_name = card_value("license")
    description = str(card_value("pretty_name") or card_value("license_name") or "")[:400]
    return {
        "id": repo,
        "license": license_name,
        "gated": bool(getattr(card, "gated", False)) if card is not None else False,
        "description": description,
        "download_size": download_size,
        "configs": configs,
    }


# -------------------------------------------------------------------- preview
def _load_streaming(repo: str, name: str | None, split: str):
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"split": split, "streaming": True}
    if name:
        kwargs["name"] = name
    token = _token()
    if token:
        kwargs["token"] = token
    return load_dataset(repo, **kwargs)


def _stream_rows(
    job: dict[str, Any], repo: str, name: str | None, split: str
) -> Iterable[dict[str, Any]]:
    """Yield the split, reopening at the last source row after a transient error.

    Hugging Face streaming can disconnect partway through a multi-million-row
    split. Reopening with ``skip(consumed)`` lets the writer keep its completed
    shards and continue instead of throwing away the whole download.
    """

    consumed = 0
    attempts = 0
    while True:
        try:
            stream = _load_streaming(repo, name, split)
            if consumed:
                skipper = getattr(stream, "skip", None)
                stream = (
                    skipper(consumed)
                    if callable(skipper)
                    else itertools.islice(stream, consumed, None)
                )
            for row in stream:
                consumed += 1
                yield row
            return
        except Exception as exc:  # noqa: BLE001 - retry transport failures here
            if _cancelled(job):
                return
            LOG.warning(
                "stream interrupted for %s at row %s (attempt %s)",
                repo,
                consumed,
                attempts + 1,
                exc_info=True,
            )
            attempts += 1
            if attempts >= 3:
                raise RuntimeError(f"stream failed after {attempts} attempts: {exc}") from exc
            job.update(
                message=f"stream interrupted; retrying at row {consumed:,} ({attempts}/2)",
                rows_done=job.get("rows_done"),
            )
            _persist(job)
            time.sleep(attempts)
            if _cancelled(job):
                return


def _role(value: Any) -> str:
    text = str(value or "").lower()
    return {
        "human": "user",
        "user": "user",
        "gpt": "assistant",
        "assistant": "assistant",
        "system": "system",
        "tool": "tool",
        "function": "tool",
    }.get(text, text or "user")


def _content(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
        return "\n".join(part for part in parts if part)
    if value is None:
        return ""
    return str(value)


def _normalise_chat(value: Any) -> list[dict[str, str]] | None:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(value, list):
        return None
    messages: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        role = item.get("role") or item.get("from") or item.get("speaker")
        content = item.get("content", item.get("value", item.get("text")))
        if role is None and content is None:
            continue
        rendered = _content(content)
        if not rendered.strip():
            continue
        messages.append({"role": _role(role), "content": rendered})
    return messages or None


def _first_text(row: dict[str, Any], keys: tuple[str, ...]) -> tuple[str, str] | None:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return key, value.strip()
    return None


def _answer_text(value: Any) -> str:
    """Flatten the common answer shapes (string, list, SQuAD-style dict)."""

    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts = [_answer_text(item) for item in value]
        return "\n".join(part for part in parts if part).strip()
    if isinstance(value, dict):
        for key in ("text", "answer", "value", "content"):
            if key in value:
                text = _answer_text(value[key])
                if text:
                    return text
    return ""


def _qa_pair(row: dict[str, Any]) -> list[dict[str, str]] | None:
    """Build a chat row from question/instruction + answer-style datasets.

    SQuAD, Alpaca and similar datasets have no ``messages`` column. Without this
    bridge, auto-detection would pick a single string such as SQuAD's title and
    silently train on the wrong content.
    """

    prompt = _first_text(row, _PROMPT_KEYS)
    output = None
    for key in _OUTPUT_KEYS:
        text = _answer_text(row.get(key))
        if text:
            output = text
            break
    if prompt is None or not output:
        return None
    question = prompt[1]
    context = None
    for key in _CONTEXT_KEYS:
        if key == prompt[0]:
            continue
        value = row.get(key)
        if isinstance(value, str) and value.strip() and value.strip() != question:
            context = value.strip()
            break
    user = f"{context}\n\n{question}" if context else question
    return [
        {"role": "user", "content": user},
        {"role": "assistant", "content": output},
    ]


def _summary_pair(row: dict[str, Any]) -> list[dict[str, str]] | None:
    """Build a chat row from article/text + summary-style datasets.

    CNN/DailyMail uses ``article`` + ``highlights``; other corpora use
    ``text``/``document`` + ``summary``. Without this branch, the source column
    wins and the training target is silently discarded.
    """

    source = _first_text(row, _SUMMARY_SOURCE_KEYS)
    target = _first_text(row, _SUMMARY_KEYS)
    if source is None or target is None:
        return None
    if source[0] == target[0] or source[1] == target[1]:
        return None
    return [
        {"role": "user", "content": f"Summarize the following:\n\n{source[1]}"},
        {"role": "assistant", "content": target[1]},
    ]


def _chat_to_text(messages: list[dict[str, str]]) -> str:
    return "\n\n".join(
        f"{message['role'].capitalize()}: {message['content']}" for message in messages
    )


def _detect(
    row: dict[str, Any], requested: str, text_field: str | None
) -> tuple[str, Any, str | None] | None:
    """Return ``(kind, value, text_field)`` for one usable row, else None.

    Auto mode is intentionally conservative: explicit chat columns first, then
    question/instruction pairs, then known text columns. It never falls back to
    an arbitrary string field, which could silently select a title or label.
    Returns None instead of raising so sparse blank rows (TinyStories has a few)
    cannot abort a multi-million-row download.
    """

    if text_field and requested in {"auto", "text"}:
        value = row.get(text_field)
        if isinstance(value, str) and value.strip():
            return "text", value, text_field
        return None
    if requested in {"auto", "chat"}:
        for key in _CHAT_KEYS:
            messages = _normalise_chat(row.get(key))
            if messages:
                return "chat", messages, None
        pair = _qa_pair(row) or _summary_pair(row)
        if pair:
            return "chat", pair, None
    if requested == "chat":
        return None
    if requested == "text":
        pair = _qa_pair(row) or _summary_pair(row)
        if pair:
            return "text", _chat_to_text(pair), None
    text = _first_text(row, _TEXT_KEYS)
    if text:
        return "text", text[1], text[0]
    return None


def preview(request: Any) -> dict[str, Any]:
    try:
        stream = _load_streaming(request.repo, request.config, request.split)
        rows: list[dict[str, Any]] = []
        columns: list[str] = []
        seen = 0
        first_keys: list[str] = []
        for row in stream:
            if not first_keys:
                first_keys = list(row.keys())
            seen += 1
            # Do not stream an enormous empty prefix just to fill a preview.
            if seen > max(1000, request.rows * 100):
                break
            detected = _detect(
                row,
                getattr(request, "format", "auto") or "auto",
                getattr(request, "text_field", None),
            )
            if detected is None:
                continue
            kind, value, _ = detected
            if kind == "text":
                columns = ["text"]
                rows.append({"text": str(value)[:1200]})
            else:
                columns = ["messages"]
                rows.append(
                    {
                        "messages": [
                            {"role": message["role"], "content": message["content"][:600]}
                            for message in value
                        ]
                    }
                )
            if len(rows) >= request.rows:
                break
        if not rows:
            raise ValueError(
                "no usable text or chat rows in the preview; "
                f"columns seen: {first_keys or 'none'}; "
                "set Text field/Format if the content column is not auto-detected"
            )
        return {"columns": columns, "rows": rows}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"preview failed: {exc}") from exc


# ------------------------------------------------------------------- download
def ensure_worker() -> None:
    global _WORKER
    with _WORKER_LOCK:
        if _WORKER is not None and _WORKER.is_alive():
            return
        _WORKER = threading.Thread(target=_worker_loop, name="dataset-downloader", daemon=True)
        _WORKER.start()


def _worker_loop() -> None:
    while True:
        job_id = _QUEUE.get()
        try:
            job = _JOBS.get(job_id)
            if job is not None:
                _process(job)
        except Exception as exc:  # noqa: BLE001 - a job failure must not kill the worker
            job = _JOBS.get(job_id)
            if job is not None:
                _cleanup_staging(job)
                if job.get("_cancel"):
                    job.update(
                        state="cancelled", message="cancelled by user", finished_at=config.now_iso()
                    )
                else:
                    job.update(state="failed", message=str(exc), finished_at=config.now_iso())
                _persist(job)
        finally:
            _QUEUE.task_done()


class _ShardWriter:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self.rows = 0
        self.bytes = 0
        self.chars = 0
        self.shards = 0
        self._buffer: list[dict[str, Any]] = []

    def add(self, item: dict[str, Any]) -> None:
        value = item.get("text")
        if value is None:
            value = item.get("messages")
        if value:
            self.chars += len(str(value))
        self._buffer.append(item)
        self.rows += 1
        if len(self._buffer) >= _SHARD_ROWS:
            self.flush()

    def flush(self) -> None:
        if not self._buffer:
            return
        table = pa.Table.from_pylist(self._buffer, schema=_SCHEMA)
        path = self.folder / f"part-{self.shards:05d}.parquet"
        pq.write_table(table, path, compression="zstd")
        self.bytes += path.stat().st_size
        self.shards += 1
        self._buffer = []

    def close(self) -> None:
        self.flush()


def _cancelled(job: dict[str, Any]) -> bool:
    return bool(job.get("_cancel"))


def _mark_cancelled(job: dict[str, Any], rows: int = 0, bytes_done: int = 0) -> None:
    job.update(
        state="cancelled",
        message="cancelled by user",
        rows_done=rows,
        bytes_done=bytes_done,
        finished_at=config.now_iso(),
    )
    _persist(job)


def _cleanup_staging(job: dict[str, Any]) -> None:
    raw = job.pop("_staging", None)
    if raw:
        shutil.rmtree(raw, ignore_errors=True)


def _promote(staging: Path, folder: Path, job_id: str) -> None:
    """Swap a completed download into place without risking the old dataset."""

    backup = folder.parent / f".{folder.name}.old-{job_id}"
    if backup.exists():
        # Never delete the only surviving copy after an interrupted swap.
        if folder.exists():
            shutil.rmtree(backup, ignore_errors=True)
        else:
            backup.rename(folder)
    if folder.exists():
        folder.rename(backup)
    try:
        staging.rename(folder)
    except Exception:
        if not folder.exists() and backup.exists():
            backup.rename(folder)
        raise
    shutil.rmtree(backup, ignore_errors=True)


def _process(job: dict[str, Any]) -> None:
    if _cancelled(job):
        _mark_cancelled(job)
        return
    job.update(
        state="running",
        started_at=job.get("started_at") or config.now_iso(),
        message="preparing download",
    )
    _persist(job)
    repo = job["repo"]
    name = job.get("config")
    split = job["split"]
    rows_target = job.get("rows")
    full = bool(job.get("full"))
    folder = config.dataset_dir(job["dataset_id"])
    manifest_path = folder / "manifest.json"

    existing = config.read_json(manifest_path, {}) or {}
    reusable = False
    if existing.get("complete"):
        if full:
            # A row-capped slice is not a full download.
            reusable = bool(existing.get("full"))
        elif rows_target:
            reusable = int(existing.get("rows") or 0) >= int(rows_target)
        else:
            reusable = True
    if reusable:
        existing_rows = int(existing.get("rows") or 0)
        job.update(
            state="completed",
            message=f"already downloaded ({existing_rows:,} rows)",
            rows_done=existing_rows,
            bytes_done=existing.get("bytes"),
            skipped_rows=existing.get("skipped_rows"),
            detected_format=existing.get("format"),
            text_field=existing.get("text_field"),
            full=existing.get("full", full),
            finished_at=config.now_iso(),
        )
        _persist(job)
        return

    meta = None
    try:
        meta = info(repo)
    except HTTPException:
        meta = None
    estimate = meta.get("download_size") if isinstance(meta, dict) else None
    # A dataset that ships its own validation split uses it for eval (TW-19).
    validation_rows: int | None = None
    if isinstance(meta, dict):
        for cfg in meta.get("configs") or []:
            if (cfg.get("name") or "default") != (name or "default"):
                continue
            for split_info in cfg.get("splits") or []:
                if split_info.get("name") in {"validation", "valid"} and isinstance(
                    split_info.get("rows"), int
                ):
                    validation_rows = int(split_info["rows"])
                    break
    if full and isinstance(meta, dict):
        for cfg in meta.get("configs") or []:
            if (cfg.get("name") or "default") != (name or "default"):
                continue
            for split_info in cfg.get("splits") or []:
                if split_info.get("name") == split and isinstance(split_info.get("rows"), int):
                    job["rows_total"] = split_info["rows"]
                    break
    existing_bytes = (
        sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())
        if folder.is_dir()
        else 0
    )
    needed = int((estimate or 0) * 1.15) + existing_bytes
    # One rule for datasets, checkpoints and exports (TW-27).
    config.check_free_space(
        config.DATA,
        needed if isinstance(estimate, int) and estimate > 0 else 2 * 1024**3,
        what="an atomic replacement of this dataset",
    )

    # Stream into a hidden sibling and only replace the live dataset after a
    # complete manifest. A failed or cancelled re-download keeps the old data.
    staging = folder.parent / f".{folder.name}.download-{job['id']}"
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    job["_staging"] = str(staging)
    job.update(message="connecting to Hugging Face", rows_done=0, bytes_done=0)
    _persist(job)

    iterator = _stream_rows(job, repo, name, split)
    skipped = 0
    first_keys: list[str] = []
    detected = None
    first_value = None
    for row in iterator:
        if _cancelled(job):
            _cleanup_staging(job)
            _mark_cancelled(job)
            return
        if not first_keys:
            first_keys = list(row.keys())
        detected = _detect(row, job.get("format") or "auto", job.get("text_field"))
        if detected is None:
            skipped += 1
            continue
        first_value = detected[1]
        break
    if detected is None and _cancelled(job):
        _cleanup_staging(job)
        _mark_cancelled(job)
        return
    if detected is None:
        raise RuntimeError(
            "no usable text or chat rows in the split; "
            f"columns seen: {first_keys or 'none'} (skipped {skipped:,} blank rows); "
            "set Text field/Format if the content column is not auto-detected"
        )
    kind = detected[0]
    if kind == "text" and not job.get("text_field") and detected[2]:
        # Lock the column chosen on the first usable row so later rows cannot
        # silently switch content fields.
        job["text_field"] = detected[2]
    job["detected_format"] = kind
    job["skipped_rows"] = skipped
    writer = _ShardWriter(staging / "shards")
    if kind == "text":
        writer.add({"text": first_value, "messages": None})
    else:
        writer.add({"text": None, "messages": json.dumps(first_value, ensure_ascii=False)})

    last_write = time.monotonic()
    for row in iterator:
        if _cancelled(job):
            writer.close()
            _cleanup_staging(job)
            _mark_cancelled(job, writer.rows, writer.bytes)
            return
        detected = _detect(row, job.get("format") or "auto", job.get("text_field"))
        if detected is None or detected[0] != kind:
            skipped += 1
            continue
        value = detected[1]
        if kind == "text":
            writer.add({"text": value, "messages": None})
        else:
            writer.add({"text": None, "messages": json.dumps(value, ensure_ascii=False)})
        if rows_target and writer.rows >= rows_target:
            break
        if writer.rows % 500 == 0 or (time.monotonic() - last_write) > 2.0:
            job.update(
                rows_done=writer.rows,
                skipped_rows=skipped,
                bytes_done=writer.bytes,
                message=f"{writer.rows:,} rows · {writer.bytes / 1e9:.2f} GB"
                + (f" · skipped {skipped:,}" if skipped else ""),
            )
            _persist(job)
            last_write = time.monotonic()
    writer.close()
    if _cancelled(job):
        _cleanup_staging(job)
        _mark_cancelled(job, writer.rows, writer.bytes)
        return
    manifest = {
        "id": job["dataset_id"],
        "name": job.get("name") or repo.split("/")[-1],
        "repo": repo,
        "config": name,
        "split": split,
        "rows": writer.rows,
        "skipped_rows": skipped,
        "bytes": writer.bytes,
        "chars": writer.chars,
        # 4.03 characters per token is the measured ratio for this tokenizer on
        # TinyStories. The UI only uses this for an epoch warning; it is never
        # written into a checkpoint or claimed as an exact token count.
        "estimated_tokens": max(1, int(round(writer.chars / 4.03))) if writer.chars else None,
        "shards": writer.shards,
        "format": kind,
        "text_field": job.get("text_field") if kind == "text" else None,
        "license": (meta or {}).get("license") if isinstance(meta, dict) else None,
        "complete": True,
        "full": full,
        "validation_rows": validation_rows,
        "created_at": config.now_iso(),
    }
    config.write_json(staging / "manifest.json", manifest)
    if _cancelled(job):
        _cleanup_staging(job)
        _mark_cancelled(job, writer.rows, writer.bytes)
        return
    _promote(staging, folder, job["id"])
    job.pop("_staging", None)
    job.update(
        state="completed",
        rows_done=writer.rows,
        skipped_rows=skipped,
        bytes_done=writer.bytes,
        message=f"downloaded {writer.rows:,} rows · {writer.bytes / 1e9:.2f} GB"
        + (f" · skipped {skipped:,} blank/unusable" if skipped else ""),
        finished_at=config.now_iso(),
    )
    _persist(job)


def start_download(request: DatasetDownload) -> str:
    ensure_worker()
    job_id = _new_job_id()
    dataset_id = dataset_slug(request.repo, request.config, request.split)
    job = {
        "id": job_id,
        "repo": request.repo,
        "config": request.config,
        "split": request.split,
        "format": request.format,
        "text_field": request.text_field,
        "rows": None if request.full else request.rows,
        "full": bool(request.full),
        "rows_target": None if request.full else request.rows,
        "rows_done": 0,
        "bytes_done": 0,
        "dataset_id": dataset_id,
        "name": request.name or request.repo.split("/")[-1],
        "state": "queued",
        "message": "queued",
        "created_at": config.now_iso(),
    }
    with _JOB_LOCK:
        _JOBS[job_id] = job
    _persist(job)
    try:
        _QUEUE.put_nowait(job_id)
    except queue.Full:
        with _JOB_LOCK:
            _JOBS.pop(job_id, None)
        job.update(
            state="failed",
            message="download queue is full; wait for a job to finish",
            finished_at=config.now_iso(),
        )
        _persist(job)
        raise HTTPException(
            status_code=429,
            detail="download queue is full (8 jobs); wait for one to finish",
        ) from None
    return job_id


def download_all(mode: str, rows: int | None) -> list[str]:
    rows = rows or 100_000
    ids: list[str] = []
    for entry in _FIVE:
        request = DatasetDownload(
            repo=entry["repo"],
            config=entry["config"],
            split=entry["split"],
            rows=None if mode == "full" else rows,
            text_field=entry.get("text_field"),
            format=entry.get("format") or "auto",
            full=mode == "full",
        )
        ids.append(start_download(request))
    return ids


def cleanup_stale_jobs() -> None:
    """Downloads cannot survive a server restart; recover staged folders once."""

    if config.DATASETS.is_dir():
        # Restore a backup before discarding a staged copy: on a crash between
        # the two renames, the live folder is the one that is missing.
        for path in config.DATASETS.glob(".*.old-*"):
            target = config.DATASETS / path.name[1:].rsplit(".old-", 1)[0]
            if target.exists():
                shutil.rmtree(path, ignore_errors=True)
            else:
                try:
                    path.rename(target)
                except OSError:
                    pass
        for path in config.DATASETS.glob(".*.download-*"):
            shutil.rmtree(path, ignore_errors=True)
    if not config.DATA_JOBS.is_dir():
        return
    for path in config.DATA_JOBS.glob("dl-*.json"):
        payload = config.read_json(path, {}) or {}
        if payload.get("state") in {"queued", "starting", "running", "cancelling"}:
            payload.update(
                state="failed",
                message="download interrupted by a server restart",
                finished_at=config.now_iso(),
            )
            config.write_json(path, payload)


def list_jobs(include_stale: bool = False) -> list[dict[str, Any]]:
    """Job records, newest first.

    A finished record older than 24 h is marked ``stale`` and hidden by default:
    the UI used to list week-old failures as if they were live (TW-18).
    """

    merged: dict[str, dict[str, Any]] = {}
    if config.DATA_JOBS.is_dir():
        for path in config.DATA_JOBS.glob("dl-*.json"):
            payload = config.read_json(path, {}) or {}
            if payload.get("id"):
                merged[payload["id"]] = payload
    with _JOB_LOCK:
        for job_id, job in _JOBS.items():
            merged[job_id] = _public(job)
    items = sorted(
        merged.values(), key=lambda item: str(item.get("created_at") or ""), reverse=True
    )
    cutoff = time.time() - 24 * 3600
    for item in items:
        if item.get("state") in {"queued", "starting", "running", "cancelling"}:
            continue
        try:
            created = datetime.fromisoformat(
                str(item.get("created_at") or "").replace("Z", "+00:00")
            ).timestamp()
        except (TypeError, ValueError):
            created = 0.0
        if created and created < cutoff:
            item["stale"] = True
    if not include_stale:
        items = [item for item in items if not item.get("stale")]
    return items[:60]


def _estimate_tokens(folder: Path, rows: int, train_rows: int = 0) -> tuple[int | None, int | None]:
    """Estimate total and training-split tokens from a bounded row sample.

    Exact tokenization belongs in the trainer, which loads the selected model's
    tokenizer. The dashboard only needs an honest epoch count, so it samples rows
    and uses the ~4.03 characters/token ratio measured on TinyStories with this
    tokenizer. The split comes from ``common.splits``: eval is the tail, train is
    the head. Sampling only the train portion matters for small slices, where the
    first stories can be shorter than the rest.
    """

    if rows <= 0:
        return None, None
    chars = 0
    sampled = 0
    train_chars = 0
    train_sampled = 0
    # Include enough rows to cover the eval prefix plus 256 training rows. A
    # 200-row smoke slice is then read exactly, while a large corpus stays
    # bounded to a few thousand rows.
    target = max(256, min(train_rows, 256) + 256) if train_rows else 256
    row_index = 0
    for shard in sorted((folder / "shards").glob("*.parquet")):
        try:
            parquet = pq.ParquetFile(shard)
            for batch in parquet.iter_batches(batch_size=32, columns=["text", "messages"]):
                columns = batch.to_pydict()
                texts = columns.get("text") or []
                messages = columns.get("messages") or []
                for index in range(len(texts)):
                    value = texts[index] if index < len(texts) else None
                    if value is None and index < len(messages):
                        value = messages[index]
                    if value:
                        length = len(str(value))
                        chars += length
                        sampled += 1
                        if train_rows <= 0 or row_index < train_rows:
                            train_chars += length
                            train_sampled += 1
                    row_index += 1
                if sampled >= target:
                    break
        except Exception:  # noqa: BLE001 - one unreadable shard must not hide the dataset
            continue
        if sampled >= target:
            break
    if sampled == 0:
        return None, None
    total = max(1, int(round(rows * (chars / sampled) / 4.03)))
    train = (
        max(1, int(round(max(1, train_rows) * (train_chars / train_sampled) / 4.03)))
        if train_sampled
        else None
    )
    return total, train


def _with_estimates(folder: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Add the row split and token estimate the run form needs."""

    item = dict(manifest)
    rows = int(item.get("rows") or 0)
    if rows <= 0:
        return item
    # One rule, shared with trainer/data.py (TW-19, TW-24).
    eval_rows, train_rows = split_bounds(rows, item.get("validation_rows"))
    sampled_total, sampled_train = _estimate_tokens(folder, rows, train_rows)
    estimated = item.get("estimated_tokens")
    if not isinstance(estimated, int) or estimated <= 0:
        estimated = sampled_total
    if estimated:
        item["estimated_tokens"] = int(estimated)
    item["eval_rows"] = eval_rows
    item["train_rows"] = train_rows
    if estimated:
        proportional = int(round(int(estimated) * train_rows / rows))
        # A small sample can be longer per row than the corpus average. Never
        # report a training split larger than the dataset total.
        train_estimated = sampled_train
        if train_estimated is None or train_estimated > int(estimated):
            train_estimated = proportional
        item["train_tokens"] = max(1, int(train_estimated))
    return item


def installed() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not config.DATASETS.is_dir():
        return items
    for folder in config.DATASETS.iterdir():
        manifest = config.read_json(folder / "manifest.json", {}) or {}
        if manifest.get("complete"):
            items.append(_with_estimates(folder, manifest))
    items.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
    return items


def by_id(dataset_id: str) -> dict[str, Any]:
    folder = config.dataset_dir(dataset_id)
    manifest = config.read_json(folder / "manifest.json", {}) or {}
    if not manifest.get("complete"):
        raise HTTPException(status_code=404, detail="dataset is not downloaded")
    return _with_estimates(folder, manifest)


def cancel(job_id: str) -> dict[str, Any]:
    """Ask a running download to stop before its next row."""

    with _JOB_LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="download job not found")
    if job.get("state") not in {"queued", "starting", "running", "cancelling"}:
        raise HTTPException(status_code=409, detail=f"download is already {job.get('state')}")
    job["_cancel"] = True
    job.update(state="cancelling", message="cancelling at the next row")
    _persist(job)
    return _public(job)


def delete(dataset_id: str) -> None:
    for job in list_jobs():
        if job.get("dataset_id") == dataset_id and job.get("state") in {
            "queued",
            "starting",
            "running",
            "cancelling",
        }:
            raise HTTPException(
                status_code=409, detail="a download for this dataset is still running"
            )
    folder = config.dataset_dir(dataset_id).resolve()
    if not folder.is_relative_to(config.DATASETS.resolve()) or not folder.is_dir():
        raise HTTPException(status_code=404, detail="dataset not found")
    import shutil

    shutil.rmtree(folder)
