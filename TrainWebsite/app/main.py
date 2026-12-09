"""FastAPI entry point for the local Bubba trainer dashboard."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import secrets
import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from trainer import internals as capture_events
from trainer import rag_trace

from . import config, datasets, history, internals, jobs, metrics
from .schemas import (
    DatasetDownload,
    DatasetPreview,
    DownloadAll,
    ExportRequest,
    JSpaceCapture,
    RagTrace,
    RunConfig,
)

LOG = logging.getLogger("trainwebsite.main")

# Metadata calls hit the Hub; the preview and info panels used to fire one per
# keystroke. A small per-client window keeps the API process responsive (TW-12).
_RATE_LOCK = threading.Lock()
_RATE: dict[str, list[float]] = {}
_RATE_WINDOW = 10.0
_RATE_MAX = 20


def _rate_limit(request: Request) -> None:
    client = request.client.host if request.client else "local"
    now = time.monotonic()
    with _RATE_LOCK:
        hits = [stamp for stamp in _RATE.get(client, []) if now - stamp < _RATE_WINDOW]
        if len(hits) >= _RATE_MAX:
            raise HTTPException(status_code=429, detail="too many metadata requests; wait a moment")
        hits.append(now)
        _RATE[client] = hits


@asynccontextmanager
async def lifespan(_: FastAPI):
    config.ensure_dirs()
    jobs.trainer.cleanup_stale()
    jobs.exporter.cleanup_stale()
    jobs.internals.cleanup_stale()
    datasets.cleanup_stale_jobs()
    datasets.ensure_worker()
    yield


app = FastAPI(title="TrainWebsite", version=config.VERSION, lifespan=lifespan)


def _error_body(message: str, kind: str, code: str) -> dict[str, Any]:
    """The same envelope the inference server uses (T-10).

    ``detail`` stays as an alias because the dashboard already reads it.
    """

    return {"error": {"message": message, "type": kind, "code": code}, "detail": message}


@app.exception_handler(HTTPException)
async def _http_error(_: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content=_error_body(str(exc.detail), "invalid_request_error", f"http_{exc.status_code}"),
    )


@app.exception_handler(RequestValidationError)
async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content=_error_body("request body is invalid", "invalid_request_error", "validation_error"),
    )


# --------------------------------------------------------------------- system
@app.get("/api/health")
def health() -> dict[str, Any]:
    gpu = metrics.gpu_stats()
    return {
        "ok": True,
        "version": config.VERSION,
        "cuda": gpu is not None,
        "gpu": gpu.get("name") if gpu else None,
        "active_run": jobs.trainer.active(),
    }


@app.get("/api/models")
def models() -> dict[str, Any]:
    items = config.model_registry()
    usage = metrics.model_usage()
    empty = {"tokens": 0, "steps": 0, "runs": 0, "last_trained_at": None}
    for item in items:
        item["usage"] = usage.get(item.get("id")) or usage.get(item.get("folder")) or dict(empty)
    return {"items": items}


@app.get("/api/gpu")
def gpu() -> dict[str, Any]:
    return metrics.gpu_stats() or {}


# ---------------------------------------------------------------------- doctor
@app.get("/api/doctor")
def doctor_state() -> dict[str, Any]:
    if jobs.doctor.running():
        return {"available": False, "running": True}
    payload = config.read_json(config.DOCTOR_PATH, None)
    if not isinstance(payload, dict):
        return {"available": False, "running": False}
    payload = dict(payload)
    payload["available"] = True
    payload["running"] = False
    return payload


@app.post("/api/doctor")
def run_doctor(request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    active = jobs.trainer.active()
    if active:
        raise HTTPException(
            status_code=409,
            detail=f"run {active} is using the GPU; stop it before running the doctor",
        )
    jobs.doctor.start()
    return {"started": True}


# ------------------------------------------------------------------------ runs
@app.get("/api/runs")
def list_runs() -> dict[str, Any]:
    return {"items": metrics.list_runs()}


@app.post("/api/runs")
def create_run(body: RunConfig, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    model_path, model = config.resolve_model(body.model)
    dataset = datasets.by_id(body.dataset_id)
    payload = body.model_dump()
    payload.update(
        {
            "model_path": str(model_path),
            "model_folder": model_path.name,
            "model_label": model.get("label"),
            "model_hash": model.get("hash"),
            "dataset_path": str(config.dataset_dir(body.dataset_id) / "shards"),
            "dataset_repo": dataset.get("repo"),
            "dataset_rows": dataset.get("rows"),
            "dataset_format": dataset.get("format"),
            # The dashboard and trainer use these only for an honest epoch
            # warning. They are estimates, not a replacement for tokens_seen.
            "dataset_estimated_tokens": dataset.get("estimated_tokens"),
            "dataset_train_tokens": dataset.get("train_tokens"),
            "dataset_train_rows": dataset.get("train_rows"),
            "dataset_eval_rows": dataset.get("eval_rows"),
            "model_untrained": bool(model.get("untrained")),
            "name": body.name.strip()
            or f"{model.get('label') or model_path.name} · {dataset.get('repo') or body.dataset_id}",
        }
    )
    run_id = jobs.trainer.start(payload)
    return {"id": run_id, "status": metrics.read_status(run_id)}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    folder = config.run_dir(run_id)
    if not (folder / "config.json").is_file():
        raise HTTPException(status_code=404, detail="run not found")
    cfg = metrics.read_config(run_id)
    usage = metrics.model_usage()
    model_key = str(cfg.get("model") or cfg.get("model_folder") or "").strip()
    model_usage = usage.get(model_key) or usage.get(str(cfg.get("model_folder") or "").strip())
    return {
        "config": cfg,
        "status": metrics.read_status(run_id),
        "summary": metrics.summary(run_id),
        "checkpoints": metrics.checkpoints(run_id),
        "usage": metrics.run_usage(run_id),
        "model_usage": model_usage or {"tokens": 0, "steps": 0, "runs": 0, "last_trained_at": None},
    }


@app.post("/api/runs/{run_id}/stop")
def stop_run(run_id: str, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    jobs.trainer.stop(run_id)
    return {"ok": True, "state": metrics.read_status(run_id).get("state")}


@app.get("/api/runs/{run_id}/metrics")
def run_metrics(
    run_id: str,
    since: int = Query(default=0, ge=0),
    offset: int = Query(default=0, ge=0),
    tail: bool = True,
) -> dict[str, Any]:
    """Metrics records. ``tail=false`` pages from ``offset`` (TW-33)."""

    folder = config.run_dir(run_id)
    if not (folder / "config.json").is_file():
        raise HTTPException(status_code=404, detail="run not found")
    # TW-11: the size before the read is the byte offset the stream should use,
    # so no record written after this response is lost.
    stream_offset = metrics.file_size(run_id, "metrics.jsonl")
    return {
        "items": metrics.read_metrics(run_id, since, offset=offset, tail=tail),
        "offset": stream_offset,
    }


@app.get("/api/runs/{run_id}/log")
def run_log(
    run_id: str,
    offset: int = Query(default=0, ge=0),
    tail: bool = Query(default=False),
) -> dict[str, Any]:
    folder = config.run_dir(run_id)
    if not (folder / "config.json").is_file():
        raise HTTPException(status_code=404, detail="run not found")
    text, new_offset = metrics.read_log(run_id, offset, tail=tail)
    return {"text": text, "offset": new_offset}


@app.get("/api/runs/{run_id}/checkpoints")
def run_checkpoints(run_id: str) -> dict[str, Any]:
    folder = config.run_dir(run_id)
    if not (folder / "config.json").is_file():
        raise HTTPException(status_code=404, detail="run not found")
    return {"items": metrics.checkpoints(run_id)}


def event_offsets(
    run_id: str, metrics_offset: int | None, log_offset: int | None
) -> tuple[int, int]:
    """Where the live stream starts (TW-11).

    A caller that already has history passes the byte offsets it holds, so the
    bytes written between that read and the stream opening are not lost. With
    no offset, the stream starts at the current end (the old behaviour).
    """

    start_metrics = (
        metrics.file_size(run_id, "metrics.jsonl")
        if metrics_offset is None
        else max(0, int(metrics_offset))
    )
    start_log = (
        metrics.file_size(run_id, "train.log") if log_offset is None else max(0, int(log_offset))
    )
    return start_metrics, start_log


@app.get("/api/runs/{run_id}/events")
async def run_events(
    run_id: str,
    request: Request,
    metrics_offset: int | None = Query(default=None, ge=0),
    log_offset: int | None = Query(default=None, ge=0),
) -> StreamingResponse:
    if not (config.run_dir(run_id) / "config.json").is_file():
        raise HTTPException(status_code=404, detail="run not found")

    async def stream():
        # TW-11: start where the page already is when it says so; otherwise start
        # at the current end so a long run is not replayed on every reconnect.
        metrics_cursor, log_cursor = event_offsets(run_id, metrics_offset, log_offset)
        last_status: str | None = None
        ticks = 0
        yield "retry: 3000\n\n"
        while True:
            if await request.is_disconnected():
                break
            try:
                items, metrics_cursor = metrics.read_metrics_since(run_id, metrics_cursor)
                for item in items:
                    yield config.sse("metrics", item)
                text, log_cursor = metrics.read_log(run_id, log_cursor)
                if text:
                    yield config.sse("log", {"text": text, "offset": log_cursor})
                status = metrics.read_status(run_id)
                serialised = json.dumps(status, sort_keys=True, default=str)
                if serialised != last_status:
                    last_status = serialised
                    yield config.sse("status", status)
                if ticks % 2 == 0:
                    gpu_payload = metrics.gpu_stats()
                    if gpu_payload:
                        yield config.sse("gpu", gpu_payload)
            except Exception:  # noqa: BLE001 - keep the stream alive
                # Log the real fault, send a fixed message with a reference, and
                # back off so a broken run cannot spin the loop (T-11).
                ref = secrets.token_hex(4)
                LOG.exception("event stream failed (ref %s)", ref)
                yield config.sse("error", {"message": f"stream error (ref {ref})"})
                await asyncio.sleep(min(10.0, 1.2 * (2 ** min(ticks, 3))))
            ticks += 1
            yield ": ping\n\n"
            await asyncio.sleep(1.2)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/runs/{run_id}/export")
def export_state(run_id: str) -> dict[str, Any]:
    folder = config.run_dir(run_id)
    if not (folder / "config.json").is_file():
        raise HTTPException(status_code=404, detail="run not found")
    return metrics.export_state(run_id)


@app.get("/api/exports/{run_id}/serve-command")
def export_serve_command(run_id: str) -> dict[str, Any]:
    """The exact command that serves this run's merged export (TW-25, TW-28).

    Declared before the file route so ``serve-command`` is not read as a file
    name. Nothing is started: the console prints the command and the user runs it.
    """

    config.run_dir(run_id)  # validates the id
    base = (config.OUT_EXPORTS / run_id).resolve()
    folder = (base / "merged").resolve()
    if not folder.is_relative_to(base) or not (folder / "config.json").is_file():
        raise HTTPException(status_code=404, detail="no merged export for this run")
    return {
        "path": str(folder),
        "command": config.serve_command(folder),
        "verified": (folder / "manifest.json").is_file(),
    }


@app.get("/api/exports/{run_id}/{file_path:path}")
def export_file(run_id: str, file_path: str) -> FileResponse:
    config.run_dir(run_id)  # validates the id
    base = (config.OUT_EXPORTS / run_id).resolve()
    target = (base / file_path).resolve()
    if not target.is_relative_to(base) or not target.is_file():
        raise HTTPException(status_code=404, detail="export file not found")
    return FileResponse(target, filename=target.name)


@app.post("/api/runs/{run_id}/export")
def start_export(run_id: str, body: ExportRequest, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    active = jobs.trainer.active()
    if active:
        raise HTTPException(
            status_code=409,
            detail=f"run {active} is still active; stop it before exporting",
        )
    jobs.exporter.start(run_id, body.kind, body.quant, body.checkpoint, body.overwrite)
    return {"job_id": f"{run_id}:{body.kind}"}


# -------------------------------------------------------------------- datasets
@app.get("/api/datasets")
def dataset_list() -> dict[str, Any]:
    return {"items": datasets.installed()}


@app.get("/api/datasets/search")
def dataset_search(q: str = "", limit: int = Query(default=20, ge=1, le=50)) -> dict[str, Any]:
    return {"items": datasets.search(q, limit)}


@app.get("/api/datasets/info")
def dataset_info(repo: str, request: Request) -> dict[str, Any]:
    _rate_limit(request)
    return datasets.info(repo)


@app.post("/api/datasets/preview")
def dataset_preview(body: DatasetPreview, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    _rate_limit(request)
    return datasets.preview(body)


@app.post("/api/datasets/download")
def dataset_download(body: DatasetDownload, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    active = jobs.trainer.dataset_in_use(datasets.dataset_slug(body.repo, body.config, body.split))
    if active:
        raise HTTPException(
            status_code=409,
            detail=f"run {active} is training on this dataset; stop it before replacing the data",
        )
    job_id = datasets.start_download(body)
    return {"job_id": job_id}


@app.get("/api/datasets/jobs")
def dataset_jobs(include_stale: bool = False) -> dict[str, Any]:
    return {"items": datasets.list_jobs(include_stale=include_stale)}


@app.post("/api/datasets/jobs/{job_id}/cancel")
def dataset_cancel(job_id: str, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    return datasets.cancel(job_id)


@app.post("/api/datasets/download-all")
def dataset_download_all(body: DownloadAll, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    active = jobs.trainer.active()
    if active:
        in_use = metrics.read_config(active).get("dataset_id")
        planned = {
            datasets.dataset_slug(entry["repo"], entry.get("config"), entry["split"])
            for entry in config.FIVE_DATASETS
        }
        if in_use in planned:
            raise HTTPException(
                status_code=409,
                detail=f"run {active} is training on one of these datasets; stop it before replacing the data",
            )
    ids = datasets.download_all(body.mode, body.rows)
    return {"jobs": ids}


@app.delete("/api/datasets/{dataset_id}")
def dataset_delete(dataset_id: str, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    # Check every non-terminal run's LOCK, not only the one this server started:
    # a trainer launched before the check still holds the shard paths (TW-13).
    active = jobs.trainer.dataset_in_use(dataset_id)
    if active:
        raise HTTPException(
            status_code=409,
            detail=f"run {active} is training on this dataset; stop it before deleting the data",
        )
    datasets.delete(dataset_id)
    return {"ok": True}


# ------------------------------------------------------------------- internals
# Phase 0/1 of TrainWebsiteExpansion.md: read-only views over a snapshot of the
# memory store. Nothing here opens store/ and nothing here touches the GPU.
_AS_OF = re.compile(r"^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2})?)?(Z|[+-]\d{2}:?\d{2})?$")


def _internals_failure(exc: Exception) -> HTTPException:
    return HTTPException(status_code=503, detail=f"memory snapshot unavailable: {exc}")


def _internal_read(call: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Run a read against the snapshot and turn a failure into one envelope."""

    try:
        return call()
    except (FileNotFoundError, OSError, sqlite3.Error) as exc:
        LOG.warning("internals read failed: %s", exc)
        raise _internals_failure(exc) from exc


@app.get("/api/internals/status")
def internals_status() -> dict[str, Any]:
    payload = internals.status()
    payload["trainer"] = {"active": jobs.trainer.active()}
    # The manager knows whether a capture can run now, and why not when it cannot.
    payload["views"]["jspace"] = jobs.internals.availability()
    # A trace only reads a copy of the store, so this view is available whenever
    # the store is; the payload adds its size and the kept-trace count.
    payload["views"]["rag"] = rag_trace.availability()
    if not payload["store"]["present"]:
        raise HTTPException(
            status_code=503, detail=str(payload.get("error") or "memory store not found")
        )
    return payload


@app.post("/api/internals/snapshot")
def internals_snapshot(request: Request) -> dict[str, Any]:
    """Copy the store again. The only write is the throwaway copy."""

    config.require_mutation(request)
    try:
        return internals.refresh()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (OSError, sqlite3.Error) as exc:
        raise _internals_failure(exc) from exc


@app.get("/api/internals/graph")
def internals_graph(
    types: str = "",
    as_of: str | None = None,
    limit: int = Query(default=500, ge=1, le=2000),
    expired: bool = True,
) -> dict[str, Any]:
    wanted = [item for item in re.split(r"[,\s]+", types.strip()) if item]
    stamp = (as_of or "").strip() or None
    if stamp is not None and not _AS_OF.fullmatch(stamp):
        raise HTTPException(
            status_code=400,
            detail="as_of must be an ISO-8601 date or timestamp, e.g. 2026-12-08",
        )
    return _internal_read(
        lambda: internals.graph(types=wanted, as_of=stamp, limit=limit, include_expired=expired)
    )


@app.get("/api/internals/graph/node/{node_id}")
def internals_node(node_id: str) -> dict[str, Any]:
    try:
        return internals.node_detail(node_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="unknown node") from exc
    except (FileNotFoundError, OSError, sqlite3.Error) as exc:
        raise _internals_failure(exc) from exc


@app.get("/api/internals/contradictions")
def internals_contradictions(
    status: str = "disputed",
    limit: int = Query(default=200, ge=1, le=1000),
) -> dict[str, Any]:
    label = (status or "").strip() or "all"
    return _internal_read(lambda: internals.contradictions(label, limit))


# ------------------------------------------------------- internals: J-Space
# Phase 3/4 of TrainWebsiteExpansion.md. The job manager starts one short
# subprocess that owns the model; this process never loads a model itself.
@app.post("/api/internals/jspace/capture", status_code=202)
def internals_jspace_capture(body: JSpaceCapture, request: Request) -> dict[str, Any]:
    """Start one capture. 409 while a run or another capture holds the GPU."""

    config.require_mutation(request)
    job_id = jobs.internals.start(body.model_dump())
    return {"job_id": job_id}


@app.get("/api/internals/jspace/jobs")
def internals_jspace_jobs() -> dict[str, Any]:
    return {"items": jobs.internals.jobs()}


@app.get("/api/internals/jspace/jobs/{job_id}")
def internals_jspace_job(job_id: str) -> dict[str, Any]:
    return jobs.internals.job(job_id)


@app.post("/api/internals/jspace/jobs/{job_id}/cancel")
def internals_jspace_cancel(job_id: str, request: Request) -> dict[str, Any]:
    """Stop one capture now and remove its folder. A finished one is left alone."""

    config.require_mutation(request)
    return jobs.internals.stop(job_id)


@app.get("/api/internals/jspace/jobs/{job_id}/export")
def internals_jspace_export(job_id: str) -> FileResponse:
    """Download a finished capture's ``result.json`` under a clear name."""

    path, name = jobs.internals.export_path(job_id)
    return FileResponse(path, media_type="application/json", filename=name)


@app.get("/api/internals/jspace/jobs/{job_id}/events")
async def internals_jspace_events(
    job_id: str,
    request: Request,
    offset: int = Query(default=0, ge=0),
) -> StreamingResponse:
    """Replay a capture's events, then follow it until ``done`` or ``error``.

    ``offset`` is a byte offset into ``events.jsonl``; the default 0 replays the
    whole capture, so a reload after ``done`` still shows every layer.
    """

    # Validate before the stream opens: an unknown id must be a 404, not an
    # endless error stream. ``job()`` raises it.
    jobs.internals.job(job_id)
    path = jobs.internals.events_path(job_id)

    async def stream():
        cursor = offset
        ticks = 0
        idle = 0
        yield "retry: 3000\n\n"
        while True:
            if await request.is_disconnected():
                break
            try:
                items, cursor = capture_events.read_events(path, cursor)
                finished = False
                for item in items:
                    yield config.sse(str(item.get("event") or "message"), item)
                    if item.get("event") in {"done", "error"}:
                        finished = True
                if finished:
                    break
                idle = 0 if items else idle + 1
                # A capture killed before it wrote its last event must not leave
                # the page waiting forever.
                if idle >= 5 and not jobs.internals.running():
                    try:
                        record = jobs.internals.job(job_id)
                    except HTTPException:
                        # A stopped capture has no folder left, by design.
                        yield config.sse(
                            "error",
                            {
                                "message": (
                                    "the capture was stopped and its folder was removed; "
                                    "nothing is left to read."
                                )
                            },
                        )
                        break
                    state = str(record.get("state") or "unknown")
                    if state in {"completed", "finished", "failed", "stopped"}:
                        yield config.sse(
                            "error",
                            {
                                "message": (
                                    "the capture ended without a result; "
                                    f"state={state}. See data/internals/jobs for the log."
                                )
                            },
                        )
                        break
            except Exception:  # noqa: BLE001 - keep the stream alive
                ref = secrets.token_hex(4)
                LOG.exception("capture stream failed (ref %s)", ref)
                yield config.sse("error", {"message": f"stream error (ref {ref})"})
                await asyncio.sleep(1.2)
            ticks += 1
            if ticks % 4 == 0:
                yield ": ping\n\n"
            await asyncio.sleep(0.4)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ------------------------------------------------------- internals: Graph RAG
# Phase 2 of TrainWebsiteExpansion.md. The trace runs the production retrieval
# path against a throwaway copy of the store, so it writes nothing to store/ and
# can run while a training run holds the GPU: it never touches the model.
@app.post("/api/internals/rag/trace")
def internals_rag_trace(body: RagTrace, request: Request) -> dict[str, Any]:
    """Trace one query: seeds, two hops, the pack and the prompt block."""

    config.require_mutation(request)
    try:
        return rag_trace.trace(
            body.query,
            budget=body.budget,
            max_tokens=body.max_tokens,
            reason=body.reason,
            limit=body.limit,
        )
    except rag_trace.TraceCancelled as exc:
        raise HTTPException(status_code=409, detail="the trace was cancelled") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        # Vector rows that point past the end of a missing shard make the
        # retriever raise; that is a store problem, not a bad request.
        raise HTTPException(
            status_code=503, detail=f"the trace could not read the store copy: {exc}"
        ) from exc
    except (OSError, sqlite3.Error) as exc:
        raise _internals_failure(exc) from exc


@app.get("/api/internals/rag/latest")
def internals_rag_latest() -> dict[str, Any]:
    """The newest trace record on disk, so a reload keeps the view."""

    return {"trace": rag_trace.last_trace()}


@app.post("/api/internals/rag/cancel")
def internals_rag_cancel(request: Request) -> dict[str, Any]:
    """Ask the running trace to stop. False when none was running."""

    config.require_mutation(request)
    return {"cancelled": rag_trace.request_cancel()}


@app.get("/api/internals/rag/trace/{trace_id}")
def internals_rag_trace_one(trace_id: str) -> dict[str, Any]:
    """One trace, from the in-memory history first, then from disk."""

    entry = history.get("trace", trace_id)
    payload = entry.get("payload") if entry else None
    if not isinstance(payload, dict):
        try:
            payload = rag_trace.load_trace(trace_id)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail="unknown trace") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=404, detail="this trace is no longer on disk")
    return {"trace": payload}


@app.get("/api/internals/rag/trace/{trace_id}/export")
def internals_rag_export(trace_id: str) -> Response:
    """Download one trace's JSON under a name that names the question."""

    try:
        path = rag_trace.trace_path(trace_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="unknown trace") from exc
    payload = rag_trace.load_trace(trace_id)
    if not isinstance(payload, dict):
        # The JSON ring keeps ten files; a trace opened from history can be
        # older than its file, and its payload is still in memory.
        entry = history.get("trace", trace_id)
        payload = entry.get("payload") if entry else None
    if not isinstance(payload, dict):
        raise HTTPException(status_code=404, detail="this trace is no longer on disk")
    name = rag_trace.export_name(payload)
    if path.is_file():
        return FileResponse(path, media_type="application/json", filename=name)
    return JSONResponse(
        payload,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


@app.get("/api/internals/history")
def internals_history() -> dict[str, Any]:
    """The last 20 captures and traces, newest first. Lost on restart."""

    return history.snapshot()


# ---------------------------------------------------------------------- static
if config.WEB.is_dir():
    app.mount("/", StaticFiles(directory=str(config.WEB), html=True), name="web")
else:

    @app.get("/", response_class=HTMLResponse)
    def placeholder() -> str:
        return (
            "<!doctype html><meta charset='utf-8'><title>TrainWebsite</title>"
            "<body style='background:#0b0d10;color:#e8edf3;font:16px system-ui;padding:48px'>"
            "<h1>TrainWebsite API is running</h1>"
            "<p>The dashboard files are missing from <code>TrainWebsite/web</code>.</p>"
            "</body>"
        )
