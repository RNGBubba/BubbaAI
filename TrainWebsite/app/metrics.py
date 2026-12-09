"""Read-only views over run artifacts plus GPU telemetry."""

from __future__ import annotations

import json
import logging
import math
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from . import config

LOG = logging.getLogger("trainwebsite.metrics")

_GPU_LOCK = threading.Lock()
_GPU_CACHE: tuple[float, dict[str, Any] | None] = (0.0, None)


def read_status(run_id: str) -> dict[str, Any]:
    folder = config.run_dir(run_id)
    status = config.read_json(folder / "status.json", {}) or {}
    status.setdefault("state", "unknown")
    status.setdefault("message", "")
    return status


def read_config(run_id: str) -> dict[str, Any]:
    return config.read_json(config.run_dir(run_id) / "config.json", {}) or {}


METRIC_TYPES = {"status", "step", "eval"}


def _parse_line(line: str) -> dict[str, Any] | None:
    """Parse one metrics line and drop a malformed record (T-26)."""

    line = line.strip()
    if not line:
        return None
    try:
        value = json.loads(line)
    except json.JSONDecodeError:
        LOG.warning("skipping a metrics line that is not JSON")
        return None
    if not isinstance(value, dict):
        LOG.warning("skipping a metrics line that is not an object")
        return None
    kind = value.get("type")
    if kind not in METRIC_TYPES:
        LOG.warning("skipping a metrics record with unknown type %r", kind)
        return None
    step = value.get("step")
    if step is not None and (not isinstance(step, (int, float)) or isinstance(step, bool)):
        LOG.warning("skipping a metrics record with a non-numeric step")
        return None
    if kind in {"step", "eval"} and step is None:
        LOG.warning("skipping a %s record without a step", kind)
        return None
    return value


def _relative(path: Path) -> str:
    """A repo-relative path when possible, else the absolute one.

    ``export_state`` used to raise when the export folder lived outside the
    project (a moved data volume, or a test temp dir).
    """

    try:
        return str(path.relative_to(config.ROOT)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def file_size(run_id: str, name: str) -> int:
    try:
        return (config.run_dir(run_id) / name).stat().st_size
    except OSError:
        return 0


def read_metrics(
    run_id: str,
    since_step: int = 0,
    limit: int = 5000,
    offset: int = 0,
    tail: bool = True,
) -> list[dict[str, Any]]:
    """Read metrics records.

    ``offset`` is a byte offset into ``metrics.jsonl`` and ``tail`` keeps the
    newest ``limit`` records (the default, so the chart is unchanged). With
    ``tail=false`` the read starts at ``offset`` and returns the first ``limit``
    records, so a caller can page from the start instead of silently getting a
    capped tail (TW-33).
    """

    path = config.run_dir(run_id) / "metrics.jsonl"
    if not path.is_file():
        return []
    try:
        size = path.stat().st_size
    except OSError:
        return []
    if tail:
        offset = max(0, size - 1_000_000)
    if offset < 0 or offset > size:
        offset = 0
    try:
        with path.open("rb") as handle:
            handle.seek(offset)
            data = handle.read(4_000_000)
    except OSError:
        return []
    items: list[dict[str, Any]] = []
    for line in data.decode("utf-8", "replace").splitlines():
        item = _parse_line(line)
        if item is None:
            continue
        step = item.get("step")
        if isinstance(step, (int, float)) and step <= since_step:
            continue
        items.append(item)
    return items[-limit:] if tail else items[:limit]


def read_metrics_since(run_id: str, byte_offset: int) -> tuple[list[dict[str, Any]], int]:
    """Read complete JSONL records after a byte offset; safe for SSE polling."""

    path = config.run_dir(run_id) / "metrics.jsonl"
    try:
        size = path.stat().st_size
    except OSError:
        return [], 0
    if byte_offset < 0 or byte_offset > size:
        byte_offset = 0
    try:
        with path.open("rb") as handle:
            handle.seek(byte_offset)
            data = handle.read(1_000_000)
    except OSError:
        return [], byte_offset
    end = data.rfind(b"\n")
    if end < 0:
        return [], byte_offset
    chunk = data[: end + 1]
    items = [
        item
        for item in (_parse_line(line) for line in chunk.decode("utf-8", "replace").splitlines())
        if item is not None
    ]
    return items, byte_offset + len(chunk)


def read_log(run_id: str, offset: int = 0, tail: bool = False) -> tuple[str, int]:
    return config.tail_text(config.run_dir(run_id) / "train.log", offset, tail=tail)


def _checkpoint_tokens(run_id: str, max_step: int | None = None) -> tuple[int, int | None]:
    """Return the latest usable checkpoint step and its cumulative tokens_seen.

    When a run was resumed from an earlier checkpoint, a newer checkpoint may
    still exist from the previous attempt. ``max_step`` keeps the baseline at
    or below the current status step so those future steps are not counted yet.
    """

    folder = config.run_dir(run_id) / "checkpoints"
    if not folder.is_dir():
        return 0, None
    step = 0
    tokens: int | None = None
    for child in folder.iterdir():
        if not child.is_dir():
            continue
        state = config.read_json(child / "state.json", {}) or {}
        value_step = state.get("step")
        value_tokens = state.get("tokens_seen")
        if (
            isinstance(value_step, (int, float))
            and not isinstance(value_step, bool)
            and isinstance(value_tokens, (int, float))
            and not isinstance(value_tokens, bool)
            and (max_step is None or int(value_step) <= max_step)
            and int(value_step) >= step
        ):
            step = int(value_step)
            tokens = int(value_tokens)
    return step, tokens


def run_usage(run_id: str) -> dict[str, Any]:
    """Cumulative tokens used by one run, without double-counting a resume.

    A checkpoint's state.json stores the trainer's cumulative ``tokens_seen``.
    Steps after the latest checkpoint are read from metrics.jsonl. This handles
    active runs and runs that stopped between checkpoints; a resumed run keeps
    the checkpoint baseline instead of summing the old metrics twice.
    """

    cfg = read_config(run_id)
    status = read_status(run_id)
    step_tokens: dict[int, int] = {}
    path = config.run_dir(run_id) / "metrics.jsonl"
    if path.is_file():
        try:
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    item = _parse_line(line)
                    if item is None or item.get("type") != "step":
                        continue
                    step = item.get("step")
                    tokens = item.get("tokens")
                    if (
                        isinstance(step, (int, float))
                        and not isinstance(step, bool)
                        and isinstance(tokens, (int, float))
                        and not isinstance(tokens, bool)
                    ):
                        step_tokens[int(step)] = int(tokens)
        except OSError:
            pass

    status_step = status.get("step")
    # The status step is the live/final position. Metrics can contain older,
    # higher step numbers after a resume, so only fall back to them when the
    # status has no positive step.
    highest = (
        int(status_step)
        if isinstance(status_step, (int, float))
        and not isinstance(status_step, bool)
        and status_step > 0
        else max(step_tokens, default=0)
    )
    checkpoint_step, checkpoint_tokens = _checkpoint_tokens(
        run_id, highest if isinstance(status_step, (int, float)) and status_step > 0 else None
    )
    highest = max(highest, checkpoint_step)

    if checkpoint_tokens is None:
        total = sum(tokens for step, tokens in step_tokens.items() if step <= highest)
    else:
        total = checkpoint_tokens
        default = (
            max(1, int(cfg.get("batch_size") or 1))
            * max(1, int(cfg.get("grad_accum") or 1))
            * max(1, int(cfg.get("seq_len") or 4096))
        )
        for step in range(checkpoint_step + 1, highest + 1):
            total += step_tokens.get(step, default)

    last = status.get("finished_at") or status.get("updated_at") or cfg.get("created_at")
    return {"tokens": max(0, total), "steps": highest, "last_trained_at": last}


def model_usage() -> dict[str, dict[str, Any]]:
    """Aggregate training usage by model id and export folder name."""

    usage: dict[str, dict[str, Any]] = {}
    if not config.RUNS.is_dir():
        return usage
    for folder in sorted(config.RUNS.iterdir()):
        cfg = config.read_json(folder / "config.json", {}) or {}
        if not cfg:
            continue
        record = run_usage(folder.name)
        key = str(cfg.get("model") or cfg.get("model_folder") or "").strip()
        if not key:
            continue
        alias = str(cfg.get("model_folder") or "").strip()
        entry = usage.get(key)
        if entry is None and alias:
            entry = usage.get(alias)
        if entry is None:
            entry = {"tokens": 0, "steps": 0, "runs": 0, "last_trained_at": None}
            usage[key] = entry
        usage[key] = entry
        entry["tokens"] += int(record["tokens"])
        entry["steps"] += int(record["steps"])
        if record["tokens"] > 0:
            entry["runs"] += 1
            last = record.get("last_trained_at")
            if isinstance(last, str) and (
                entry["last_trained_at"] is None or last > entry["last_trained_at"]
            ):
                entry["last_trained_at"] = last
        if alias and alias != key:
            usage[alias] = entry
    return usage


def _latest(
    run_id: str,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, int, float | None, int | None]:
    last_step: dict[str, Any] | None = None
    last_eval: dict[str, Any] | None = None
    highest = 0
    best_eval: float | None = None
    best_step: int | None = None
    path = config.run_dir(run_id) / "metrics.jsonl"
    if not path.is_file():
        return None, None, 0, None, None
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                item = _parse_line(line)
                if item is None:
                    continue
                step = item.get("step")
                if isinstance(step, (int, float)):
                    highest = max(highest, int(step))
                if item.get("type") == "eval":
                    last_eval = item
                    loss = item.get("eval_loss")
                    if isinstance(loss, (int, float)) and (best_eval is None or loss < best_eval):
                        best_eval = float(loss)
                        best_step = int(step) if isinstance(step, (int, float)) else None
                elif item.get("type") == "step":
                    last_step = item
    except OSError:
        pass
    return last_step, last_eval, highest, best_eval, best_step


def summary(run_id: str) -> dict[str, Any]:
    cfg = read_config(run_id)
    status = read_status(run_id)
    last_step, last_eval, highest, metric_best_eval, metric_best_step = _latest(run_id)
    loss = None
    token_acc = None
    tok_s = None
    elapsed = None
    eta = None
    vram = None
    if last_step:
        loss = last_step.get("loss", last_step.get("loss_avg"))
        token_acc = last_step.get("token_acc")
        tok_s = last_step.get("tok_s")
        elapsed = last_step.get("elapsed")
        eta = last_step.get("eta")
        vram = last_step.get("vram_alloc_gb")
    if last_eval:
        token_acc = last_eval.get("token_acc", token_acc)
    eval_loss = last_eval.get("eval_loss") if last_eval else None
    best_eval = status.get("best_eval", metric_best_eval)
    best_step = status.get("best_step", metric_best_step)
    if not isinstance(best_eval, (int, float)):
        best_eval = metric_best_eval
    if not isinstance(best_step, (int, float)):
        best_step = metric_best_step
    ppl = last_eval.get("ppl") if last_eval else None
    if ppl is None and isinstance(loss, (int, float)) and loss < 50:
        try:
            ppl = math.exp(float(loss))
        except OverflowError:
            ppl = None
    state = str(status.get("state") or "unknown")
    error = status.get("error")
    if not error and state == "failed":
        error = status.get("message") or "training failed"
    return {
        "id": run_id,
        "name": cfg.get("name") or run_id,
        "state": state,
        "model": cfg.get("model_label") or cfg.get("model"),
        "model_id": cfg.get("model"),
        "dataset_id": cfg.get("dataset_id"),
        "step": highest,
        "max_steps": cfg.get("max_steps"),
        "loss": loss,
        "eval_loss": eval_loss,
        "best_eval": round(float(best_eval), 5) if isinstance(best_eval, (int, float)) else None,
        "best_step": int(best_step) if isinstance(best_step, (int, float)) else None,
        "token_acc": token_acc,
        "ppl": ppl,
        "tok_s": tok_s,
        "elapsed": elapsed,
        "eta": eta,
        "vram_gb": vram,
        "created_at": cfg.get("created_at") or status.get("created_at"),
        "started_at": status.get("started_at"),
        "finished_at": status.get("finished_at"),
        "error": error,
    }


def list_runs() -> list[dict[str, Any]]:
    if not config.RUNS.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for folder in config.RUNS.iterdir():
        if not folder.is_dir() or not (folder / "config.json").is_file():
            continue
        try:
            items.append(summary(folder.name))
        except Exception:  # noqa: BLE001 - one broken run must not hide the others
            continue
    items.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
    return items


def checkpoints(run_id: str) -> list[dict[str, Any]]:
    folder = config.run_dir(run_id) / "checkpoints"
    if not folder.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for child in folder.iterdir():
        if not child.is_dir():
            continue
        match = re.search(r"(\d+)", child.name)
        if not match:
            continue
        adapter = child / "adapter.safetensors"
        state = config.read_json(child / "state.json", {}) or {}
        items.append(
            {
                "step": int(state.get("step") or match.group(1)),
                "name": child.name,
                "path": _relative(child),
                "adapter": _relative(adapter) if adapter.is_file() else None,
                "size": adapter.stat().st_size if adapter.is_file() else 0,
            }
        )
    items.sort(key=lambda item: item["step"])
    return items


def gpu_stats() -> dict[str, Any] | None:
    global _GPU_CACHE
    with _GPU_LOCK:
        age = time.monotonic() - _GPU_CACHE[0]
        if age < 1.0:
            return _GPU_CACHE[1]
        value: dict[str, Any] | None = None
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=4,
                check=False,
            )
            if result.returncode == 0 and result.stdout.strip():
                parts = [part.strip() for part in result.stdout.splitlines()[0].split(",")]
                if len(parts) >= 6:

                    def number(text: str) -> float | None:
                        try:
                            return float(text)
                        except ValueError:
                            return None

                    value = {
                        "name": parts[0],
                        "util": number(parts[1]),
                        "mem_used": number(parts[2]),
                        "mem_total": number(parts[3]),
                        "temp": number(parts[4]),
                        "power": number(parts[5]),
                        "ts": time.time(),
                    }
        except (OSError, subprocess.SubprocessError):
            # A missing or broken nvidia-smi used to be silent; the UI then showed
            # "GPU n/a" with no way to tell why (T-12).
            LOG.warning("nvidia-smi query failed", exc_info=True)
            value = None
        _GPU_CACHE = (time.monotonic(), value)
        return value


def export_state(run_id: str) -> dict[str, Any]:
    folder = config.OUT_EXPORTS / run_id
    state = config.read_json(folder / "export_job.json", {}) or {}
    files: list[dict[str, Any]] = []
    if folder.is_dir():
        for child in folder.rglob("*"):
            if (
                child.is_file()
                and not child.name.startswith(".")
                and child.name not in {"export_job.json", "export.log"}
            ):
                relative = child.relative_to(folder).as_posix()
                files.append(
                    {
                        "name": child.name,
                        "path": _relative(child),
                        "url": f"/api/exports/{run_id}/{relative}",
                        "size": child.stat().st_size,
                    }
                )
    log, _ = config.tail_text(folder / "export.log", 0)
    # The GGUF manifest records what was actually written; the job record only
    # knows what was asked for. Show both so a BF16 fallback is visible (TW-38).
    gguf = config.read_json(folder / "gguf" / "manifest.json", {}) or {}
    effective_quant = gguf.get("quant")
    requested_quant = gguf.get("requested_quant")
    return {
        "state": state.get("state", "idle"),
        "message": state.get("message", ""),
        "kind": state.get("kind"),
        "quant": state.get("quant"),
        "effective_quant": effective_quant,
        "requested_quant": requested_quant,
        "quant_fallback": bool(
            effective_quant and requested_quant and effective_quant != requested_quant
        ),
        "started_at": state.get("started_at"),
        "finished_at": state.get("finished_at"),
        "files": files[-40:],
        "log": log[-8000:],
    }
