"""Process managers for training, exports and the doctor check."""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from . import config, history, lockfile, metrics

LOG = logging.getLogger("trainwebsite.jobs")

_CREATE_NEW_CONSOLE = getattr(subprocess, "CREATE_NEW_CONSOLE", 0) if os.name == "nt" else 0
_LOG_MAX_BYTES = 10 * 1024 * 1024


def _rotate_log(path: Path, max_bytes: int = _LOG_MAX_BYTES) -> None:
    """Keep one previous file once ``path`` passes ``max_bytes``.

    ``doctor.log`` and ``export.log`` are opened in append mode for the life of
    the install, so they are rotated at each start instead of growing forever.
    """

    try:
        if path.stat().st_size <= max_bytes:
            return
    except OSError:
        return
    backup = path.with_suffix(path.suffix + ".1")
    try:
        if backup.exists():
            backup.unlink()
        path.rename(backup)
    except OSError:
        LOG.warning("could not rotate %s", path, exc_info=True)


def _new_id(prefix: str = "") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    token = secrets.token_hex(2)
    return f"{prefix}{stamp}-{token}" if not prefix else f"{prefix}-{stamp}-{token}"


class TrainingManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: str | None = None
        self._process: subprocess.Popen[bytes] | None = None

    # ---------------------------------------------------------------- state
    def _status(self, run_id: str) -> dict[str, Any]:
        return metrics.read_status(run_id)

    def _write_status(self, run_id: str, **fields: Any) -> dict[str, Any]:
        # The trainer writes the same file from another process; the lock makes
        # the merge atomic so neither side loses a field (TW-06, T-16).
        path = config.run_dir(run_id) / "status.json"
        return lockfile.update_json(path, **fields, updated_at=config.now_iso())

    def active(self) -> str | None:
        with self._lock:
            run_id = self._active
            process = self._process
            if run_id and process is not None and process.poll() is None:
                return run_id
            if run_id:
                status = self._status(run_id)
                if status.get("state") in config.ACTIVE_STATES and config.pid_alive(
                    int(status.get("pid") or 0)
                ):
                    return run_id
            self._active = None
            self._process = None
            return None

    # ------------------------------------------------------- cross-process lock
    def _active_lock_path(self) -> Path:
        return config.RUNS / ".active.lock"

    def read_active_lock(self) -> dict[str, Any]:
        """The lock holder, when its pid is still alive."""

        payload = config.read_json(self._active_lock_path(), {}) or {}
        if not isinstance(payload, dict):
            return {}
        pid = payload.get("pid")
        if isinstance(pid, int) and config.pid_alive(pid):
            return payload
        return {}

    def _take_active_lock(self, run_id: str, pid: int) -> None:
        """Create ``runs/.active.lock`` exclusively, or refuse."""

        path = self._active_lock_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {"run_id": run_id, "pid": pid, "started_at": config.now_iso()}, sort_keys=True
        )
        for attempt in (0, 1):
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                holder = self.read_active_lock()
                if holder:
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            f"run {holder.get('run_id')} is still active (pid {holder.get('pid')})"
                        ),
                    ) from None
                # The holder is dead: clear the stale file and try once more.
                try:
                    path.unlink()
                except OSError:
                    LOG.warning("could not clear stale %s", path, exc_info=True)
                if attempt:
                    raise HTTPException(
                        status_code=409, detail="could not take the run lock"
                    ) from None
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload + "\n")
            return

    def _release_active_lock(self, run_id: str) -> None:
        holder = config.read_json(self._active_lock_path(), {}) or {}
        if isinstance(holder, dict) and holder.get("run_id") == run_id:
            try:
                self._active_lock_path().unlink()
            except OSError:
                pass

    def dataset_in_use(self, dataset_id: str) -> str | None:
        """A non-terminal run that uses this dataset (TW-13, N-TW-01)."""

        for item in metrics.list_runs():
            if item.get("state") in config.TERMINAL_STATES:
                continue
            run_id = str(item.get("id") or "")
            if not run_id:
                continue
            try:
                lock = config.read_json(config.run_dir(run_id) / "LOCK", {}) or {}
            except HTTPException:
                continue
            if isinstance(lock, dict) and lock.get("dataset_id") == dataset_id:
                return run_id
            # A run started by another process, or before the LOCK existed, has
            # no LOCK file: fall back to what the run itself records.
            try:
                status = self._status(run_id)
                run_config = metrics.read_config(run_id)
            except HTTPException:
                continue
            if status.get("dataset_id") == dataset_id:
                return run_id
            if isinstance(run_config, dict) and run_config.get("dataset_id") == dataset_id:
                return run_id
        active = self.active()
        if active and metrics.read_config(active).get("dataset_id") == dataset_id:
            return active
        return None

    def _find_orphan(self) -> str | None:
        for item in metrics.list_runs():
            if item.get("state") in config.ACTIVE_STATES:
                status = self._status(item["id"])
                if config.pid_alive(int(status.get("pid") or 0)):
                    return item["id"]
        return None

    def cleanup_stale(self) -> None:
        for item in metrics.list_runs():
            if item.get("state") not in config.ACTIVE_STATES:
                continue
            status = self._status(item["id"])
            pid = int(status.get("pid") or 0)
            if config.pid_alive(pid):
                if self._active is None:
                    self._active = item["id"]
                continue
            self._write_status(
                item["id"],
                state="failed",
                message="trainer process is no longer running (server restarted)",
                finished_at=config.now_iso(),
                error="process exited without a terminal status",
            )
        if self._active is None:
            self._active = self._find_orphan()

    # ---------------------------------------------------------------- start
    def start(self, run_config: dict[str, Any]) -> str:
        trainer = config.TRAINER / "train.py"
        if not trainer.is_file():
            raise HTTPException(status_code=500, detail="trainer/train.py is missing")
        # One GPU tenant in both directions: a capture holds a loaded model, so a
        # run started on top of it would need a second copy of the weights.
        capture = internals.running()
        if capture:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"capture {capture} has the model loaded; wait for it to "
                    "finish or reload the page before starting a run"
                ),
            )

        with self._lock:
            holder = self.read_active_lock()
            if holder:
                self._active = str(holder.get("run_id") or "") or self._active
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"run {holder.get('run_id')} is still active (pid {holder.get('pid')})"
                    ),
                )
            if self._active and config.pid_alive(int(self._status(self._active).get("pid") or 0)):
                raise HTTPException(status_code=409, detail=f"run {self._active} is still active")
            orphan = self._find_orphan()
            if orphan:
                self._active = orphan
                raise HTTPException(status_code=409, detail=f"run {orphan} is still active")
            self._active = None
            self._process = None

            # Checkpoints are the largest writer after exports; refuse a run that
            # cannot fit instead of failing at the first save (TW-27).
            config.check_free_space(config.RUNS, 2 * 1024**3, what="a training run's checkpoints")
            run_id = _new_id()
            folder = config.run_dir(run_id)
            folder.mkdir(parents=True, exist_ok=True)
            run_config = dict(run_config)
            run_config["run_id"] = run_id
            run_config.setdefault("created_at", config.now_iso())
            config.write_json(folder / "config.json", run_config)
            # The dataset lock outlives this process, so a delete cannot pull
            # the shards out from under a trainer started before the check.
            config.write_json(
                folder / "LOCK",
                {
                    "dataset_id": run_config.get("dataset_id"),
                    "run_id": run_id,
                    "pid": None,
                    "created_at": config.now_iso(),
                },
            )
            self._write_status(run_id, state="starting", message="launching trainer", pid=None)

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["TRAINWEBSITE"] = "1"
            argv = [
                sys.executable,
                "-u",
                str(trainer),
                "--config",
                str(folder / "config.json"),
            ]
            try:
                process = subprocess.Popen(
                    argv,
                    cwd=str(config.ROOT),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    creationflags=_CREATE_NEW_CONSOLE,
                    close_fds=True,
                )
            except OSError as exc:
                self._write_status(
                    run_id,
                    state="failed",
                    message=f"could not launch trainer: {exc}",
                    finished_at=config.now_iso(),
                    error=str(exc),
                )
                raise HTTPException(
                    status_code=500, detail=f"could not launch trainer: {exc}"
                ) from exc

            self._active = run_id
            self._process = process
            try:
                self._take_active_lock(run_id, process.pid)
            except HTTPException:
                config.kill_tree(process.pid)
                self._active = None
                self._process = None
                self._write_status(
                    run_id,
                    state="failed",
                    message="another run holds the cross-process lock",
                    finished_at=config.now_iso(),
                    error="run lock is held by another server",
                )
                raise
            lockfile.update_json(folder / "LOCK", pid=process.pid)
            # Preserve a ``running`` status the trainer may already have written.
            current = self._status(run_id)
            fields: dict[str, Any] = {"pid": process.pid, "started_at": config.now_iso()}
            if current.get("state") in {None, "unknown", "starting"}:
                fields.update(state="starting", message="trainer launched")
            self._write_status(run_id, **fields)
            threading.Thread(
                target=self._watch, args=(run_id, process), name=f"watch-{run_id}", daemon=True
            ).start()
            return run_id

    def _watch(self, run_id: str, process: subprocess.Popen[bytes]) -> None:
        try:
            code = process.wait()
        except Exception:  # noqa: BLE001 - watchdog must never crash the server
            LOG.exception("watchdog could not wait for run %s", run_id)
            code = -1
        status = self._status(run_id)
        stop_requested = (config.run_dir(run_id) / "STOP").exists()
        if status.get("state") not in config.TERMINAL_STATES:
            self._write_status(
                run_id,
                state="stopped" if stop_requested else "failed",
                message="stopped by user" if stop_requested else f"trainer exited with code {code}",
                finished_at=config.now_iso(),
                error=None if stop_requested else f"exit code {code}",
            )
        self._release_active_lock(run_id)
        with self._lock:
            if self._active == run_id:
                self._active = None
                self._process = None

    # ---------------------------------------------------------------- stop
    def stop(self, run_id: str) -> None:
        folder = config.run_dir(run_id)
        if not (folder / "config.json").is_file():
            raise HTTPException(status_code=404, detail="run not found")
        status = self._status(run_id)
        if status.get("state") in config.TERMINAL_STATES:
            return
        (folder / "STOP").write_text("stop\n", encoding="utf-8")
        self._write_status(run_id, state="stopping", message="stop requested")
        pid = int(status.get("pid") or 0)
        threading.Thread(target=self._stop_after, args=(run_id, pid), daemon=True).start()

    def _stop_after(self, run_id: str, pid: int) -> None:
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if not config.pid_alive(pid):
                break
            time.sleep(0.5)
        if config.pid_alive(pid):
            config.kill_tree(pid)
        status = self._status(run_id)
        if status.get("state") not in config.TERMINAL_STATES:
            self._write_status(
                run_id,
                state="stopped",
                message="stopped by user",
                finished_at=config.now_iso(),
            )
        self._release_active_lock(run_id)


class ExportManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._processes: dict[str, subprocess.Popen[bytes]] = {}

    def cleanup_stale(self) -> None:
        """An export cannot survive a server restart; clear its running marker."""

        if not config.OUT_EXPORTS.is_dir():
            return
        for path in config.OUT_EXPORTS.glob("*/export_job.json"):
            payload = config.read_json(path, {}) or {}
            if payload.get("state") in {"starting", "running"}:
                payload.update(
                    state="failed",
                    message="exporter interrupted by a server restart",
                    finished_at=config.now_iso(),
                )
                config.write_json(path, payload)

    @staticmethod
    def _checkpoint_path(folder: Path, raw: str) -> None:
        root = (folder / "checkpoints").resolve()
        text = str(raw)
        if text.isdigit():
            candidates = [root / f"step_{int(text):06d}"]
        else:
            path = Path(text).expanduser()
            if path.is_absolute():
                candidates = [path]
            else:
                candidates = [
                    (root / path).resolve(),
                    (folder / path).resolve(),
                    (Path.cwd() / path).resolve(),
                ]
        for candidate in candidates:
            resolved = candidate.resolve()
            if (
                resolved.is_relative_to(root)
                and (resolved / "adapter.json").is_file()
                and (resolved / "adapter.safetensors").is_file()
            ):
                return
        raise HTTPException(
            status_code=400,
            detail="checkpoint must be one of this run's checkpoints",
        )

    def start(
        self,
        run_id: str,
        kind: str,
        quant: str,
        checkpoint: str | None = None,
        overwrite: bool = True,
    ) -> None:
        export_script = config.TRAINER / "export.py"
        if not export_script.is_file():
            raise HTTPException(status_code=500, detail="trainer/export.py is missing")
        folder = config.run_dir(run_id)
        if not (folder / "config.json").is_file():
            raise HTTPException(status_code=404, detail="run not found")
        if not metrics.checkpoints(run_id):
            raise HTTPException(status_code=400, detail="run has no checkpoint to export")
        if checkpoint:
            self._checkpoint_path(folder, checkpoint)
        # A merged 1.785B export is ~3.5 GB; refuse before writing anything (TW-27).
        config.check_free_space(config.OUT_EXPORTS, 8 * 1024**3, what="a merged export")
        out_dir = config.OUT_EXPORTS / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        job = {
            "state": "starting",
            "kind": kind,
            "quant": quant,
            "started_at": config.now_iso(),
            "message": "launching exporter",
        }
        config.write_json(out_dir / "export_job.json", job)
        log_path = out_dir / "export.log"
        argv = [
            sys.executable,
            "-u",
            str(export_script),
            "--run-dir",
            str(folder),
            "--kind",
            kind,
            "--quant",
            quant,
        ]
        if checkpoint:
            argv.extend(["--checkpoint", checkpoint])
        if overwrite:
            argv.append("--overwrite")
        with self._lock:
            # One export at a time, across every run: each one loads a full base
            # model on CPU, so two together can exhaust memory (TW-08).
            running = [other for other, proc in self._processes.items() if proc.poll() is None]
            if running:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"an export is already running for run {running[0]}; one export at a time"
                    ),
                )
            _rotate_log(log_path)
            handle = None
            try:
                handle = log_path.open("ab")
                process = subprocess.Popen(
                    argv,
                    cwd=str(config.ROOT),
                    stdin=subprocess.DEVNULL,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    close_fds=True,
                )
            except OSError as exc:
                job.update(state="failed", message=str(exc), finished_at=config.now_iso())
                config.write_json(out_dir / "export_job.json", job)
                raise HTTPException(
                    status_code=500, detail=f"could not launch exporter: {exc}"
                ) from exc
            finally:
                if handle is not None:
                    handle.close()
            self._processes[run_id] = process
            job.update(state="running", message="exporter running")
            config.write_json(out_dir / "export_job.json", job)
            threading.Thread(
                target=self._watch, args=(run_id, process, out_dir), daemon=True
            ).start()

    def _watch(self, run_id: str, process: subprocess.Popen[bytes], out_dir: Path) -> None:
        try:
            code = process.wait()
        except Exception:  # noqa: BLE001
            LOG.exception("export watchdog could not wait for %s", run_id)
            code = -1
        path = out_dir / "export_job.json"
        job = config.read_json(path, {}) or {}
        if job.get("state") not in {"completed", "failed"}:
            job.update(
                state="completed" if code == 0 else "failed",
                message="export finished" if code == 0 else f"exporter exited with code {code}",
                finished_at=config.now_iso(),
            )
            config.write_json(path, job)
        with self._lock:
            self._processes.pop(run_id, None)


class DoctorManager:
    def __init__(self) -> None:
        self._process: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()

    def running(self) -> bool:
        with self._lock:
            return self._process is not None and self._process.poll() is None

    def start(self) -> None:
        script = config.TRAINER / "doctor.py"
        if not script.is_file():
            raise HTTPException(status_code=500, detail="trainer/doctor.py is missing")
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                raise HTTPException(status_code=409, detail="doctor is already running")
            log_path = config.ROOT / "doctor.log"
            if config.DOCTOR_PATH.is_file():
                config.DOCTOR_PATH.unlink()
            _rotate_log(log_path)
            handle = log_path.open("ab")
            try:
                self._process = subprocess.Popen(
                    [sys.executable, "-u", str(script), "--out", str(config.DOCTOR_PATH)],
                    cwd=str(config.ROOT),
                    stdin=subprocess.DEVNULL,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    close_fds=True,
                )
            except OSError as exc:
                raise HTTPException(
                    status_code=500, detail=f"could not launch doctor: {exc}"
                ) from exc
            finally:
                handle.close()


class InternalsManager:
    """One-shot J-Space captures for the Internals page (phases 3 and 4).

    Each capture is a short subprocess that loads one export, reads the logit
    lens, one Jacobian row and one steering run with a matched control, and
    appends every result to ``events.jsonl``. The manager starts it, watches it
    and keeps the last 20 jobs. It never holds a model itself, so a capture
    cannot outlive its process.
    """

    KEEP = 20
    ACTIVE_STATES = {"starting", "running"}

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: str | None = None
        self._process: subprocess.Popen[bytes] | None = None

    # ---------------------------------------------------------------- paths
    @property
    def root(self) -> Path:
        return config.DATA / "internals" / "jobs"

    @staticmethod
    def _valid_id(job_id: str) -> str:
        text = str(job_id or "")
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", text) or text in {".", ".."}:
            raise HTTPException(status_code=400, detail="invalid capture id")
        return text

    def job_dir(self, job_id: str) -> Path:
        root = self.root.resolve()
        folder = (root / self._valid_id(job_id)).resolve()
        if not folder.is_relative_to(root):
            raise HTTPException(status_code=400, detail="invalid capture path")
        return folder

    def events_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "events.jsonl"

    # ---------------------------------------------------------------- write
    def _write_job(self, folder: Path, **fields: Any) -> dict[str, Any]:
        return lockfile.update_json(folder / "job.json", **fields, updated_at=config.now_iso())

    # ---------------------------------------------------------------- state
    def _running_locked(self) -> str | None:
        if self._active and self._process is not None and self._process.poll() is None:
            return self._active
        return None

    def _foreign_running(self) -> str | None:
        """A capture another server process started, when its pid is alive."""

        for item in self.jobs():
            if item.get("state") in self.ACTIVE_STATES and config.pid_alive(
                int(item.get("pid") or 0)
            ):
                return str(item.get("id") or "") or None
        return None

    def active(self) -> str | None:
        with self._lock:
            job_id = self._running_locked()
            if job_id:
                return job_id
            self._active = None
            self._process = None
        return self._foreign_running()

    def running(self) -> bool:
        return self.active() is not None

    def availability(self) -> dict[str, Any]:
        """Whether the J-Space tab can start a capture now, and why not."""

        if not (config.TRAINER / "internals.py").is_file():
            return {
                "available": False,
                "reason": "trainer/internals.py is missing",
                "active_job": None,
                "running_capture": False,
            }
        active = self.active()
        if active:
            reason = f"capture {active} is running"
        else:
            run_id = trainer.active()
            reason = (
                f"run {run_id} is using the GPU; a capture needs the model, so "
                "stop the run or wait for it to finish"
                if run_id
                else "ready"
            )
        return {
            "available": True,
            "reason": reason,
            "active_job": active,
            "running_capture": bool(active),
        }

    # ---------------------------------------------------------------- start
    def start(self, request: dict[str, Any]) -> str:
        """Start one capture. Returns the job id."""

        if not isinstance(request, dict):
            raise HTTPException(status_code=400, detail="capture request must be an object")
        prompt = str(request.get("prompt") or "")
        if not prompt.strip():
            raise HTTPException(status_code=400, detail="prompt is empty")
        script = config.TRAINER / "internals.py"
        if not script.is_file():
            raise HTTPException(status_code=500, detail="trainer/internals.py is missing")
        run_id = trainer.active()
        if run_id:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"run {run_id} is using the GPU; stop it before a capture. "
                    "The capture loads a second copy of the model."
                ),
            )
        model = str(request.get("model") or "")
        with self._lock:
            mine = self._running_locked()
            if mine:
                raise HTTPException(status_code=409, detail=f"capture {mine} is already running")
            other = self._foreign_running()
            if other:
                raise HTTPException(status_code=409, detail=f"capture {other} is already running")
            job_id = _new_id("int")
            folder = self.job_dir(job_id)
            folder.mkdir(parents=True, exist_ok=True)
            payload = dict(request)
            payload["job_id"] = job_id
            payload.setdefault("created_at", config.now_iso())
            config.write_json(folder / "request.json", payload)
            job = {
                "job_id": job_id,
                "state": "starting",
                "pid": None,
                "model": model,
                "started_at": config.now_iso(),
                "created_at": config.now_iso(),
                # The prompt itself stays in request.json; the listing records
                # only its length so it cannot leak into a job list.
                "prompt_chars": len(prompt),
            }
            config.write_json(folder / "job.json", job)

            env = os.environ.copy()
            env["TRAINWEBSITE_JSPACE"] = "1"
            env["PYTHONUNBUFFERED"] = "1"
            log_path = folder / "capture.log"
            _rotate_log(log_path)
            handle = None
            try:
                handle = log_path.open("ab")
                process = subprocess.Popen(
                    [sys.executable, "-u", str(script), "--job-dir", str(folder)],
                    cwd=str(config.ROOT),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    close_fds=True,
                )
            except OSError as exc:
                self._write_job(
                    folder,
                    state="failed",
                    error=str(exc),
                    message=f"could not launch the capture: {exc}",
                    finished_at=config.now_iso(),
                )
                raise HTTPException(
                    status_code=500, detail=f"could not launch the capture: {exc}"
                ) from exc
            finally:
                if handle is not None:
                    handle.close()
            self._active = job_id
            self._process = process
            self._write_job(folder, state="running", pid=process.pid, message="capture running")
            self._remember_start(job_id, model, payload)
            threading.Thread(
                target=self._watch,
                args=(job_id, folder, process),
                name=f"watch-{job_id}",
                daemon=True,
            ).start()
            # Pruned under the lock, and told which job is running, so a parallel
            # start cannot lose its fresh folder or deadlock on ``active()``.
            self._prune(job_id)
        return job_id

    def _watch(self, job_id: str, folder: Path, process: subprocess.Popen[bytes]) -> None:
        try:
            code = process.wait()
        except Exception:  # noqa: BLE001 - the watchdog must never crash the server
            LOG.exception("capture watchdog could not wait for %s", job_id)
            code = -1
        # ``stop()`` removes the folder: the record then still says "stopped",
        # and writing here would recreate the folder the owner asked to remove.
        if not folder.is_dir():
            with self._lock:
                if self._active == job_id:
                    self._active = None
                    self._process = None
            return
        current = config.read_json(folder / "job.json", {}) or {}
        if current.get("state") not in {"completed", "failed", "stopped"}:
            self._write_job(
                folder,
                state="completed" if code == 0 else "failed",
                message=("capture finished" if code == 0 else f"capture exited with code {code}"),
                error=None if code == 0 else f"exit code {code}",
                finished_at=config.now_iso(),
            )
        final = config.read_json(folder / "job.json", {}) or {}
        self._remember_finish(job_id, folder, str(final.get("state") or "completed"))
        with self._lock:
            if self._active == job_id:
                self._active = None
                self._process = None

    # ---------------------------------------------------------------- history
    def _remember_start(self, job_id: str, model: str, request: dict[str, Any]) -> None:
        """Add the capture to the in-memory list. Never fails a capture."""

        try:
            prompt_chars = len(str(request.get("prompt") or ""))
            layers = request.get("layers")
            label = (
                f"{len(layers)} layers" if isinstance(layers, list) and layers else "auto layers"
            )
            history.remember(
                "capture",
                job_id,
                model or "model",
                state="running",
                summary=f"{prompt_chars} chars · {label}",
            )
        except Exception:  # noqa: BLE001 - a listing must never stop a capture
            LOG.warning("could not add capture %s to the history", job_id, exc_info=True)

    def _remember_finish(self, job_id: str, folder: Path, state: str) -> None:
        try:
            job = config.read_json(folder / "job.json", {}) or {}
            prompt_chars = int(job.get("prompt_chars") or 0)
            parts = [f"{prompt_chars} chars"]
            elapsed = self._elapsed(job.get("started_at"), job.get("finished_at"))
            if elapsed is not None:
                parts.append(f"{elapsed:.1f} s")
            if state:
                parts.append(state)
            history.update("capture", job_id, state=state, summary=" · ".join(parts))
        except Exception:  # noqa: BLE001
            LOG.warning("could not update capture %s in the history", job_id, exc_info=True)

    # ---------------------------------------------------------------- stop
    def stop(self, job_id: str) -> dict[str, Any]:
        """Stop one capture and remove its folder.

        A finished capture is left alone: the folder holds the record of what it
        did, and only a running one has a process to kill. The stop event is
        written before the folder goes, so a page that is still streaming sees
        why its stream ended instead of waiting for a result that will not come.
        """

        folder = self.job_dir(job_id)
        if not (folder / "job.json").is_file():
            raise HTTPException(status_code=404, detail="capture not found")
        job = config.read_json(folder / "job.json", {}) or {}
        state = str(job.get("state") or "unknown")
        if state not in self.ACTIVE_STATES:
            return {"job_id": job_id, "state": state, "removed": False, "was_running": False}
        try:
            pid = int(job.get("pid") or 0)
        except (TypeError, ValueError):
            pid = 0
        if pid:
            config.kill_tree(pid)
        self._append_stop_event(folder)
        self._write_job(
            folder,
            state="stopped",
            message="stopped by the owner",
            error=None,
            finished_at=config.now_iso(),
        )
        self._remember_finish(job_id, folder, "stopped")
        with self._lock:
            if self._active == job_id:
                self._active = None
                self._process = None
        # Nothing is left behind: the model, the events and the log were all
        # inside this folder, and the GPU is free once kill_tree returns.
        shutil.rmtree(folder, ignore_errors=True)
        return {"job_id": job_id, "state": "stopped", "removed": True, "was_running": True}

    def _append_stop_event(self, folder: Path) -> None:
        path = folder / "events.jsonl"
        try:
            seq = self._event_count(path) + 1
            with path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "event": "error",
                            "seq": seq,
                            "message": "the capture was stopped and its folder was removed",
                        }
                    )
                    + "\n"
                )
        except OSError:
            LOG.warning("could not record the stop event for %s", folder.name, exc_info=True)

    # ---------------------------------------------------------------- export
    @staticmethod
    def _stamp(value: Any) -> str:
        try:
            parsed = datetime.fromisoformat(str(value))
        except (TypeError, ValueError):
            parsed = datetime.now(timezone.utc)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.strftime("%Y%m%d-%H%M%S")

    def export_path(self, job_id: str) -> tuple[Path, str]:
        """The capture's result file and a clear download name."""

        folder = self.job_dir(job_id)
        if not (folder / "job.json").is_file():
            raise HTTPException(status_code=404, detail="capture not found")
        path = folder / "result.json"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="this capture has no result to export")
        job = config.read_json(folder / "job.json", {}) or {}
        model = str(job.get("model") or "model")
        model = re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-.")[:60] or "model"
        return path, f"jspace-capture-{model}-{self._stamp(job.get('started_at'))}.json"

    def _prune(self, running: str | None = None) -> None:
        """Keep the newest 20 finished jobs; never delete a running one."""

        if not self.root.is_dir():
            return
        folders = sorted(
            (path for path in self.root.iterdir() if path.is_dir()), key=lambda p: p.name
        )
        extra = len(folders) - self.KEEP
        if extra <= 0:
            return
        current = running if running is not None else self.active()
        for folder in folders:
            if extra <= 0:
                break
            job = config.read_json(folder / "job.json", {}) or {}
            if job.get("state") in self.ACTIVE_STATES or folder.name == current:
                continue
            shutil.rmtree(folder, ignore_errors=True)
            extra -= 1

    # ---------------------------------------------------------------- read
    @staticmethod
    def _event_count(path: Path) -> int:
        try:
            data = path.read_bytes()
        except OSError:
            return 0
        return sum(1 for line in data.splitlines() if line.strip())

    @staticmethod
    def _first_meta(path: Path) -> dict[str, Any]:
        """The ``meta`` event, which carries the precision, without the rest."""

        try:
            handle = path.open("r", encoding="utf-8", errors="replace")
        except OSError:
            return {}
        with handle:
            for index, line in enumerate(handle):
                if index > 400:
                    break
                if '"event": "meta"' not in line and '"event":"meta"' not in line:
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    return {}
                return value if isinstance(value, dict) else {}
        return {}

    @staticmethod
    def _elapsed(started: Any, finished: Any) -> float | None:
        try:
            begin = datetime.fromisoformat(str(started))
        except (TypeError, ValueError):
            return None
        try:
            end = datetime.fromisoformat(str(finished)) if finished else datetime.now(timezone.utc)
        except (TypeError, ValueError):
            return None
        try:
            return round((end - begin).total_seconds(), 1)
        except TypeError:
            return None

    def _summarise(self, folder: Path) -> dict[str, Any]:
        job = config.read_json(folder / "job.json", {}) or {}
        meta = self._first_meta(folder / "events.jsonl")
        return {
            "id": str(job.get("job_id") or folder.name),
            "state": str(job.get("state") or "unknown"),
            "pid": job.get("pid"),
            "model": job.get("model"),
            "started_at": job.get("started_at"),
            "finished_at": job.get("finished_at"),
            "error": job.get("error"),
            "elapsed_s": self._elapsed(job.get("started_at"), job.get("finished_at")),
            "events": self._event_count(folder / "events.jsonl"),
            "precision": meta.get("precision"),
        }

    def jobs(self) -> list[dict[str, Any]]:
        """The newest captures, newest first. Never includes a prompt."""

        if not self.root.is_dir():
            return []
        folders = sorted(
            (
                path
                for path in self.root.iterdir()
                if path.is_dir() and (path / "job.json").is_file()
            ),
            key=lambda p: p.name,
            reverse=True,
        )
        # A folder without job.json was not started here (a hand-made probe, or
        # a capture killed before it wrote its first record).
        return [self._summarise(folder) for folder in folders[: self.KEEP]]

    def result(self, job_id: str) -> dict[str, Any] | None:
        payload = config.read_json(self.job_dir(job_id) / "result.json", None)
        return payload if isinstance(payload, dict) else None

    def job(self, job_id: str) -> dict[str, Any]:
        folder = self.job_dir(job_id)
        if not (folder / "job.json").is_file():
            raise HTTPException(status_code=404, detail="capture not found")
        payload = self._summarise(folder)
        request = config.read_json(folder / "request.json", {}) or {}
        payload["request"] = request if isinstance(request, dict) else {}
        payload["result"] = self.result(job_id)
        payload["events_path"] = str(self.events_path(job_id))
        return payload

    # ---------------------------------------------------------------- upkeep
    def cleanup_stale(self) -> None:
        """A capture cannot survive a server restart; close its record."""

        if not self.root.is_dir():
            return
        adopted: str | None = None
        for folder in sorted(self.root.iterdir()):
            if not folder.is_dir():
                continue
            job = config.read_json(folder / "job.json", {}) or {}
            if job.get("state") not in self.ACTIVE_STATES:
                continue
            if config.pid_alive(int(job.get("pid") or 0)):
                adopted = str(job.get("job_id") or folder.name)
                continue
            self._write_job(
                folder,
                state="failed",
                message="capture interrupted by a server restart",
                error="the capture process is no longer running",
                finished_at=config.now_iso(),
            )
        if adopted and self._active is None:
            self._active = adopted


trainer = TrainingManager()
exporter = ExportManager()
doctor = DoctorManager()
internals = InternalsManager()
