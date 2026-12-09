"""Paths, model registry and small shared helpers for the trainer UI."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import psutil
from fastapi import HTTPException, Request

ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT.parent
EXPORTS = PROJECT / "exports"
RUNS = ROOT / "runs"
DATA = ROOT / "data"
DATASETS = DATA / "datasets"
DATA_JOBS = DATA / "jobs"
OUT_EXPORTS = ROOT / "exports"
WEB = ROOT / "web"
TRAINER = ROOT / "trainer"
LOGS = ROOT / "logs"
DOCTOR_PATH = ROOT / "doctor.json"

# One default for the schema, the UI and the docs (TW-35). The measured fit on
# the 12 GB card is 4096; 8192 is offered with a warning, not as the default.
DEFAULT_SEQ_LEN = 4096
VERSION = "1.0.0"

TERMINAL_STATES = {"completed", "failed", "stopped"}
ACTIVE_STATES = {"queued", "starting", "running", "stopping"}

# The five datasets named in TRAINING_RECOMMENDATION.md. `full` downloads the
# whole split; `slice` caps rows. C4 is 305 GB, hence the confirmation in the UI.
FIVE_DATASETS: list[dict[str, Any]] = [
    {
        "repo": "roneneldan/TinyStories",
        "config": "default",
        "split": "train",
        "format": "text",
        "text_field": "text",
        "why": "pipeline smoke; eval is carved from the downloaded train split",
    },
    {
        "repo": "allenai/c4",
        "config": "en",
        "split": "train",
        "format": "text",
        "text_field": "text",
        "why": "continued-pretraining baseline (305 GB full)",
    },
    {
        "repo": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "split": "train",
        "format": "text",
        "text_field": "text",
        "why": "higher-quality pretraining sample (28.5 GB)",
    },
    {
        "repo": "HuggingFaceTB/smoltalk",
        "config": "all",
        "split": "train",
        "format": "chat",
        "text_field": None,
        "why": "instruction tuning after a language-capable base",
    },
    {
        "repo": "HuggingFaceH4/ultrachat_200k",
        "config": "default",
        "split": "train_sft",
        "format": "chat",
        "text_field": None,
        "why": "multi-turn instruction tuning alternative",
    },
]

_MODEL_LABELS = {
    "non-moe": "Bubba 1.785B — Non-MoE",
    "moe": "Bubba 1.785B — With MoE",
}


def ensure_dirs() -> None:
    for path in (RUNS, DATASETS, DATA_JOBS, OUT_EXPORTS, WEB, LOGS):
        path.mkdir(parents=True, exist_ok=True)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path, default: Any = None) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return default


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def slugify(value: str) -> str:
    value = value.replace("/", "__").replace("\\", "__")
    value = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-")
    return value[:120] or "dataset"


def run_dir(run_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", run_id):
        raise HTTPException(status_code=400, detail="invalid run id")
    candidate = (RUNS / run_id).resolve()
    if not candidate.is_relative_to(RUNS.resolve()):
        raise HTTPException(status_code=400, detail="invalid run path")
    return candidate


def dataset_dir(dataset_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,160}", dataset_id):
        raise HTTPException(status_code=400, detail="invalid dataset id")
    candidate = (DATASETS / dataset_id).resolve()
    if not candidate.is_relative_to(DATASETS.resolve()):
        raise HTTPException(status_code=400, detail="invalid dataset path")
    return candidate


def _manifest_of(folder: Path) -> dict[str, Any]:
    return read_json(folder / "manifest.json", {}) or {}


def _readme_marks_untrained(folder: Path) -> bool:
    """Some development exports only state their provenance in README.md."""
    try:
        text = " ".join(
            (folder / "README.md").read_text(encoding="utf-8", errors="replace").split()
        )
    except OSError:
        return False
    lower = text.lower()
    return (
        "must not be presented as a trained model" in lower or "not a trained checkpoint" in lower
    )


# --------------------------------------------------------------- export trust
# A folder under exports/ is loaded with trust_remote_code=True, so the folder
# itself is executable code. The manifest records the sha256 of every file it
# shipped; verify the weights against it before any loader runs.
_HASH_CACHE: dict[tuple[str, int, int], tuple[bool, str]] = {}


def _manifest_hash(folder: Path) -> tuple[str | None, str]:
    """Return (sha256 of model.safetensors, which file recorded it)."""

    for name in ("manifest.json", "bubba_export.json"):
        payload = read_json(folder / name, {}) or {}
        files = payload.get("files")
        if not isinstance(files, dict):
            continue
        value = files.get("model.safetensors")
        if isinstance(value, str) and len(value) == 64:
            return value.lower(), name
    return None, ""


def sha256_file(path: Path, chunk: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_export(path: Path | str) -> tuple[bool, str]:
    """Check model.safetensors against the hash its manifest recorded.

    The result is cached per (path, mtime, size) so a 3.5 GB hash is computed
    once per process. A folder with no recorded hash is *not* verified.
    """

    folder = Path(path)
    weights = folder / "model.safetensors"
    if not weights.is_file():
        return False, f"model.safetensors is missing from {folder.name}"
    expected, source = _manifest_hash(folder)
    if not expected:
        return False, (
            f"{folder.name} records no model.safetensors sha256 in manifest.json "
            "or bubba_export.json"
        )
    try:
        stat = weights.stat()
    except OSError as exc:
        return False, f"cannot stat {weights}: {exc}"
    key = (str(weights.resolve()), int(stat.st_mtime_ns), int(stat.st_size))
    cached = _HASH_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        actual = sha256_file(weights)
    except OSError as exc:
        return False, f"cannot read {weights}: {exc}"
    if actual == expected:
        result = (True, f"sha256 matches {source}")
    else:
        result = (
            False,
            f"sha256 mismatch for {folder.name}: {source} says {expected[:12]}…, "
            f"the file is {actual[:12]}…",
        )
    _HASH_CACHE[key] = result
    return result


def require_verified_export(path: Path | str, *, allow_unverified: bool = False) -> str:
    """Raise unless the export's weights match its manifest.

    A mismatch is never allowed. A folder that records no hash can be loaded
    only with an explicit opt-in (TRAINWEBSITE_ALLOW_UNVERIFIED=1), and the
    caller gets a warning string to log.
    """

    folder = Path(path)
    ok, reason = verify_export(folder)
    if ok:
        return reason
    if "records no model.safetensors sha256" in reason and allow_unverified:
        return (
            f"UNVERIFIED export {folder.name}: {reason}. Loaded because "
            "TRAINWEBSITE_ALLOW_UNVERIFIED=1."
        )
    raise RuntimeError(
        f"refusing to load {folder}: {reason}. A folder under exports/ runs its "
        "own Python with trust_remote_code=True, so it must match the hash in "
        "its manifest. Re-export the folder, or set "
        "TRAINWEBSITE_ALLOW_UNVERIFIED=1 only for an export you produced yourself."
    )


def model_registry() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not EXPORTS.is_dir():
        return items
    for folder in sorted(EXPORTS.iterdir()):
        config_path = folder / "config.json"
        if not config_path.is_file():
            continue
        config = read_json(config_path, {}) or {}
        manifest = _manifest_of(folder)
        name = folder.name
        # Only the two 1.785B export folders get the short ids. Other exports
        # (154M development checkpoints) keep their folder name.
        if name == "bubba-1_785b-256k-non-moe":
            model_id = "non-moe"
        elif name == "bubba-1_785b-256k-with-moe":
            model_id = "moe"
        else:
            model_id = name
        hashes = manifest.get("files") or {}
        expected_hash, hash_source = _manifest_hash(folder)
        weights_present = (folder / "model.safetensors").is_file()
        loadable = bool(expected_hash) and weights_present
        if loadable:
            verify_reason = f"sha256 recorded in {hash_source}"
        elif not weights_present:
            verify_reason = "model.safetensors is missing"
        else:
            verify_reason = "no model.safetensors sha256 in manifest.json or bubba_export.json"
        stage = str(manifest.get("training_stage") or "")
        untrained = (
            bool(config.get("bubba_untrained"))
            or stage.lower().startswith("untrained")
            or _readme_marks_untrained(folder)
        )
        if untrained and not stage:
            stage = "untrained"
        items.append(
            {
                "id": model_id,
                "folder": name,
                "label": _MODEL_LABELS.get(model_id, name),
                "path": str(folder.relative_to(PROJECT)).replace("\\", "/"),
                "params": manifest.get("parameter_count"),
                "sidecars": len(config.get("bubba_families") or []),
                "context": config.get("max_position_embeddings"),
                "layers": config.get("num_hidden_layers"),
                "hidden": config.get("hidden_size"),
                "training_stage": manifest.get("training_stage") or stage or None,
                "untrained": untrained,
                "fine_tuned": bool(config.get("bubba_fine_tuned")),
                "hash": hashes.get("model.safetensors") if isinstance(hashes, dict) else None,
                "manifest_hash": expected_hash,
                "hash_source": hash_source or None,
                "loadable": loadable,
                "verify_reason": verify_reason,
            }
        )
    return items


def resolve_model(key: str) -> tuple[Path, dict[str, Any]]:
    """Resolve non-moe / moe / a folder name, refusing anything outside exports/."""

    key = (key or "").strip()
    if not key or "/" in key or "\\" in key or key in {".", ".."}:
        raise HTTPException(status_code=400, detail="invalid model id")
    for item in model_registry():
        if key == item["id"] or key == item["folder"]:
            folder = (PROJECT / item["path"]).resolve()
            if not folder.is_relative_to(EXPORTS.resolve()):
                break
            return folder, item
    candidate = (EXPORTS / key).resolve()
    if candidate.is_relative_to(EXPORTS.resolve()) and (candidate / "config.json").is_file():
        for item in model_registry():
            if item["folder"] == candidate.name:
                return candidate, item
    raise HTTPException(status_code=404, detail=f"unknown model {key!r}")


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        process = psutil.Process(int(pid))
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
        return False


def kill_tree(pid: int) -> None:
    """Terminate a process and its children without a shell."""

    if not pid_alive(pid):
        return
    if os.name == "nt":
        try:
            import subprocess

            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            return
        except OSError:
            pass
    try:
        parent = psutil.Process(pid)
        processes = parent.children(recursive=True) + [parent]
    except psutil.Error:
        return
    for process in processes:
        try:
            process.terminate()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(processes, timeout=8)
    for process in alive:
        try:
            process.kill()
        except psutil.Error:
            pass


def free_bytes(path: Path) -> int:
    try:
        return shutil.disk_usage(path).free
    except OSError:
        return 0


def check_free_space(path: Path, needed: int, *, what: str = "this job") -> None:
    """Refuse a job that cannot fit, with the same rule for every writer (TW-27).

    Datasets, checkpoints and exports all call this, so a run cannot start on a
    full disk and then fail halfway through a 3.5 GB write.
    """

    if needed <= 0:
        return
    free = free_bytes(path)
    if free and free < needed:
        raise RuntimeError(
            f"not enough disk for {what}: need about {needed / 1e9:.1f} GB, "
            f"have {free / 1e9:.1f} GB free on {path}"
        )


def serve_command(folder: Path | str, port: int = 8000) -> str:
    """The exact command that serves one merged export (TW-25, TW-28)."""

    return f'python -m bubba.serving --model "{Path(folder)}" --host 127.0.0.1 --port {int(port)}'


def require_mutation(request: Request) -> None:
    """Reject cross-site form posts and browser requests without the UI header."""

    if request.headers.get("x-trainwebsite") != "1":
        raise HTTPException(status_code=403, detail="missing X-TrainWebsite header")
    origin = request.headers.get("origin")
    if not origin:
        return
    host = (urlparse(origin).hostname or "").lower()
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise HTTPException(status_code=403, detail="cross-origin request refused")


def tail_text(
    path: Path, offset: int = 0, limit: int = 65536, tail: bool = False
) -> tuple[str, int]:
    """Read ``limit`` bytes from ``offset``.

    ``tail=True`` keeps the old behaviour of the last ~32 KB. Without it,
    ``offset=0`` means the start of the file (TW-10).
    """

    try:
        size = path.stat().st_size
    except OSError:
        return "", 0
    if tail:
        offset = max(0, size - min(limit, 32768))
    elif offset < 0 or offset > size:
        offset = 0
    try:
        with path.open("rb") as handle:
            handle.seek(offset)
            data = handle.read(limit)
            new_offset = handle.tell()
    except OSError:
        return "", offset
    return data.decode("utf-8", errors="replace"), new_offset


def sse(event: str, payload: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
