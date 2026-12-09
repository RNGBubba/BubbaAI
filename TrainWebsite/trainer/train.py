"""Train one Bubba export with 4-bit QLoRA and no Unsloth.

The loop is deliberately explicit: load the export, freeze it, wrap every
Linear with a hand-rolled LoRA, enable the model's own per-block gradient
checkpointing, and compute the language-model loss in sequence chunks so a
4096-token step never materializes a 4096 x 65536 logits tensor.
"""

from __future__ import annotations

import argparse
import json
import logging
import logging.handlers
import math
import os
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The block is split by the sys.path bootstrap above, so isort must not merge it.
from compat import patch_quantizer_parallel_plan  # noqa: E402, I001
from data import estimate_steps, make_batches  # noqa: E402
from lora import inject_lora, load_adapter_into, save_adapter, trainable_parameters  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app.config import require_verified_export  # noqa: E402
from app.lockfile import file_lock  # noqa: E402

LOG = logging.getLogger("trainer")
STOP = "STOP"


# --------------------------------------------------------------------- status
def now() -> float:
    return time.time()


def iso() -> str:
    import datetime

    # datetime.UTC is 3.11+; the project still supports 3.10.
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")  # noqa: UP017


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_status(run_dir: Path) -> dict[str, Any]:
    try:
        return json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def set_status(run_dir: Path, state: str, message: str, **fields: Any) -> None:
    # The server merges the same file from another process. Without the lock a
    # read-modify-write here can drop ``best_eval``/``step`` or revert a
    # terminal state (TW-06, T-16).
    path = run_dir / "status.json"
    with file_lock(path.with_suffix(path.suffix + ".lock")):
        current = read_status(run_dir)
        current.update(fields)
        current.update(state=state, message=message, updated_at=iso())
        current.setdefault("pid", os.getpid())
        current.setdefault("started_at", iso())
        if state in {"completed", "failed", "stopped"}:
            current.setdefault("finished_at", iso())
        atomic_json(path, current)


METRIC_TYPES = {"status", "step", "eval"}


def append_metric(run_dir: Path, payload: dict[str, Any]) -> None:
    """Append one validated metrics record (T-26).

    A malformed record is a programmer error, not a data condition: it is
    rejected here so the reader never has to guess what a line means.
    """

    kind = payload.get("type")
    if kind not in METRIC_TYPES:
        raise ValueError(f"metrics record has unknown type {kind!r}")
    step = payload.get("step")
    if step is not None and (not isinstance(step, (int, float)) or isinstance(step, bool)):
        raise ValueError(f"metrics record has a non-numeric step {step!r}")
    if kind in {"step", "eval"} and step is None:
        raise ValueError(f"a {kind} metrics record needs a step")
    with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()


class _RunFilter(logging.Filter):
    """Stamp every line with the run id so a shared log is readable (TW-37)."""

    def __init__(self, run_id: str) -> None:
        super().__init__()
        self.run_id = run_id

    def filter(self, record: logging.LogRecord) -> bool:
        record.run_id = self.run_id
        return True


def setup_logging(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()
    # Level and run id on every line (TW-37).
    fmt = logging.Formatter(
        "%(asctime)s %(levelname)s [%(run_id)s] %(message)s", datefmt="%H:%M:%S"
    )
    run_filter = _RunFilter(run_dir.name)
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    stream.addFilter(run_filter)
    # 10 MB x 3, so a long run cannot fill the disk (TW-09, T-04).
    file = logging.handlers.RotatingFileHandler(
        run_dir / "train.log",
        maxBytes=10 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file.setFormatter(fmt)
    file.addFilter(run_filter)
    LOG.addHandler(stream)
    LOG.addHandler(file)


# ----------------------------------------------------------------------- gpu
def gpu_stats() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {}
    try:
        raw = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        ).stdout.strip()
        first = raw.splitlines()[0] if raw else ""
        values = [part.strip() for part in first.split(",")]
        if len(values) >= 5:
            return {
                "gpu_util": float(values[0]),
                "gpu_mem_used_mb": float(values[1]),
                "gpu_mem_total_mb": float(values[2]),
                "gpu_temp": float(values[3]),
                "gpu_power": float(values[4]),
            }
    except (OSError, ValueError, subprocess.SubprocessError):
        LOG.debug("nvidia-smi query failed in the trainer", exc_info=True)
    return {}


# --------------------------------------------------------------------- losses
def chunked_loss(
    model: Any,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    chunk: int = 512,
) -> tuple[torch.Tensor, float, int]:
    """Cross-entropy + top-1 accuracy without a full-vocabulary logits tensor."""

    hidden = model.model(input_ids, attention_mask=None, return_hidden_states=True)
    weight = model.model.embed_tokens.weight
    total = hidden.new_zeros(())
    correct = 0
    count = 0
    for start in range(0, hidden.shape[1], chunk):
        end = min(start + chunk, hidden.shape[1])
        logits = F.linear(hidden[:, start:end], weight)
        targets = labels[:, start:end]
        mask = targets.ne(-100)
        if not bool(mask.any()):
            continue
        loss = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        total = total + loss
        count += int(mask.sum().item())
        predictions = logits.argmax(dim=-1)
        correct += int(((predictions == targets) & mask).sum().item())
    if count == 0:
        raise RuntimeError("batch contained no target tokens")
    return total / count, correct / count, count


def archive_sidecar_names(model_path: Path) -> list[str]:
    """Every gated sidecar declared by the export's architecture manifest."""

    try:
        payload = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    architecture = payload.get("architecture") or {}
    return [
        str(module["name"])
        for module in architecture.get("modules", [])
        if isinstance(module, dict) and module.get("name")
    ]


def lr_at(step: int, config: dict[str, Any], total: int) -> float:
    base = float(config.get("lr") or 2e-4)
    warmup = max(0, int(config.get("warmup_steps") or 0))
    if warmup and step < warmup:
        return base * float(step + 1) / float(warmup)
    kind = str(config.get("lr_scheduler") or "linear")
    if kind == "constant" or total <= warmup:
        return base
    progress = min(1.0, max(0.0, (step - warmup) / float(total - warmup)))
    if kind == "cosine":
        return base * (0.5 * (1.0 + math.cos(math.pi * progress)))
    return base * (1.0 - progress)


# ------------------------------------------------------------------ checkpoint
def save_checkpoint(
    model: Any,
    optimizer: torch.optim.Optimizer,
    step: int,
    run_dir: Path,
    config: dict[str, Any],
    elapsed: float,
    best_eval: float | None,
    best_step: int | None,
) -> Path:
    folder = run_dir / "checkpoints" / f"step_{step:06d}"
    folder.mkdir(parents=True, exist_ok=True)
    save_adapter(
        model,
        folder,
        base_model=str(config.get("model_path") or ""),
        step=step,
        extra={
            "run_id": run_dir.name,
            "model_folder": config.get("model_folder"),
            "train_mode": config.get("train_mode"),
            "disabled_sidecars": list(config.get("disabled_sidecars") or []),
        },
    )
    torch.save(optimizer.state_dict(), folder / "optimizer.pt")
    atomic_json(
        folder / "state.json",
        {
            "step": step,
            "elapsed": round(elapsed, 3),
            "best_eval": best_eval,
            "best_step": best_step,
            "tokens_seen": int(config.get("_tokens_seen") or 0),
            "config": {key: value for key, value in config.items() if not key.startswith("_")},
        },
    )
    return folder


# ------------------------------------------------------------------------ main
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="runs/<run_id>/config.json")
    args = parser.parse_args()

    patch_quantizer_parallel_plan()
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    run_dir = config_path.parent
    run_id = config.get("run_id") or run_dir.name
    setup_logging(run_dir)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    set_status(run_dir, "starting", "reading configuration", run_id=run_id)
    if (run_dir / STOP).exists():
        set_status(run_dir, "stopped", "stop requested before start", run_id=run_id)
        return 0

    seed = int(config.get("seed") or 3407)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model_path = Path(str(config.get("model_path") or "")).resolve()
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(f"model folder is missing config.json: {model_path}")
    # The export runs its own Python (trust_remote_code), so verify it first.
    verify_note = require_verified_export(
        model_path,
        allow_unverified=os.environ.get("TRAINWEBSITE_ALLOW_UNVERIFIED") == "1",
    )
    dataset_path = Path(str(config.get("dataset_path") or "")).resolve()
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"dataset shards are missing: {dataset_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_4bit = bool(config.get("load_in_4bit", True))
    if use_4bit and device != "cuda":
        raise RuntimeError("4-bit loading needs CUDA; disable it or install a CUDA GPU")
    LOG.info("run %s | model %s | dataset %s", run_id, model_path.name, dataset_path)
    # The console sets this; read it so the log says who launched the run (TW-23).
    LOG.info("mode=%s", "trainwebsite" if os.environ.get("TRAINWEBSITE") == "1" else "cli")
    LOG.info("export check: %s", verify_note)
    LOG.info(
        "device %s | 4-bit %s | seq %s | batch %s x accum %s",
        device,
        use_4bit,
        config.get("seq_len"),
        config.get("batch_size"),
        config.get("grad_accum"),
    )

    set_status(run_dir, "starting", "loading tokenizer", run_id=run_id)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    set_status(run_dir, "starting", "loading the export (4-bit)", run_id=run_id)
    load_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "dtype": torch.bfloat16 if device == "cuda" else torch.float32,
    }
    if use_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        load_kwargs["device_map"] = {"": 0}
    else:
        load_kwargs["device_map"] = {"": device}
    started_load = now()
    model = AutoModelForCausalLM.from_pretrained(str(model_path), **load_kwargs)
    model.config.use_cache = False
    if bool(config.get("gradient_checkpointing", True)):
        model.gradient_checkpointing_enable()
        if hasattr(model, "model"):
            model.model.gradient_checkpointing = True
    model.train()
    LOG.info("model loaded in %.1fs", now() - started_load)

    # The liquid and recurrent sidecars step once per token in Python. At 4096
    # tokens that is thousands of tiny GPU launches and the CPU becomes the
    # bottleneck, even though every tensor is on CUDA. Fast mode keeps every
    # other sidecar (including MoE/LatentMoE) and skips only those two.
    train_mode = str(config.get("train_mode") or "fast").lower()
    if train_mode not in {"full", "fast", "core"}:
        train_mode = "fast"
    disabled_sidecars: list[str] = []
    if train_mode == "core":
        # Export must reproduce this graph: record every sidecar, not just the
        # two skipped by fast mode, and keep the bus itself disabled.
        disabled_sidecars = archive_sidecar_names(model_path)
        model.model.bus.enabled = False
        model.model.bus.disabled.update(disabled_sidecars)
    elif train_mode == "fast":
        disabled_sidecars = ["liquid", "recurrent"]
        model.model.bus.enabled = True
        model.model.bus.disabled.update(disabled_sidecars)
    config["train_mode"] = train_mode
    config["disabled_sidecars"] = disabled_sidecars
    LOG.info(
        "train mode %s%s | all math on %s",
        train_mode,
        f" (disabled: {', '.join(disabled_sidecars)})" if disabled_sidecars else "",
        next(model.parameters()).device,
    )

    lora_info = inject_lora(
        model,
        r=int(config.get("lora_r") or 16),
        alpha=int(config.get("lora_alpha") or 32),
        dropout=float(config.get("lora_dropout") or 0.05),
    )
    params = trainable_parameters(model)
    LOG.info(
        "LoRA: %s modules, %.2fM trainable params (r=%s alpha=%s scaling=%.2f)",
        lora_info["modules"],
        lora_info["parameters"] / 1e6,
        lora_info["r"],
        lora_info["alpha"],
        lora_info["scaling"],
    )
    if not params:
        raise RuntimeError("LoRA injection produced no trainable parameters")

    optimizer = torch.optim.AdamW(
        params,
        lr=float(config.get("lr") or 2e-4),
        betas=(0.9, 0.95),
        weight_decay=float(config.get("weight_decay") or 0.01),
    )
    total_steps = int(config.get("max_steps") or 0)
    steps_per_epoch = max(1, estimate_steps(config))
    if total_steps <= 0:
        total_steps = max(
            1, math.ceil(steps_per_epoch * max(0.01, float(config.get("epochs") or 1)))
        )
        LOG.warning(
            "max_steps is 0; %s steps is an estimate derived from the dataset row count. "
            "Set max_steps for an exact run length.",
            total_steps,
        )
    dataset_train_tokens = int(config.get("dataset_train_tokens") or 0)
    if dataset_train_tokens > 0:
        planned_tokens = (
            total_steps
            * max(1, int(config.get("batch_size") or 1))
            * max(1, int(config.get("grad_accum") or 1))
            * max(1, int(config.get("seq_len") or 4096))
        )
        planned_epochs = planned_tokens / dataset_train_tokens
        LOG.info(
            "budget: up to %.1f epochs over %s estimated train tokens (%s planned token positions)",
            planned_epochs,
            f"{dataset_train_tokens:,}",
            f"{planned_tokens:,}",
        )
        if planned_epochs > 10:
            LOG.warning(
                "this run will make many passes over a small dataset; expect memorization, not generalization. "
                "Lower max_steps or use a larger dataset slice."
            )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: lr_at(int(step), config, total_steps) / float(config.get("lr") or 2e-4),
    )
    start_step = 0
    resume_best_eval: float | None = None
    resume_best_step: int | None = None
    resume = config.get("resume_from")
    if resume:
        checkpoint = Path(str(resume))
        if not checkpoint.is_absolute():
            checkpoint = (run_dir / checkpoint).resolve()
        checkpoint = checkpoint.resolve()
        checkpoints_root = (run_dir / "checkpoints").resolve()
        if not checkpoint.is_relative_to(checkpoints_root):
            raise FileNotFoundError(
                f"resume checkpoint must be inside {checkpoints_root}, got {checkpoint}"
            )
        if not (checkpoint / "adapter.json").is_file():
            raise FileNotFoundError(f"resume checkpoint has no adapter: {checkpoint}")
        meta = load_adapter_into(model, checkpoint)
        start_step = int(meta.get("step") or 0)
        optimizer_path = checkpoint / "optimizer.pt"
        if optimizer_path.is_file():
            optimizer.load_state_dict(
                torch.load(optimizer_path, map_location=device, weights_only=False)
            )
        for _ in range(start_step):
            scheduler.step()
        # A resumed run must keep the best checkpoint it already found. Older
        # checkpoints may predate best_step, so fall back to the run status.
        resumed_state: dict[str, Any] = {}
        try:
            resumed_state = json.loads((checkpoint / "state.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
        prior_status = read_status(run_dir)
        for source in (resumed_state, prior_status):
            if not isinstance(source, dict):
                continue
            value_eval = source.get("best_eval")
            value_step = source.get("best_step")
            if (
                isinstance(value_eval, (int, float))
                and not isinstance(value_eval, bool)
                and isinstance(value_step, int)
                and not isinstance(value_step, bool)
            ):
                resume_best_eval = float(value_eval)
                resume_best_step = value_step
                break
        if resume_best_eval is None and isinstance(resumed_state, dict):
            # A legacy checkpoint may have the loss without the step. Keep the
            # loss for the display, but do not invent a step from another source.
            value_eval = resumed_state.get("best_eval")
            if isinstance(value_eval, (int, float)) and not isinstance(value_eval, bool):
                resume_best_eval = float(value_eval)
        LOG.info("resumed from %s at step %s", checkpoint.name, start_step)

    set_status(
        run_dir, "running", "training", run_id=run_id, max_steps=total_steps, step=start_step
    )
    append_metric(
        run_dir, {"type": "status", "state": "running", "message": "training", "step": start_step}
    )

    eval_batches: list[dict[str, torch.Tensor]] = []
    try:
        eval_stream = make_batches(config, tokenizer, split="eval", shuffle=False)
        for _ in range(int(config.get("eval_max_batches") or 24)):
            eval_batches.append(next(eval_stream))
    except StopIteration:
        pass
    LOG.info("eval cache: %s batches", len(eval_batches))

    train_stream = make_batches(config, tokenizer, split="train", shuffle=True)
    grad_accum = max(1, int(config.get("grad_accum") or 1))
    save_steps = int(config.get("save_steps") or 0)
    eval_steps = int(config.get("eval_steps") or 0)
    max_grad_norm = float(config.get("max_grad_norm") or 1.0)
    batch_size = max(1, int(config.get("batch_size") or 1))

    tokens_seen = int(config.get("_tokens_seen") or 0)
    best_eval: float | None = resume_best_eval
    best_step: int | None = resume_best_step
    started = now()
    losses: list[float] = []
    step_time_avg = 0.0
    last_metrics: dict[str, Any] = {}

    try:
        for step in range(start_step, total_steps):
            if (run_dir / STOP).exists():
                LOG.info("stop requested at step %s", step)
                append_metric(
                    run_dir,
                    {
                        "type": "status",
                        "state": "stopped",
                        "message": "stop requested",
                        "step": step,
                    },
                )
                if step > 0:
                    save_checkpoint(
                        model,
                        optimizer,
                        step,
                        run_dir,
                        config,
                        now() - started,
                        best_eval,
                        best_step,
                    )
                set_status(
                    run_dir,
                    "stopped",
                    "stopped by user",
                    run_id=run_id,
                    step=step,
                    max_steps=total_steps,
                    best_eval=best_eval,
                    best_step=best_step,
                )
                return 0

            step_started = now()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            optimizer.zero_grad(set_to_none=True)
            loss_total = 0.0
            tokens_this_step = 0
            correct_this_step = 0.0
            for _ in range(grad_accum):
                batch = next(train_stream)
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                loss, acc, count = chunked_loss(model, input_ids, labels)
                (loss / grad_accum).backward()
                loss_total += float(loss.detach().item())
                tokens_this_step += count
                correct_this_step += acc * count
                tokens_seen += count

            grad_norm = torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
            optimizer.step()
            scheduler.step()

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            step_seconds = max(1e-6, now() - step_started)
            step_time_avg = (
                step_seconds if step_time_avg == 0 else 0.9 * step_time_avg + 0.1 * step_seconds
            )
            mean_loss = loss_total / grad_accum
            losses.append(mean_loss)
            if len(losses) > 50:
                losses.pop(0)
            elapsed = now() - started
            remaining = max(0, total_steps - (step + 1))
            current = {
                "type": "step",
                "step": step + 1,
                "loss": round(mean_loss, 5),
                "loss_avg": round(sum(losses) / len(losses), 5),
                "lr": scheduler.get_last_lr()[0],
                "grad_norm": float(grad_norm),
                "tok_s": round(tokens_this_step / step_seconds, 1),
                "samples_s": round((batch_size * grad_accum) / step_seconds, 3),
                "tokens": tokens_this_step,
                "elapsed": round(elapsed, 2),
                "eta": round(step_time_avg * remaining, 1),
                "vram_alloc_gb": round(torch.cuda.memory_allocated() / 1e9, 2)
                if torch.cuda.is_available()
                else 0,
                "vram_reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 2)
                if torch.cuda.is_available()
                else 0,
                "token_acc": round(correct_this_step / max(1, tokens_this_step), 5),
            }
            gpu = gpu_stats()
            if gpu:
                current.update(gpu)
            append_metric(run_dir, current)
            last_metrics = current

            LOG.info(
                "step %s/%s  loss %.5f  lr %.2e  |g| %.2f  %s tok/s  %.1fs  vr %.1fGB",
                step + 1,
                total_steps,
                mean_loss,
                current["lr"],
                current["grad_norm"],
                current["tok_s"],
                step_seconds,
                current["vram_alloc_gb"],
            )
            set_status(
                run_dir,
                "running",
                "training",
                run_id=run_id,
                step=step + 1,
                max_steps=total_steps,
                loss=current["loss"],
                tok_s=current["tok_s"],
                elapsed=current["elapsed"],
                eta=current["eta"],
            )

            if eval_steps and eval_batches and ((step + 1) % eval_steps == 0):
                set_status(
                    run_dir,
                    "running",
                    "evaluating",
                    run_id=run_id,
                    step=step + 1,
                    max_steps=total_steps,
                )
                eval_started = now()
                eval_loss = 0.0
                eval_tokens = 0
                eval_correct = 0
                model.eval()
                with torch.no_grad():
                    for batch in eval_batches:
                        ids = batch["input_ids"].to(device)
                        labels = batch["labels"].to(device)
                        loss, acc, count = chunked_loss(model, ids, labels)
                        eval_loss += float(loss.item()) * count
                        eval_tokens += count
                        eval_correct += acc * count
                model.train()
                eval_loss = eval_loss / max(1, eval_tokens)
                payload = {
                    "type": "eval",
                    "step": step + 1,
                    "eval_loss": round(eval_loss, 5),
                    "ppl": round(math.exp(min(eval_loss, 20.0)), 3),
                    "token_acc": round(eval_correct / max(1, eval_tokens), 5),
                    "elapsed": round(now() - eval_started, 2),
                }
                append_metric(run_dir, payload)
                LOG.info(
                    "eval at %s: loss %.5f  ppl %.1f  acc %.3f",
                    step + 1,
                    eval_loss,
                    payload["ppl"],
                    payload["token_acc"],
                )
                if best_eval is None or eval_loss < best_eval:
                    best_eval = eval_loss
                    best_step = step + 1
                set_status(
                    run_dir,
                    "running",
                    "training",
                    run_id=run_id,
                    step=step + 1,
                    max_steps=total_steps,
                    loss=current["loss"],
                    eval_loss=round(eval_loss, 5),
                    token_acc=payload["token_acc"],
                    best_eval=round(best_eval, 5),
                    best_step=best_step,
                )

            if save_steps and ((step + 1) % save_steps == 0) and (step + 1) < total_steps:
                config["_tokens_seen"] = tokens_seen
                folder = save_checkpoint(
                    model,
                    optimizer,
                    step + 1,
                    run_dir,
                    config,
                    now() - started,
                    best_eval,
                    best_step,
                )
                LOG.info("checkpoint %s", folder.name)

        config["_tokens_seen"] = tokens_seen
        final = save_checkpoint(
            model, optimizer, total_steps, run_dir, config, now() - started, best_eval, best_step
        )
        append_metric(
            run_dir,
            {
                "type": "status",
                "state": "completed",
                "message": f"saved {final.name}",
                "step": total_steps,
            },
        )
        set_status(
            run_dir,
            "completed",
            f"finished {total_steps} steps",
            run_id=run_id,
            step=total_steps,
            max_steps=total_steps,
            loss=last_metrics.get("loss"),
            elapsed=round(now() - started, 1),
            best_eval=round(best_eval, 5) if best_eval is not None else None,
            best_step=best_step,
        )
        LOG.info("done: %s", final)
        return 0
    except KeyboardInterrupt:
        LOG.info("interrupted")
        set_status(
            run_dir,
            "stopped",
            "interrupted by user",
            run_id=run_id,
            best_eval=best_eval,
            best_step=best_step,
        )
        return 130
    except torch.cuda.OutOfMemoryError as exc:
        LOG.error("CUDA out of memory: %s", exc)
        append_metric(
            run_dir, {"type": "status", "state": "failed", "message": "CUDA out of memory"}
        )
        set_status(
            run_dir,
            "failed",
            "CUDA out of memory",
            run_id=run_id,
            error="Reduce seq_len (4096 -> 2048 -> 1024) or grad_accum, then retry.",
        )
        return 2
    except Exception as exc:
        LOG.error("training failed: %s", exc)
        LOG.error("%s", traceback.format_exc())
        append_metric(run_dir, {"type": "status", "state": "failed", "message": str(exc)})
        set_status(run_dir, "failed", str(exc), run_id=run_id, error=f"{type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
