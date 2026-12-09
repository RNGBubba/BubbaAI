"""One-shot J-Space capture for the Internals page (phases 3 and 4).

The capture owns the model for one short process: it loads one export, captures
a few layer states for one prompt, reads the logit lens layer by layer, computes
one exact Jacobian row, then runs one steered pass and one matched random
control. Every result is written to ``<job>/events.jsonl`` as it happens, so the
page can draw the grid while the capture runs, and again into ``result.json`` so
a finished capture can be reopened.

It is not part of a training run. ``app/jobs.py`` starts it only when no run is
active, and it refuses to load a model unless ``TRAINWEBSITE_JSPACE=1`` is set,
so nothing can load a second copy of the model by accident.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Run as a script, sys.path[0] is ``trainer/``, so both the repo root (for
# ``bubba``) and TrainWebsite (for ``app`` and ``trainer``) must be added.
APP_ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path(__file__).resolve().parents[2]
for _path in (PROJECT, APP_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

CAPTURE_FLAG = "TRAINWEBSITE_JSPACE"

DEFAULT_LAYERS = 8
MAX_LAYERS = 12
DEFAULT_POSITIONS = 4
MAX_POSITIONS = 32
MAX_PROMPT_TOKENS = 512
DEFAULT_TOP_K = 5
MAX_TOP_K = 20
DEFAULT_STEER_SCALE = 2.0
MAX_STEER_SCALE = 16.0
DEFAULT_SEED = 3407
DEFAULT_MAX_LOGITS_MB = 512
DEFAULT_MAX_TOTAL_LOGITS_MB = 2048

NOTE = (
    "logit lens plus one exact Jacobian row per layer, not the corpus-averaged "
    "J-lens. No subspace is computed."
)

ModelLoader = Callable[[str], tuple[Any, Any, dict[str, Any]]]


class CaptureError(RuntimeError):
    """The request cannot be run: a cap, a missing export, or a bad value."""


# --------------------------------------------------------------------- events
@dataclass
class EventWriter:
    """Append JSON events and flush each one, so the stream sees them live."""

    path: Path
    count: int = 0
    started: float = field(default_factory=time.time)

    def write(self, event: dict[str, Any]) -> dict[str, Any]:
        payload = dict(event)
        payload.setdefault("seq", self.count)
        payload.setdefault("at", round(time.time() - self.started, 3))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
        self.count += 1
        return payload


def read_events(path: Path, offset: int = 0) -> tuple[list[dict[str, Any]], int]:
    """Read complete event lines from ``offset``; safe for a polling stream."""

    try:
        size = path.stat().st_size
    except OSError:
        return [], offset
    if offset < 0 or offset > size:
        offset = 0
    try:
        with path.open("rb") as handle:
            handle.seek(offset)
            data = handle.read(1_000_000)
    except OSError:
        return [], offset
    end = data.rfind(b"\n")
    if end < 0:
        return [], offset
    chunk = data[: end + 1]
    items: list[dict[str, Any]] = []
    for line in chunk.decode("utf-8", "replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            items.append(value)
    return items, offset + len(chunk)


# --------------------------------------------------------------------- request
def _as_int(value: Any, name: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise CaptureError(f"{name} must be a whole number") from exc


def _as_float(value: Any, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise CaptureError(f"{name} must be a number") from exc


def plan_capture(request: dict[str, Any], *, vocab: int = 65536) -> dict[str, Any]:
    """Validate the request and apply the caps. Raises ``CaptureError``.

    ``vocab`` only feeds the capacity check; the caller may pass the real size
    after the model loads.
    """

    prompt = str(request.get("prompt") or "")
    if not prompt.strip():
        raise CaptureError("prompt is empty")
    raw_layers = request.get("layers")
    layers: list[int] = []
    if raw_layers not in (None, "", []):
        if not isinstance(raw_layers, (list, tuple)):
            raise CaptureError("layers must be a list of layer numbers")
        for value in raw_layers:
            index = _as_int(value, "each layer")
            if index < 0:
                raise CaptureError("layers must be zero or greater")
            if index not in layers:
                layers.append(index)
        layers.sort()
        if len(layers) > MAX_LAYERS:
            raise CaptureError(
                f"asked for {len(layers)} layers; the cap is {MAX_LAYERS}. "
                "Eight evenly spaced layers tell the same story."
            )
    raw_positions = request.get("positions")
    positions: list[int] = []
    if raw_positions not in (None, "", []):
        if not isinstance(raw_positions, (list, tuple)):
            raise CaptureError("positions must be a list of token positions")
        for value in raw_positions:
            index = _as_int(value, "each position")
            if index not in positions:
                positions.append(index)
    if len(positions) > MAX_POSITIONS:
        raise CaptureError(f"asked for {len(positions)} positions; the cap is {MAX_POSITIONS}")
    # A 0 is not "unset": it must be refused, not replaced by the default.
    top_k = (
        DEFAULT_TOP_K
        if request.get("top_k") in (None, "")
        else _as_int(request.get("top_k"), "top_k")
    )
    if not 1 <= top_k <= MAX_TOP_K:
        raise CaptureError(f"top_k must be between 1 and {MAX_TOP_K}")
    max_total_logits_mb = (
        DEFAULT_MAX_TOTAL_LOGITS_MB
        if request.get("max_total_logits_mb") in (None, "")
        else _as_int(request.get("max_total_logits_mb"), "max_total_logits_mb")
    )
    layers_estimate = len(layers) or DEFAULT_LAYERS
    check_capacity(len(positions) or 1, layers_estimate, vocab, max_total_logits_mb)
    steer = request.get("steer")
    steer_plan: dict[str, Any] | None = None
    if steer not in (None, False, {}):
        if not isinstance(steer, dict):
            raise CaptureError("steer must be an object or false")
        layer = steer.get("layer")
        steer_plan = {
            "layer": None if layer in (None, "") else _as_int(layer, "steer.layer"),
            "scale": _as_float(steer.get("scale", DEFAULT_STEER_SCALE), "steer.scale"),
            "target_token": (
                None
                if steer.get("target_token") in (None, "")
                else _as_int(steer.get("target_token"), "steer.target_token")
            ),
            "seed": _as_int(steer.get("seed", DEFAULT_SEED), "steer.seed"),
            "direction": str(steer.get("direction") or "jacobian"),
        }
        if abs(steer_plan["scale"]) > MAX_STEER_SCALE:
            raise CaptureError(f"steer.scale must be within +/-{MAX_STEER_SCALE}")
        # The steered arm always uses the exact Jacobian row. A random steer
        # direction would be the same vector as the control (same seed), so the
        # comparison would be meaningless.
        if steer_plan["direction"] != "jacobian":
            raise CaptureError(
                "steer.direction must be 'jacobian': the random direction is the "
                "control arm, and a random steer arm would repeat it"
            )
    return {
        "prompt": prompt,
        "layers": layers,
        "positions": positions,
        "top_k": top_k,
        "target_token": (
            None
            if request.get("target_token") in (None, "")
            else _as_int(request.get("target_token"), "target_token")
        ),
        "jacobian_layer": (
            None
            if request.get("jacobian_layer") in (None, "")
            else _as_int(request.get("jacobian_layer"), "jacobian_layer")
        ),
        "steer": steer_plan,
        "max_logits_mb": (
            DEFAULT_MAX_LOGITS_MB
            if request.get("max_logits_mb") in (None, "")
            else _as_int(request.get("max_logits_mb"), "max_logits_mb")
        ),
        "max_total_logits_mb": max_total_logits_mb,
    }


def check_capacity(positions: int, layers: int, vocab: int, cap_mb: int | None = None) -> int:
    """Refuse a lens readout that would materialise too many float32 logits."""

    cap = int(cap_mb if cap_mb is not None else DEFAULT_MAX_TOTAL_LOGITS_MB)
    real_vocab = int(vocab) if int(vocab or 0) > 0 else 65536
    need = int(positions) * max(1, int(layers)) * real_vocab * 4
    if need > cap * 1024 * 1024:
        raise CaptureError(
            f"{positions} positions x {layers} layers x {vocab} vocabulary would "
            f"materialise {need / 2**20:.0f} MiB of logits; the cap is {cap} MiB. "
            "Capture fewer positions or layers."
        )
    return need


def choose_precision(
    free_vram: int | None,
    parameter_count: int | None,
    *,
    cuda: bool,
) -> dict[str, Any]:
    """bf16 when the card has room, 4-bit with a warning when it does not."""

    if not cuda:
        return {
            "precision": "bf16",
            "dtype": "float32",
            "quantized": False,
            "warning": (
                "No CUDA device: the capture runs on the CPU in float32. It is "
                "correct but slow, and a 1.785B export may need a lot of RAM."
            ),
        }
    params = int(parameter_count or 0)
    if params <= 0:
        return {
            "precision": "bf16",
            "dtype": "bfloat16",
            "quantized": False,
            "warning": (
                "This export records no parameter count, so the free-VRAM check "
                "could not run. bf16 was used."
            ),
        }
    # Weights in bf16, plus room for the grad-enabled forward pass the Jacobian
    # row needs, its kept logits, and the lens readouts. That pass is the
    # heaviest step, so the reserve is 1.5 GiB, not a few hundred MiB.
    need = int(params * 2 * 1.35) + 1536 * 1024 * 1024
    free = int(free_vram or 0)
    if free >= need:
        return {
            "precision": "bf16",
            "dtype": "bfloat16",
            "quantized": False,
            "warning": None,
        }
    return {
        "precision": "4bit",
        "dtype": "nf4/bf16",
        "quantized": True,
        "warning": (
            f"Only {free / 2**30:.1f} GiB of VRAM is free and bf16 needs about "
            f"{need / 2**30:.1f} GiB, so this capture uses the 4-bit weights. A "
            "lens on quantised weights is approximate; the numbers are close, not "
            "exact."
        ),
    }


# ----------------------------------------------------------------------- model
def load_model(key: str) -> tuple[Any, Any, dict[str, Any]]:
    """Load one export from ``exports/`` with the same rules as the trainer."""

    import torch
    from app import config
    from trainer.compat import patch_quantizer_parallel_plan
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    folder, item = config.resolve_model(key)
    export_check = config.require_verified_export(
        folder,
        allow_unverified=os.environ.get("TRAINWEBSITE_ALLOW_UNVERIFIED") == "1",
    )
    cuda = bool(torch.cuda.is_available())
    free = int(torch.cuda.mem_get_info()[0]) if cuda else None
    precision = choose_precision(free, item.get("params"), cuda=cuda)
    tokenizer = AutoTokenizer.from_pretrained(str(folder), trust_remote_code=True)
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "dtype": torch.bfloat16 if cuda else torch.float32,
    }
    if precision["quantized"]:
        patch_quantizer_parallel_plan()
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kwargs["device_map"] = {"": 0}
    else:
        kwargs["device_map"] = {"": "cuda" if cuda else "cpu"}
    model = AutoModelForCausalLM.from_pretrained(str(folder), **kwargs)
    model.config.use_cache = False
    model.eval()
    meta = {
        "model": key,
        "model_folder": folder.name,
        "model_hash": item.get("hash"),
        "parameter_count": item.get("params"),
        "layers_total": item.get("layers"),
        "export_check": export_check,
        "free_vram_bytes": free,
        **precision,
    }
    return model, tokenizer, meta


def _token_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _tokenize(tokenizer: Any, prompt: str) -> tuple[Any, list[int], bool]:
    """Token ids for the prompt, keeping the end when it is too long."""

    encoded = tokenizer(prompt, return_tensors="pt")
    ids = encoded["input_ids"]
    truncated = False
    if ids.shape[1] > MAX_PROMPT_TOKENS:
        ids = ids[:, -MAX_PROMPT_TOKENS:]
        truncated = True
    return ids, [int(value) for value in ids[0].tolist()], truncated


def _texts(tokenizer: Any, tokens: list[int]) -> list[str | None]:
    out: list[str | None] = []
    for token in tokens:
        try:
            out.append(tokenizer.decode([int(token)]))
        except Exception:  # noqa: BLE001 - a tokenizer quirk must not stop a capture
            out.append(None)
    return out


def _pick_layer(asked: Any, captured: list[int], *, middle: bool) -> int:
    if asked not in (None, ""):
        layer = _as_int(asked, "layer")
        if layer not in captured:
            raise CaptureError(
                f"layer {layer} is not in this capture; captured layers are {captured}"
            )
        return layer
    return captured[len(captured) // 2] if middle else captured[-1]


# --------------------------------------------------------------------- capture
def capture(
    job_dir: Path | str,
    *,
    loader: ModelLoader | None = None,
    writer: EventWriter | None = None,
) -> dict[str, Any]:
    """Run one capture and write its events. Returns the result payload."""

    import torch

    from bubba.cognition.jspace.hooks import ActivationMonitor
    from bubba.cognition.jspace.interventions import (
        control_effect,
        intervene,
        random_direction_control,
    )
    from bubba.cognition.jspace.jacobian import jacobian_row
    from bubba.cognition.jspace.lens import logit_lens

    job_dir = Path(job_dir)
    request = json.loads((job_dir / "request.json").read_text(encoding="utf-8"))
    plan = plan_capture(request)
    events = writer or EventWriter(job_dir / "events.jsonl")
    started = time.time()

    def emit(event: str, payload: dict[str, Any] | None = None) -> None:
        events.write({"event": event, **(payload or {})})

    emit("status", {"stage": "loading", "text": "loading the export"})
    model, tokenizer, meta = (loader or load_model)(str(request.get("model") or ""))
    emit("status", {"stage": "tokenizing", "text": "tokenizing the prompt"})
    ids, tokens, truncated = _tokenize(tokenizer, plan["prompt"])
    monitor = ActivationMonitor(model, max_layers=MAX_LAYERS, max_positions=MAX_POSITIONS)
    layers = plan["layers"] or list(monitor.default_layers())
    positions = plan["positions"] or [-1]
    if len(layers) > MAX_LAYERS:
        raise CaptureError(f"asked for {len(layers)} layers; the cap is {MAX_LAYERS}")
    if len(positions) > MAX_POSITIONS:
        raise CaptureError(f"asked for {len(positions)} positions; the cap is {MAX_POSITIONS}")
    emit(
        "status",
        {
            "stage": "capturing",
            "text": f"capturing {len(layers)} layers at {len(positions)} positions",
        },
    )
    with torch.no_grad():
        state = monitor.capture(ids, layers=layers, positions=positions)
    captured = sorted(state.states)
    vocab = int(getattr(getattr(model, "config", None), "vocab_size", 0) or 65536)
    check_capacity(
        len(state.positions),
        len(captured),
        vocab,
        plan["max_total_logits_mb"],
    )
    resolved_positions = [int(value) for value in state.positions]
    emit(
        "meta",
        {
            "job_id": request.get("job_id"),
            "prompt": plan["prompt"],
            "prompt_sha256": _token_sha256(plan["prompt"]),
            "tokens": len(tokens),
            "token_ids": tokens[-64:],
            "token_texts": _texts(tokenizer, tokens[-64:]),
            "prompt_truncated": truncated,
            "layers": captured,
            "positions": resolved_positions,
            "top_k": plan["top_k"],
            "vocab_size": vocab,
            "note": NOTE,
            **{key: value for key, value in meta.items() if key != "warning"},
            "warning": meta.get("warning"),
        },
    )

    emit("status", {"stage": "lens", "text": "reading the logit lens, one layer at a time"})
    report = logit_lens(
        model,
        state,
        tokenizer=tokenizer,
        top_k=plan["top_k"],
        max_logits_bytes=plan["max_logits_mb"] * 1024 * 1024,
        max_total_logits_bytes=plan["max_total_logits_mb"] * 1024 * 1024,
        progress=lambda layer, data: emit("layer", data.to_dict()),
    )
    emit(
        "final",
        {
            "final_top1": list(report.final_top1),
            "final_top1_text": list(report.final_top1_text),
            "positions": list(report.positions),
        },
    )

    last_index = len(resolved_positions) - 1
    target_token = plan["target_token"]
    if target_token is None:
        target_token = int(report.final_top1[last_index])
    jacobian_layer = _pick_layer(plan["jacobian_layer"], captured, middle=True)
    emit("status", {"stage": "jacobian", "text": f"one Jacobian row at layer {jacobian_layer}"})
    row = jacobian_row(
        model,
        state.input_ids,
        layer=jacobian_layer,
        target_token=target_token,
        position=resolved_positions[last_index],
    )
    emit("jacobian", row.to_dict())

    result: dict[str, Any] = {
        "job_id": request.get("job_id"),
        "meta": {
            "model": meta.get("model"),
            "model_folder": meta.get("model_folder"),
            "model_hash": meta.get("model_hash"),
            "precision": meta.get("precision"),
            "dtype": meta.get("dtype"),
            "warning": meta.get("warning"),
            "prompt_sha256": _token_sha256(plan["prompt"]),
            "layers": captured,
            "positions": resolved_positions,
            "note": NOTE,
        },
        "tokens": _texts(tokenizer, tokens[-64:]),
        "lens": report.to_dict(),
        "jacobian": row.to_dict(),
        "steer": None,
        "control": None,
    }

    steer = plan["steer"]
    if steer is not None:
        steer_layer = _pick_layer(steer["layer"], captured, middle=True)
        direction = row.gradient.detach()
        if steer_layer != jacobian_layer:
            emit(
                "status",
                {"stage": "jacobian", "text": f"a Jacobian row for layer {steer_layer} too"},
            )
            direction = jacobian_row(
                model,
                state.input_ids,
                layer=steer_layer,
                target_token=target_token,
                position=resolved_positions[last_index],
            ).gradient.detach()
        emit(
            "status",
            {
                "stage": "steering",
                "text": f"steering layer {steer_layer} at scale {steer['scale']}",
            },
        )
        steered = intervene(
            model,
            state.input_ids,
            layer=steer_layer,
            direction=direction,
            scale=steer["scale"],
            positions=resolved_positions[last_index],
            target_token=target_token,
            kind="steer",
            progress=lambda stage, data: emit("stage", data),
        )
        result["steer"] = steered.to_dict()
        emit("intervention", steered.to_dict())
        control = random_direction_control(
            model,
            state.input_ids,
            layer=steer_layer,
            reference_direction=direction,
            scale=steer["scale"],
            positions=resolved_positions[last_index],
            target_token=target_token,
            seed=int(steer["seed"]),
            progress=lambda stage, data: emit("stage", data),
        )
        result["control"] = control.to_dict()
        emit("intervention", control.to_dict())
        comparison = control_effect(steered, control)
        result["comparison"] = comparison
        emit("control", {"comparison": comparison})
        steered.release()
        control.release()

    elapsed = round(time.time() - started, 2)
    result_path = job_dir / "result.json"
    result["elapsed_s"] = elapsed
    result_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    emit("done", {"elapsed_s": elapsed, "events": events.count, "result_path": str(result_path)})
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one J-Space capture.")
    parser.add_argument("--job-dir", required=True, help="folder holding request.json")
    args = parser.parse_args(argv)
    job_dir = Path(args.job_dir)
    events = EventWriter(job_dir / "events.jsonl")
    if os.environ.get(CAPTURE_FLAG) != "1":
        events.write(
            {
                "event": "error",
                "message": (
                    f"refusing to run: set {CAPTURE_FLAG}=1 to load a model for a "
                    "capture. The console sets it; a normal training run does not."
                ),
            }
        )
        return 2
    try:
        capture(job_dir)
        return 0
    except Exception as exc:  # noqa: BLE001 - the page needs the message, not a traceback
        # ``config.resolve_model`` raises HTTPException; its ``detail`` is the
        # sentence a person should read, not "404: ...".
        message = str(getattr(exc, "detail", None) or exc)
        events.write(
            {
                "event": "error",
                "message": message,
                "type": type(exc).__name__,
                "traceback": traceback.format_exc()[-4000:],
            }
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
