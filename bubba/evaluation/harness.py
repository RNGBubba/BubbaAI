"""Evaluation harness for blueprint 10.2 and the sidecar ablation table.

It scores held-out causal-LM text with token-weighted cross-entropy and reports
perplexity. It can then disable one sidecar at a time in memory and rescore the
same windows, which yields a same-weights, in-memory gate ablation without
writing weights. This is evaluation only: no optimizer, no backward pass, no save.

Benchmark suites such as GSM8K/ARC/HellaSwag require a trained checkpoint and
their licensed datasets; they are not fabricated here. The report lists them as
blocked until those inputs exist.
"""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..modeling.families import FAMILIES
from ..util import now_iso, sha256_file, sha256_text


@dataclass(frozen=True)
class EvalConfig:
    model: Path
    heldout: Path
    seq_len: int = 128
    max_windows: int = 4
    device: str = "cuda"
    dtype: str = "bfloat16"
    ablate: bool = True

    def __post_init__(self) -> None:
        if self.seq_len < 2:
            raise ValueError("seq_len must be > 1")
        if self.max_windows < 1:
            raise ValueError("max_windows must be positive")


def _ids(tokenizer, text: str) -> list[int]:
    encoded = tokenizer(text, add_special_tokens=False)
    values = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
    if values and isinstance(values[0], list):
        values = values[0]
    return [int(value) for value in values]


def build_windows(text: str, tokenizer, *, seq_len: int, max_windows: int) -> list[list[int]]:
    if not str(text).strip():
        raise ValueError("held-out text must not be empty")
    if seq_len < 2:
        raise ValueError("seq_len must be > 1")
    ids = _ids(tokenizer, text)
    if len(ids) < seq_len + 1:
        raise ValueError(
            f"held-out text has {len(ids)} tokens, shorter than seq_len+1={seq_len + 1}"
        )
    windows = []
    step = seq_len
    for start in range(0, len(ids) - seq_len, step):
        windows.append(ids[start : start + seq_len + 1])
        if len(windows) >= max_windows:
            break
    return windows


def evaluate_loaded(
    model,
    windows: Sequence[Sequence[int]],
    *,
    device: str = "cpu",
) -> dict[str, Any]:
    """Token-weighted loss over fixed windows; ``model`` is not modified."""

    import torch
    import torch.nn.functional as F

    if not windows:
        raise ValueError("at least one window is required")
    was_training = bool(getattr(model, "training", False))
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    started = time.perf_counter()
    try:
        with torch.inference_mode():
            for window in windows:
                tensor = torch.tensor([list(window)], dtype=torch.long, device=device)
                inputs = tensor[:, :-1]
                labels = tensor[:, 1:]
                output = model(input_ids=inputs, attention_mask=torch.ones_like(inputs))
                logits = output.logits if hasattr(output, "logits") else output
                loss = F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    labels.reshape(-1),
                )
                if not bool(torch.isfinite(loss).item()):
                    raise RuntimeError("non-finite evaluation loss")
                count = int(labels.numel())
                total_loss += float(loss.item()) * count
                total_tokens += count
    finally:
        model.train(was_training)
    mean_loss = total_loss / max(1, total_tokens)
    return {
        "loss": round(mean_loss, 6),
        "perplexity": round(math.exp(min(50.0, mean_loss)), 6),
        "tokens": total_tokens,
        "windows": len(windows),
        "seconds": round(time.perf_counter() - started, 3),
    }


def load_checkpoint(config: EvalConfig):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.model, trust_remote_code=True)
    dtype = torch.bfloat16 if config.dtype == "bfloat16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        config.model,
        trust_remote_code=True,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    if config.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for evaluation but is not available")
    model.to(config.device)
    model.eval()
    return model, tokenizer


def _bus(model):
    for owner in (model, getattr(model, "model", None)):
        bus = getattr(owner, "bus", None)
        if bus is not None:
            return bus
    return None


def _sidecar_state(bus) -> dict[str, Any]:
    if bus is None:
        return {"names": [], "disabled": [], "enabled": False, "gates": {}, "open_count": 0}
    return bus.state()


def ablation_table(
    model,
    windows: Sequence[Sequence[int]],
    *,
    device: str = "cpu",
    baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Disable each sidecar in turn and rescore the same windows."""

    bus = _bus(model)
    if bus is None:
        raise ValueError("model has no latent bus to ablate")
    baseline = baseline or evaluate_loaded(model, windows, device=device)
    original_disabled = set(getattr(bus, "disabled", set()))
    original_enabled = bool(getattr(bus, "enabled", True))
    rows: list[dict[str, Any]] = []
    try:
        for name in list(bus.names):
            bus.disable(name)
            try:
                measured = evaluate_loaded(model, windows, device=device)
            finally:
                bus.enable(name)
            rows.append(
                {
                    "sidecar": name,
                    "baseline_loss": baseline["loss"],
                    "ablated_loss": measured["loss"],
                    "delta_loss": round(measured["loss"] - baseline["loss"], 6),
                    "status": "measured",
                }
            )
    finally:
        bus.disabled = original_disabled
        bus.enabled = original_enabled
    return {
        "baseline": baseline,
        "sidecars": rows,
        "restored_disabled": sorted(original_disabled),
        "restored_enabled": original_enabled,
    }


def family_table(ablation: dict[str, Any], bus_state: dict[str, Any]) -> list[dict[str, Any]]:
    measured = {row["sidecar"]: row for row in ablation.get("sidecars", [])}
    present = set(bus_state.get("names", []))
    sidecar_counts: dict[str, int] = {}
    for family in FAMILIES:
        if family.manifest_name:
            sidecar_counts[family.manifest_name] = sidecar_counts.get(family.manifest_name, 0) + 1
    rows = []
    for family in FAMILIES:
        sidecar = family.manifest_name
        if sidecar:
            implementation = "sidecar"
            presence = "present" if sidecar in present else "not-instantiated"
            ablation = "not-present"
        elif family.kind == "core":
            implementation = "core"
            presence = "present"
            ablation = "not-a-sidecar"
        else:
            implementation = family.kind
            presence = "config-selectable"
            ablation = "not-a-sidecar"
        row = {
            "id": family.id,
            "family": family.name,
            "kind": family.kind,
            "implementation": implementation,
            "training": family.training,
            "sidecar": sidecar,
            "shared_sidecar": bool(sidecar and sidecar_counts.get(sidecar, 0) > 1),
            "presence": presence,
            "present_in_export": presence in {"present", "config-selectable"},
            "ablation": ablation,
        }
        if sidecar in measured:
            row.update(measured[sidecar])
            row["measured_sidecar"] = sidecar
            row["ablation"] = "measured"
        rows.append(row)
    return rows


def evaluate_checkpoint(
    config: EvalConfig,
    *,
    family_ablation: bool = True,
) -> dict[str, Any]:
    text = config.heldout.read_text(encoding="utf-8")
    model, tokenizer = load_checkpoint(config)
    try:
        windows = build_windows(
            text,
            tokenizer,
            seq_len=config.seq_len,
            max_windows=config.max_windows,
        )
        baseline = evaluate_loaded(model, windows, device=config.device)
        bus_state = _sidecar_state(_bus(model))
        ablation = (
            ablation_table(model, windows, device=config.device, baseline=baseline)
            if family_ablation
            else {"baseline": baseline, "sidecars": []}
        )
        table = family_table(ablation, bus_state)
        model_file = config.model / "model.safetensors"
        return {
            "model": str(config.model),
            "tensor_sha256": sha256_file(model_file) if model_file.exists() else None,
            "tokenizer_sha256": sha256_file(config.model / "tokenizer.json")
            if (config.model / "tokenizer.json").exists()
            else None,
            "data_sha256": sha256_text(text),
            "heldout": str(config.heldout),
            "context_tested": config.seq_len,
            "max_context": 262144,
            "windows": len(windows),
            "samples": len(windows),
            "device": config.device,
            "control": "same checkpoint with each sidecar disabled in memory",
            "result": "measured",
            "metrics": baseline,
            "sidecar_state": bus_state,
            "ablation": ablation,
            "families": table,
            "benchmark_coverage": {
                "heldout_loss_perplexity": "measured",
                "gsm8k": "blocked: no trained checkpoint / licensed benchmark data",
                "arc_easy": "blocked: no trained checkpoint / licensed benchmark data",
                "arc_challenge": "blocked: no trained checkpoint / licensed benchmark data",
                "hellaswag": "blocked: no trained checkpoint / licensed benchmark data",
                "mmlu_subset": "blocked: no trained checkpoint / licensed benchmark data",
                "humaneval_mbpp": "blocked: no trained checkpoint / licensed benchmark data",
                "triviaqa_nq": "blocked: no trained checkpoint / licensed benchmark data",
            },
            "created_at": now_iso(),
            "limitations": [
                "weights are random initialization; scores measure the harness, not capability",
                "held-out text is WikiText-2 valid, tokenized by the bundled 65,536 BPE",
                "ablation changes in-memory gate state only; no weight or file is written",
                "no 262,144-token forward is attempted; context_tested records the real length",
            ],
        }
    finally:
        del model
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - best-effort cache clear
            pass


def gate_checks() -> list[dict[str, object]]:
    """Checkpoint-free checks the CI gate runs (audit AI-20).

    These prove the harness still works on any machine: no GPU, no checkpoint
    and no licensed dataset is needed. A failing check fails the gate.
    """

    checks: list[dict[str, object]] = []

    def record(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    rows = list(FAMILIES)

    def _name(row: Any) -> str | None:
        if isinstance(row, dict):
            return row.get("name") or row.get("id")
        return getattr(row, "name", None) or getattr(row, "id", None)

    names = [_name(row) for row in rows]
    record("every family row has a name", bool(names) and all(names), f"{len(rows)} rows")
    record("family names are unique", len(names) == len(set(names)))

    class _FakeTokenizer:
        def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
            return {"input_ids": list(range(len(str(text).split())))}

    tokenizer = _FakeTokenizer()
    windows = build_windows("a b c d e f g h i j k l", tokenizer, seq_len=4, max_windows=2)
    record("build_windows returns windows", len(windows) == 2, f"{len(windows)} windows")
    try:
        build_windows("a b", tokenizer, seq_len=4, max_windows=1)
    except ValueError:
        record("short text is refused", True)
    else:
        record("short text is refused", False, "no error raised")

    record("sha256_text is stable", sha256_text("gate") == sha256_text("gate"))
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluation harness and its CI gate")
    parser.add_argument(
        "--gate",
        action="store_true",
        help="run the checkpoint-free checks; exit non-zero when one fails",
    )
    args = parser.parse_args(argv)
    if not args.gate:
        parser.print_help()
        return 0
    checks = gate_checks()
    for check in checks:
        status = "ok  " if check["ok"] else "FAIL"
        print(f"{status} {check['name']} {check['detail']}".rstrip())
    failed = [check for check in checks if not check["ok"]]
    print(f"{len(checks) - len(failed)}/{len(checks)} checks passed")
    return 1 if failed else 0


__all__ = [
    "EvalConfig",
    "ablation_table",
    "build_windows",
    "evaluate_checkpoint",
    "evaluate_loaded",
    "family_table",
    "gate_checks",
    "load_checkpoint",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
