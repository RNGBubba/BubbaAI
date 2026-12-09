"""Prove the Unsloth training contract with one disposable backward pass.

This is not training: there is no optimizer, scheduler, epoch, step loop,
weight update, checkpoint or saved artifact. It loads the export exactly as
Unsloth Desktop does (4-bit FastModel + fresh LoRA + gradient checkpointing),
runs one labelled forward, calls ``loss.backward()`` and asserts that finite
non-zero gradients reach attention, every open sidecar and, when present, the
MoE router/experts. The process exits and the adapter is discarded.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _grad_summary(named_parameters) -> dict:
    tensors = 0
    non_zero = 0
    finite = True
    total = 0.0
    for _name, parameter in named_parameters:
        if parameter.grad is None:
            continue
        tensors += 1
        grad = parameter.grad
        if not bool(grad.isfinite().all().item()):
            finite = False
        value = float(grad.abs().sum().item())
        if value > 0:
            non_zero += 1
        total += value
    return {
        "grad_tensors": tensors,
        "non_zero_grad_tensors": non_zero,
        "finite": finite,
        "abs_sum": total,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--seq-length", type=int, default=16)
    parser.add_argument("--lora-r", type=int, default=8)
    args = parser.parse_args()
    os.environ.setdefault("UNSLOTH_QUIET", "1")
    os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "model": args.model,
        "training": False,
        "gradient_smoke": True,
        "optimizer": False,
        "weight_update": False,
        "saved": False,
        "load_in_4bit": True,
        "max_seq_length": args.max_seq_length,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_r * 2,
        "lora_dropout": 0.0,
        "gradient_checkpointing": "unsloth",
        "trust_remote_code": True,
        "precision": "bfloat16",
        "status": "started",
    }
    started = time.perf_counter()
    try:
        import torch
        import unsloth  # must precede transformers/peft
        from transformers import AutoTokenizer
        from unsloth import FastModel

        tokenizer = AutoTokenizer.from_pretrained(args.model)
        text = "The Bubba decoder learns from labels and a causal language-model loss."
        encoded = tokenizer(
            text, return_tensors="pt", truncation=True, max_length=args.max_seq_length
        )
        input_ids = encoded["input_ids"]
        repeats = max(1, (args.seq_length + input_ids.shape[1] - 1) // input_ids.shape[1])
        input_ids = input_ids.repeat(1, repeats)[:, : args.seq_length]
        attention_mask = torch.ones_like(input_ids)
        labels = input_ids.clone()
        report["input_shape"] = list(input_ids.shape)
        report["unsloth"] = getattr(unsloth, "__version__", "unknown")
        report["torch"] = torch.__version__
        report["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        model, _ = FastModel.from_pretrained(
            args.model,
            max_seq_length=args.max_seq_length,
            load_in_4bit=True,
            dtype=torch.bfloat16,
            trust_remote_code=True,
            use_gradient_checkpointing="unsloth",
        )
        model = FastModel.get_peft_model(
            model,
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.0,
            use_gradient_checkpointing="unsloth",
            random_state=3407,
        )
        model.train()
        device = next(model.parameters()).device
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        loss = output.loss
        report["loss"] = float(loss.detach().cpu())
        report["loss_finite"] = bool(torch.isfinite(loss).item())
        if not report["loss_finite"]:
            raise RuntimeError("loss is not finite")
        loss.backward()
        report["backward"] = True
        named = list(model.named_parameters())
        trainable = [(name, p) for name, p in named if p.requires_grad]
        report["trainable_parameters"] = sum(p.numel() for _, p in trainable)
        report["gradient_all"] = _grad_summary(trainable)
        attention = [
            (n, p)
            for n, p in trainable
            if any(k in n for k in (".q_proj", ".k_proj", ".v_proj", ".o_proj"))
        ]
        sidecar = [(n, p) for n, p in trainable if "bus.sidecars" in n]
        moe = [(n, p) for n, p in trainable if ".router" in n or ".experts." in n]
        report["gradient_attention"] = _grad_summary(attention)
        report["gradient_sidecar"] = _grad_summary(sidecar)
        report["gradient_moe"] = _grad_summary(moe)
        report["moe_present"] = any(".router" in n or ".experts." in n for n, _ in named)
        report["peak_vram_gb"] = (
            round(torch.cuda.max_memory_allocated() / 1024**3, 3)
            if torch.cuda.is_available()
            else 0.0
        )
        checks = {
            "loss_finite": report["loss_finite"],
            "attention_gradients": report["gradient_attention"]["non_zero_grad_tensors"] > 0,
            "sidecar_gradients": report["gradient_sidecar"]["non_zero_grad_tensors"] > 0,
            "all_finite": report["gradient_all"]["finite"],
        }
        if report["moe_present"]:
            checks["moe_gradients"] = report["gradient_moe"]["non_zero_grad_tensors"] > 0
        report["checks"] = checks
        report["status"] = "ok" if all(checks.values()) else "failed"
        if report["status"] != "ok":
            report["error"] = "one or more gradient checks failed"
    except Exception as exc:  # noqa: BLE001 - report compatibility
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        import traceback

        report["traceback"] = traceback.format_exc()[-4000:]
    report["wall_seconds"] = round(time.perf_counter() - started, 3)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
