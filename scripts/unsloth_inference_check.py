"""Inference-only proof that Unsloth can load the export with a LoRA adapter.

This script deliberately contains no Trainer, optimizer, backward pass, epoch or
step loop. It attaches a fresh adapter in memory, runs one ``no_grad`` forward,
checks finite logits, and exits without saving anything.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(ROOT / "exports" / "bubba-154m-hf"))
    parser.add_argument(
        "--text", default="The Bubba decoder is a clean-room hybrid language model."
    )
    parser.add_argument("--max-seq-length", type=int, default=64)
    parser.add_argument("--seq-length", type=int, default=0)
    parser.add_argument("--logits-to-keep", type=int, default=0)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument(
        "--target-modules",
        choices=("auto", "attention", "all-linear"),
        default="auto",
        help="auto uses the model's Unsloth hook (all Linears); attention is the old narrow baseline",
    )
    parser.add_argument("--report", default=str(ROOT / "reports" / "unsloth" / "inference.json"))
    args = parser.parse_args()

    os.environ.setdefault("UNSLOTH_QUIET", "1")
    os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "model": args.model,
        "load_in_4bit": True,
        "max_seq_length": args.max_seq_length,
        "status": "started",
        "training": False,
    }
    started = time.perf_counter()
    try:
        import torch
        import unsloth  # must precede transformers/peft for its patches
        from transformers import AutoTokenizer
        from unsloth import FastModel

        report["unsloth"] = getattr(unsloth, "__version__", "unknown")
        report["torch"] = torch.__version__
        report["cuda"] = torch.cuda.is_available()
        report["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        encoded = tokenizer(
            args.text, return_tensors="pt", truncation=True, max_length=args.max_seq_length
        )
        input_ids = encoded["input_ids"]
        if args.seq_length > 0:
            repeats = (args.seq_length + input_ids.shape[1] - 1) // input_ids.shape[1]
            input_ids = input_ids.repeat(1, repeats)[:, : args.seq_length]
        attention_mask = torch.ones_like(input_ids)
        report["input_shape"] = list(input_ids.shape)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        load_started = time.perf_counter()
        model, loaded_tokenizer = FastModel.from_pretrained(
            args.model,
            max_seq_length=args.max_seq_length,
            load_in_4bit=True,
            dtype=torch.bfloat16,
            trust_remote_code=True,
            use_gradient_checkpointing=False,
        )
        report["load_seconds"] = round(time.perf_counter() - load_started, 3)
        report["call"] = "FastModel.from_pretrained(load_in_4bit=True, dtype=torch.bfloat16)"
        report["tokenizer_class"] = type(loaded_tokenizer).__name__
        peft_kwargs: dict = {
            "r": args.lora_r,
            "lora_alpha": args.lora_r * 2,
            "lora_dropout": 0.0,
            "use_gradient_checkpointing": False,
            "random_state": 3407,
        }
        if args.target_modules == "attention":
            peft_kwargs["target_modules"] = [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ]
        elif args.target_modules == "all-linear":
            peft_kwargs["target_modules"] = "all-linear"
        model = FastModel.get_peft_model(model, **peft_kwargs)
        report["target_modules"] = args.target_modules
        report["peft_call"] = (
            f"FastModel.get_peft_model(r={args.lora_r}, target_modules={args.target_modules!r})"
        )
        trainable_named = [
            (name, parameter)
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        report["trainable_parameters"] = sum(p.numel() for _, p in trainable_named)
        report["total_parameters"] = sum(p.numel() for p in model.parameters())
        report["sidecar_trainable_parameters"] = sum(
            p.numel() for name, p in trainable_named if "bus.sidecars" in name
        )
        report["sidecar_trainable_tensors"] = sum(
            1 for name, _ in trainable_named if "bus.sidecars" in name
        )
        report["moe_router_parameters"] = sum(
            p.numel() for name, p in model.named_parameters() if ".router" in name
        )
        report["moe_trainable_parameters"] = sum(
            p.numel() for name, p in trainable_named if ".router" in name or ".experts." in name
        )
        coverage_ok = args.target_modules == "attention" or (
            report["sidecar_trainable_parameters"] > 0
            and (report["moe_router_parameters"] == 0 or report["moe_trainable_parameters"] > 0)
        )
        report["lora_coverage_ok"] = coverage_ok
        model.eval()
        device = next(model.parameters()).device
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        with torch.no_grad():
            extra = {"num_logits_to_keep": args.logits_to_keep} if args.logits_to_keep else {}
            output = model(input_ids=input_ids, attention_mask=attention_mask, **extra)
        logits = output.logits if hasattr(output, "logits") else output
        report["logits_shape"] = list(logits.shape)
        report["logits_finite"] = bool(torch.isfinite(logits).all().item())
        report["logits_dtype"] = str(logits.dtype)
        report["peak_vram_gb"] = (
            round(torch.cuda.max_memory_allocated() / 1024**3, 3)
            if torch.cuda.is_available()
            else 0.0
        )
        kept = args.logits_to_keep or input_ids.shape[1]
        report["logits_to_keep"] = args.logits_to_keep or None
        report["expected_shape"] = [1, kept, model.config.vocab_size]
        report["status"] = (
            "ok"
            if (
                report["logits_finite"]
                and report["logits_shape"] == report["expected_shape"]
                and coverage_ok
            )
            else "failed"
        )
        if report["status"] != "ok":
            report["error"] = "logits shape or finiteness check failed"
    except Exception as exc:  # noqa: BLE001 - report the compatibility result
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
