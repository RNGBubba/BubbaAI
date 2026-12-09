"""Prove the no-Unsloth training path on this machine.

Loads an export in 4-bit, wraps every Linear with the hand-rolled LoRA, turns on
the model's per-block gradient checkpointing, then measures a real forward and
backward at each context length. No optimizer step is taken and nothing is
saved inside the export.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compat import patch_quantizer_parallel_plan  # noqa: E402
from lora import inject_lora, trainable_parameters  # noqa: E402
from train import chunked_loss  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app.config import require_verified_export  # noqa: E402

DEFAULT = PROJECT / "exports" / "bubba-1_785b-256k-non-moe"


def resolve_model(value: str) -> Path:
    aliases = {
        "non-moe": PROJECT / "exports" / "bubba-1_785b-256k-non-moe",
        "nonmoe": PROJECT / "exports" / "bubba-1_785b-256k-non-moe",
        "moe": PROJECT / "exports" / "bubba-1_785b-256k-with-moe",
        "with-moe": PROJECT / "exports" / "bubba-1_785b-256k-with-moe",
    }
    if value in aliases:
        return aliases[value].resolve()
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT / path
    return path.resolve()


def write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="non-moe")
    parser.add_argument("--seqs", default="512,1024,2048,4096")
    parser.add_argument("--mode", choices=("full", "fast", "core"), default="fast")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    args = parser.parse_args()
    out = Path(args.out)
    model_path = resolve_model(args.model)
    seqs = [int(part) for part in args.seqs.split(",") if part.strip().isdigit()]

    report: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": str(model_path),
        "model_name": model_path.name,
        "train_mode": args.mode,
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "contexts": [],
        "recommendation": "",
        "status": "started",
    }
    try:
        import bitsandbytes

        report["bnb"] = bitsandbytes.__version__
    except Exception:  # noqa: BLE001
        report["bnb"] = None

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        patch_quantizer_parallel_plan()
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available; 4-bit training needs an NVIDIA GPU")
        if not (model_path / "config.json").is_file():
            raise FileNotFoundError(f"export not found: {model_path}")
        verify_note = require_verified_export(
            model_path,
            allow_unverified=os.environ.get("TRAINWEBSITE_ALLOW_UNVERIFIED") == "1",
        )
        report["export_check"] = verify_note
        tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        load_started = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            trust_remote_code=True,
            dtype=torch.bfloat16,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            ),
            device_map={"": 0},
        )
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        if hasattr(model, "model"):
            model.model.gradient_checkpointing = True
        model.train()
        disabled: list[str] = []
        if args.mode == "core":
            model.model.bus.enabled = False
        elif args.mode == "fast":
            disabled = ["liquid", "recurrent"]
            model.model.bus.disabled.update(disabled)
        report["disabled_sidecars"] = disabled
        info = inject_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=0.05)
        report["load_seconds"] = round(time.perf_counter() - load_started, 1)
        report["trainable_params"] = sum(p.numel() for p in trainable_parameters(model))
        report["lora"] = info
        report["parameters"] = sum(p.numel() for p in model.parameters())
        report["checkpointing"] = bool(
            getattr(getattr(model, "model", None), "gradient_checkpointing", False)
        )
        print(
            json.dumps(
                {
                    k: report[k]
                    for k in ("model_name", "load_seconds", "trainable_params", "checkpointing")
                }
            )
        )

        for seq in seqs:
            item: dict[str, Any] = {"seq_len": seq, "ok": False}
            try:
                vocab = int(getattr(model.config, "vocab_size", 65536))
                generator = torch.Generator(device="cpu").manual_seed(3407)
                ids = torch.randint(
                    0, vocab, (1, seq + 1), generator=generator, dtype=torch.long
                ).to("cuda")
                input_ids = ids[:, :-1]
                labels = ids[:, 1:]
                torch.cuda.empty_cache()
                # First pass pays lazy CUDA/kernel setup; measure the second.
                for pass_index in (0, 1):
                    model.zero_grad(set_to_none=True)
                    if pass_index == 1:
                        torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    loss, _acc, count = chunked_loss(model, input_ids, labels, chunk=512)
                    loss.backward()
                    torch.cuda.synchronize()
                    seconds = time.perf_counter() - started
                    if pass_index == 0:
                        item["warmup_seconds"] = round(seconds, 2)
                        model.zero_grad(set_to_none=True)
                        del loss
                        continue
                    item.update(
                        ok=True,
                        loss=round(float(loss.detach().item()), 5),
                        finite=bool(torch.isfinite(loss).item()),
                        tokens=int(count),
                        seconds=round(seconds, 2),
                        peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                        tokens_per_s=round(count / max(seconds, 1e-6), 1),
                    )
                    model.zero_grad(set_to_none=True)
                    del loss
                del ids, input_ids, labels
            except torch.cuda.OutOfMemoryError as exc:
                item["error"] = "CUDA out of memory"
                item["detail"] = str(exc)[:300]
                torch.cuda.empty_cache()
            except Exception as exc:  # noqa: BLE001
                item["error"] = f"{type(exc).__name__}: {exc}"
                item["traceback"] = traceback.format_exc()[-2000:]
            report["contexts"].append(item)
            print(json.dumps(item))

        passed = [item["seq_len"] for item in report["contexts"] if item.get("ok")]
        failed = [item["seq_len"] for item in report["contexts"] if not item.get("ok")]
        report["max_context"] = max(passed) if passed else None
        report["status"] = "ok" if passed else "failed"
        if passed:
            best = max(passed)
            report["recommendation"] = f"Use seq_len {best} in {args.mode} mode on this GPU. " + (
                "4096 passed; start with a 100-step smoke before a long run."
                if best >= 4096
                else f"4096 did not fit ({', '.join(map(str, failed))}); use {best}."
            )
            if args.mode == "full":
                report["recommendation"] += (
                    " Full mode is launch-bound by the per-token liquid/recurrent sidecars; "
                    "fast mode skips them and is usually 5-10x quicker."
                )
        else:
            report["recommendation"] = (
                "No context passed; check the CUDA/bitsandbytes install and free VRAM."
            )
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001 - the report must always exist
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()[-4000:]
        report["recommendation"] = (
            "The no-Unsloth loader failed. Check that bitsandbytes imports, CUDA is visible, "
            "and the export folder still has config.json/modeling_bubba.py."
        )
        print(report["error"], file=sys.stderr)

    write(out, report)
    print(f"report: {out}")
    return 0 if report.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
