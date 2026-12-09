"""Verify the exported Bubba folder without training or optimizing anything.

Checks:
* required self-contained files and local shims;
* plain AutoTokenizer parity with the native tokenizer;
* plain AutoModel load and finite forward logits;
* scalar labels loss;
* tied input/output embeddings and generation input preparation;
* gradient-checkpointing enable/disable (no backward pass);
* bit-exact weights versus the native checkpoint and bit-exact closed logits.

The only subprocess runs the same forward check with no project path on
``sys.path``, proving the folder does not need the source tree.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch  # noqa: E402
from _bootstrap import ROOT  # noqa: E402


def _child_self_contained(model_dir: Path, dtype_name: str) -> dict:
    code = r"""
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path = %r
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype=getattr(torch, %r))
model.eval()
encoded = tokenizer("self contained export", return_tensors="pt", truncation=True, max_length=32)
with torch.no_grad():
    output = model(**encoded)
print(json.dumps({
    "logits_shape": list(output.logits.shape),
    "finite": bool(torch.isfinite(output.logits).all().item()),
    "tokenizer": type(tokenizer).__name__,
    "model": type(model).__name__,
}))
""" % (str(model_dir), dtype_name)  # noqa: UP031 - a code template, not a format string
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PYTHONNOUSERSITE"] = "1"
    temp_dir = Path(tempfile.mkdtemp(prefix="bubba-hf-selfcheck-", dir=ROOT / "exports"))
    try:
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=temp_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
    if completed.returncode != 0:
        raise RuntimeError(f"self-contained child failed: {completed.stderr[-2000:]}")
    return json.loads(completed.stdout.strip().splitlines()[-1])


def _load_native(source_checkpoint: str, dtype: torch.dtype, architecture: dict | None = None):
    from bubba.modeling import BubbaForCausalLM
    from bubba.modeling.architecture import ArchitectureSpec

    spec = ArchitectureSpec.from_dict(architecture) if architecture is not None else None
    if spec is not None and not spec.modules:
        native = BubbaForCausalLM.from_pretrained(source_checkpoint, architecture=spec)
    else:
        native = BubbaForCausalLM.from_pretrained(source_checkpoint)
    if spec is not None and spec.modules:
        keep = {module.name for module in spec.modules}
        bus = native.model.bus
        for name in reversed(bus.names):
            if name not in keep:
                index = bus.names.index(name)
                del bus.sidecars[index]
                del bus._names[index]
        native.model.architecture = spec
        bus.architecture = spec.name
    native = native.to(dtype=dtype)
    native.eval()
    return native


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(ROOT / "exports" / "bubba-154m-hf"))
    parser.add_argument("--dtype", choices=("auto", "float32", "bfloat16"), default="auto")
    parser.add_argument("--report", default=str(ROOT / "reports" / "hf" / "export_check.json"))
    args = parser.parse_args()
    model_dir = Path(args.model).resolve()
    manifest = json.loads((model_dir / "bubba_export.json").read_text(encoding="utf-8"))
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report: dict = {"model": str(model_dir), "checks": {}, "status": "started"}
    started = time.perf_counter()

    def check(name: str, ok: bool, **details) -> None:
        report["checks"][name] = {"ok": bool(ok), **details}
        if not ok:
            raise AssertionError(f"{name} failed: {details}")

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype_name = manifest.get("dtype", "float32") if args.dtype == "auto" else args.dtype
        dtype = getattr(torch, dtype_name)

        required = [
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "configuration_bubba.py",
            "modeling_bubba.py",
            "configs/architecture-release.json",
        ]
        missing = [name for name in required if not (model_dir / name).exists()]
        shards = sorted(model_dir.glob("*.safetensors"))
        check(
            "required_files",
            not missing and bool(shards),
            missing=missing,
            shards=[p.name for p in shards],
        )

        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        check(
            "config_contract",
            config.get("architectures") == ["BubbaHFForCausalLM"] and bool(config.get("auto_map")),
            architectures=config.get("architectures"),
            auto_map=config.get("auto_map"),
        )
        tokenizer_config = json.loads(
            (model_dir / "tokenizer_config.json").read_text(encoding="utf-8")
        )
        check(
            "unsloth_desktop_contract",
            config.get("transformers_version") == "5.5.4"
            and manifest.get("transformers_version") == "5.5.4"
            and "tokenizer_file" not in tokenizer_config
            and tokenizer_config.get("model_max_length") == config.get("max_position_embeddings"),
            config_transformers_version=config.get("transformers_version"),
            manifest_transformers_version=manifest.get("transformers_version"),
            tokenizer_has_tokenizer_file="tokenizer_file" in tokenizer_config,
            tokenizer_max_length=tokenizer_config.get("model_max_length"),
            model_max_length=config.get("max_position_embeddings"),
        )
        shim_text = "\n".join(
            (model_dir / name).read_text(encoding="utf-8")
            for name in ("configuration_bubba.py", "modeling_bubba.py")
        )
        check(
            "self_contained_shims",
            "from bubba" not in shim_text and "import bubba" not in shim_text,
            shims=["configuration_bubba.py", "modeling_bubba.py"],
        )

        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        check("auto_tokenizer", tokenizer.is_fast, tokenizer=type(tokenizer).__name__)
        from bubba.tokenizer import BubbaTokenizer

        native_tokenizer = BubbaTokenizer.load(manifest["tokenizer"])
        samples = [
            "The quick brown fox jumps over the lazy dog.",
            "def forward(self, x):\n    return x + 1\n",
            "Memory pass integrity: PASS",
        ]
        parity = []
        for text in samples:
            hf_ids = tokenizer(text, add_special_tokens=False).input_ids
            native_ids = native_tokenizer.encode(text, add_special_tokens=False)
            parity.append(
                {"text": text, "hf": hf_ids, "native": native_ids, "equal": hf_ids == native_ids}
            )
        check("tokenizer_parity", all(item["equal"] for item in parity), samples=parity)
        tokenizer_vocab = len(tokenizer)
        model_vocab = int(config.get("vocab_size", 0))
        check(
            "tokenizer_vocab_within_model",
            tokenizer_vocab <= model_vocab,
            tokenizer_vocab=tokenizer_vocab,
            model_vocab=model_vocab,
            exact=tokenizer_vocab == model_vocab,
        )

        model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, dtype=dtype)
        model.eval()
        check(
            "auto_model",
            model.__class__.__name__ == "BubbaHFForCausalLM",
            class_name=model.__class__.__name__,
        )
        expected_families = set(config.get("bubba_families", []))
        loaded_families = set(model.model.bus.names)
        check(
            "bus_gate_state",
            model.model.bus.open_count == len(expected_families)
            and loaded_families == expected_families,
            open_count=model.model.bus.open_count,
            expected_families=sorted(expected_families),
            loaded_families=sorted(loaded_families),
        )
        if model.num_parameters() < 500_000_000:
            from transformers import AutoConfig

            fresh = model.__class__(AutoConfig.from_pretrained(model_dir, trust_remote_code=True))
            fresh.eval()
            check(
                "config_built_gate_state",
                fresh.model.bus.open_count == len(expected_families),
                open_count=fresh.model.bus.open_count,
                expected=len(expected_families),
            )
            del fresh
        generation_file = json.loads(
            (model_dir / "generation_config.json").read_text(encoding="utf-8")
        )
        check(
            "generation_config_loaded",
            model.generation_config.eos_token_id == generation_file["eos_token_id"]
            and model.generation_config.pad_token_id == generation_file["pad_token_id"],
            eos_token_id=model.generation_config.eos_token_id,
            pad_token_id=model.generation_config.pad_token_id,
        )
        check("finite_weights", all(torch.isfinite(p).all().item() for p in model.parameters()))

        encoded = tokenizer(
            "The architecture is a clean-room hybrid decoder.",
            return_tensors="pt",
            truncation=True,
            max_length=64,
        )
        ids = encoded["input_ids"]
        mask = encoded["attention_mask"]
        with torch.no_grad():
            plain = model(input_ids=ids, attention_mask=mask)
            labelled = model(input_ids=ids, attention_mask=mask, labels=ids)
        expected_shape = [1, ids.shape[1], model.config.vocab_size]
        check(
            "forward_logits",
            list(plain.logits.shape) == expected_shape
            and bool(torch.isfinite(plain.logits).all().item()),
            shape=list(plain.logits.shape),
            expected=expected_shape,
        )
        with torch.no_grad():
            last_only = model(input_ids=ids, num_logits_to_keep=1)
        check("bounded_logits", last_only.logits.shape[1] == 1, shape=list(last_only.logits.shape))
        check(
            "labels_loss",
            labelled.loss is not None
            and labelled.loss.dim() == 0
            and bool(torch.isfinite(labelled.loss).item()),
            loss=float(labelled.loss) if labelled.loss is not None else None,
        )

        input_embeddings = model.get_input_embeddings()
        output_embeddings = model.get_output_embeddings()
        check(
            "tied_embeddings",
            input_embeddings is output_embeddings
            and input_embeddings.weight is output_embeddings.weight,
            input=type(input_embeddings).__name__,
            output=type(output_embeddings).__name__,
        )
        before = input_embeddings.weight.detach().clone()
        model.tie_weights()
        check("tie_weights_call", torch.equal(before, model.get_input_embeddings().weight))

        generation_inputs = model.prepare_inputs_for_generation(ids, attention_mask=mask)
        check(
            "prepare_inputs_for_generation",
            generation_inputs.get("input_ids") is ids
            and generation_inputs.get("attention_mask") is mask
            and generation_inputs.get("use_cache") is False,
            keys=sorted(generation_inputs),
        )
        model.gradient_checkpointing_enable()
        checkpointing_on = bool(model.model.gradient_checkpointing)
        model.gradient_checkpointing_disable()
        checkpointing_off = not bool(model.model.gradient_checkpointing)
        check(
            "gradient_checkpointing_toggle",
            checkpointing_on and checkpointing_off,
            enabled=checkpointing_on,
            disabled=checkpointing_off,
        )
        model.generation_config.use_cache = False
        generated = model.generate(ids, max_new_tokens=1, do_sample=False)
        check(
            "generation_step", generated.shape[1] == ids.shape[1] + 1, shape=list(generated.shape)
        )

        source_checkpoint = manifest.get("source_checkpoint")
        if source_checkpoint and Path(source_checkpoint).exists():
            native = _load_native(
                source_checkpoint, dtype=dtype, architecture=config.get("architecture")
            )
            gate_state = manifest.get("gates_state")
            if gate_state:
                native.model.bus.load_state(gate_state)
            if not manifest.get("families"):
                native.model.bus.close_all()
            native_state = native.state_dict()
            hf_state = model.state_dict()
            check(
                "state_dict_keys",
                set(native_state) == set(hf_state),
                missing=sorted(set(native_state) - set(hf_state))[:10],
                unexpected=sorted(set(hf_state) - set(native_state))[:10],
            )
            unequal = [
                key
                for key, value in native_state.items()
                if key not in hf_state or not torch.equal(value, hf_state[key])
            ]
            check("state_dict_bit_exact", not unequal, unequal=unequal[:10])
            with torch.no_grad():
                native_logits = native(ids)
                hf_logits = model(input_ids=ids).logits
            check(
                "closed_or_selected_logits_bit_exact",
                torch.equal(native_logits, hf_logits),
                max_abs_diff=float((native_logits - hf_logits).abs().max().item()),
            )
            report["native_checkpoint"] = source_checkpoint
        else:
            report["checks"]["state_dict_bit_exact"] = {
                "ok": None,
                "skipped": "no native checkpoint (preset export)",
            }

        child = _child_self_contained(model_dir, dtype_name)
        check(
            "self_contained_child_load",
            child.get("finite") and child.get("logits_shape", [0, 0, 0])[0] == 1,
            child=child,
        )
        report["dtype"] = dtype_name
        report["status"] = "ok"
    except Exception as exc:  # noqa: BLE001 - report the verification result
        import traceback

        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()[-4000:]
    report["wall_seconds"] = round(time.perf_counter() - started, 3)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
