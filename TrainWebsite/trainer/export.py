#!/usr/bin/env python
"""Export a TrainWebsite LoRA checkpoint.

Two outputs:

``merged``
    The full Bubba export with the LoRA deltas folded into bf16 weights. Every
    sidecar and MoE tensor is preserved, so this is the faithful model.

``gguf``
    A **core-only** GGUF. llama.cpp has no Bubba architecture: it cannot express
    the gated bus, the nine sidecars or MoE/LatentMoE. The export therefore
    remaps the 36 dense blocks to a Llama-format state dict and drops every
    ``model.bus.*`` tensor. The file runs in llama.cpp/Ollama/LM Studio, but its
    outputs differ from the full export. The manifest says so explicitly.

The exporter never writes inside ``../exports``. Generated files live under
``TrainWebsite/exports/<run_id>/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app.config import require_verified_export  # noqa: E402

EXPORTS = ROOT / "exports"
RUNS = ROOT / "runs"
LLAMA_CPP = ROOT / "tools" / "llama.cpp"

TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "special_tokens_map.json",
)
CODE_FILES = ("configuration_bubba.py", "modeling_bubba.py")

# Exactly the tensors a LlamaForCausalLM needs. Everything else is dropped and
# reported. 36 layers x 9 tensors + embedding + final norm = 326.
CORE_TENSOR = re.compile(
    r"(?:"
    r"model\.embed_tokens\.weight"
    r"|model\.norm\.weight"
    r"|model\.layers\.\d+\.(?:input_layernorm|post_attention_layernorm)\.weight"
    r"|model\.layers\.\d+\.self_attn\.(?:q_proj|k_proj|v_proj|o_proj)\.weight"
    r"|model\.layers\.\d+\.mlp\.(?:gate_proj|up_proj|down_proj)\.weight"
    r")"
)
EXPECTED_CORE_TENSORS = 36 * 9 + 2

QUANT_TARGET = {
    "q4_k_m": "Q4_K_M",
    "q5_k_m": "Q5_K_M",
    "q8_0": "Q8_0",
    "bf16": None,
}


class ExportError(RuntimeError):
    """A user-actionable export failure."""


def log(message: str) -> None:
    print(f"[export] {message}", flush=True)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def human_bytes(value: int) -> str:
    size = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


def resolve_run_dir(raw: str) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        # Accept both `runs/<id>` from TrainWebsite and `TrainWebsite/runs/<id>`
        # from the project root.
        direct = (Path.cwd() / path).resolve()
        path = direct if direct.is_dir() else (ROOT / path).resolve()
    path = path.resolve()
    if not path.is_dir():
        raise ExportError(f"run directory not found: {path}")
    if not inside(path, RUNS):
        raise ExportError(f"run directory must live under {RUNS}: {path}")
    return path


def resolve_checkpoint(run_dir: Path, raw: str | None) -> Path:
    root = (run_dir / "checkpoints").resolve()
    if raw is None:
        candidates = []
        for item in sorted(root.glob("step_*")):
            resolved = item.resolve()
            # A junction/symlink must not smuggle another run's adapter in.
            if not resolved.is_relative_to(root):
                continue
            if (resolved / "adapter.safetensors").is_file() and (
                resolved / "adapter.json"
            ).is_file():
                candidates.append(resolved)
        if not candidates:
            raise ExportError(f"no adapter checkpoints in {root}; train first")
        return candidates[-1]

    text = str(raw)
    path = Path(text).expanduser()
    if text.isdigit():
        path = root / f"step_{int(text):06d}"
    elif not path.is_absolute():
        direct = (Path.cwd() / path).resolve()
        path = direct if direct.is_dir() else (root / text).resolve()
    path = path.resolve()
    # An adapter from another run would silently merge the wrong weights under
    # this run's name. Only this run's own checkpoint directory is valid.
    if not path.is_relative_to(root):
        raise ExportError(f"checkpoint must be inside {root}, got {path}")
    if not path.is_dir():
        raise ExportError(f"checkpoint not found: {path}")
    for name in ("adapter.safetensors", "adapter.json"):
        if not (path / name).is_file():
            raise ExportError(f"checkpoint {path} is missing {name}")
    return path


def load_adapter(checkpoint: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]], float]:
    from safetensors.torch import load_file

    meta = read_json(checkpoint / "adapter.json")
    tensors = load_file(str(checkpoint / "adapter.safetensors"), device="cpu")
    modules: dict[str, dict[str, Any]] = {}
    for key, tensor in tensors.items():
        if key.startswith("A::"):
            modules.setdefault(key[3:], {})["A"] = tensor
        elif key.startswith("B::"):
            modules.setdefault(key[3:], {})["B"] = tensor
        else:
            raise ExportError(f"unexpected adapter tensor key: {key}")

    rank = int(meta.get("r") or 0)
    alpha = float(meta.get("alpha") or 0.0)
    if rank <= 0:
        raise ExportError("adapter.json is missing a positive r")
    scaling = float(meta.get("scaling") or (alpha / rank if alpha else 1.0))

    for name, pair in modules.items():
        if "A" not in pair or "B" not in pair:
            raise ExportError(f"adapter module {name} is missing A or B")
        a, b = pair["A"], pair["B"]
        if a.dim() != 2 or b.dim() != 2:
            raise ExportError(f"adapter module {name} is not a 2-D low-rank pair")
        if a.shape[0] != rank or b.shape[1] != rank:
            raise ExportError(
                f"adapter module {name} rank mismatch: A{a.shape} B{b.shape} r={rank}"
            )
    if not modules:
        raise ExportError("adapter.safetensors contains no A::/B:: tensors")
    return meta, modules, scaling


def resolve_base_model(meta: dict[str, Any], run_config: dict[str, Any]) -> Path:
    candidates: list[str] = []
    if meta.get("base_model"):
        candidates.append(str(meta["base_model"]))
    if run_config.get("model_path"):
        candidates.append(str(run_config["model_path"]))
    model = str(run_config.get("model") or "")
    if model in {"non-moe", "non_moe", "nonmoe"}:
        candidates.append("exports/bubba-1_785b-256k-non-moe")
    elif model in {"moe", "with-moe", "with_moe"}:
        candidates.append("exports/bubba-1_785b-256k-with-moe")
    elif model:
        candidates.append(f"exports/{model}")

    for candidate in candidates:
        path = Path(candidate).expanduser()
        if not path.is_absolute():
            path = (PROJECT / path).resolve()
        else:
            path = path.resolve()
        if (path / "model.safetensors").is_file():
            if not inside(path, PROJECT / "exports"):
                raise ExportError(f"base model must live under {PROJECT / 'exports'}: {path}")
            return path
    raise ExportError(
        "could not resolve the base export; adapter.json needs base_model "
        "or the run config needs model_path"
    )


def load_base_model(path: Path):
    import torch
    from transformers import AutoModelForCausalLM

    # The base export runs its own Python (trust_remote_code), so verify it.
    verify_note = require_verified_export(
        path,
        allow_unverified=os.environ.get("TRAINWEBSITE_ALLOW_UNVERIFIED") == "1",
    )
    log(f"export check: {verify_note}")
    log(f"loading base in bf16 on CPU: {path}")
    common = dict(
        trust_remote_code=True,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    try:
        model = AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.bfloat16, **common)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            str(path), torch_dtype=torch.bfloat16, **common
        )
    model.eval()
    return model


def _find_module(model, name: str):
    candidates = [name]
    if name.startswith("model."):
        candidates.append(name[len("model.") :])
    else:
        candidates.append(f"model.{name}")
    for candidate in candidates:
        try:
            return model.get_submodule(candidate), candidate
        except AttributeError:
            continue
    raise ExportError(f"adapter targets a module the base does not have: {name}")


def apply_adapter(model, modules: dict[str, dict[str, Any]], scaling: float) -> int:
    """Fold ``scaling * B @ A`` into every targeted weight. Returns the count."""
    import torch

    applied = 0
    for name, pair in sorted(modules.items()):
        module, resolved = _find_module(model, name)
        weight = getattr(module, "weight", None)
        if weight is None:
            raise ExportError(f"module {resolved} has no weight")
        delta = (pair["B"].to(torch.float32) @ pair["A"].to(torch.float32)) * scaling
        if tuple(delta.shape) != tuple(weight.shape):
            raise ExportError(
                f"delta shape {tuple(delta.shape)} does not match {resolved} "
                f"weight {tuple(weight.shape)}"
            )
        weight.data.add_(delta.to(weight.dtype))
        applied += 1
    return applied


def copy_auxiliary(base: Path, out: Path) -> list[str]:
    copied: list[str] = []
    for name in TOKENIZER_FILES + CODE_FILES:
        source = base / name
        if source.is_file():
            shutil.copy2(source, out / name)
            copied.append(name)
    configs = base / "configs"
    if configs.is_dir():
        shutil.copytree(configs, out / "configs", dirs_exist_ok=True)
        copied.append("configs/")
    return copied


def merge_checkpoint(
    run_dir: Path,
    checkpoint: Path,
    base: Path,
    meta: dict[str, Any],
    modules: dict[str, dict[str, Any]],
    scaling: float,
) -> Path:
    out = EXPORTS / run_dir.name / "merged"
    out.mkdir(parents=True, exist_ok=True)

    model = load_base_model(base)
    applied = apply_adapter(model, modules, scaling)
    disabled = [str(name) for name in (meta.get("disabled_sidecars") or [])]
    for name in disabled:
        try:
            sidecar = model.model.bus.get(name)
            close = getattr(sidecar, "close", None)
            if close is not None:
                close()
            model.model.bus.disabled.add(name)
            log(f"sidecar {name} stays closed (training mode {meta.get('train_mode')})")
        except Exception as exc:  # noqa: BLE001 - keep the export usable
            log(f"could not close sidecar {name}: {exc}")
    log(f"merged {applied} LoRA modules (r={meta.get('r')}, scaling={scaling:g})")

    log(f"saving merged bf16 model to {out}")
    # Remove a previous shard set so a smaller re-export cannot leave stale
    # tensors behind next to the new weights.
    for stale in out.glob("*.safetensors"):
        stale.unlink()
    (out / "model.safetensors.index.json").unlink(missing_ok=True)
    model.save_pretrained(str(out), safe_serialization=True, max_shard_size="4GB")
    copied = copy_auxiliary(base, out)

    config_path = out / "config.json"
    if config_path.is_file():
        config = read_json(config_path)
        config["bubba_untrained"] = False
        config["bubba_fine_tuned"] = True
        config["training_run"] = run_dir.name
        config["adapter_step"] = int(meta.get("step") or 0)
        config["training_mode"] = meta.get("train_mode")
        if disabled:
            architecture = config.get("architecture") or {}
            for module in architecture.get("modules", []):
                if module.get("name") in disabled:
                    module["gate"] = "closed"
            gate_state = config.setdefault("gate_state", {})
            gates = gate_state.setdefault("gates", {})
            for name in disabled:
                if name in gates:
                    gates[name] = [0.0 for _ in gates[name]]
            config["disabled_sidecars"] = disabled
        # save_pretrained rewrites auto_map to the module it loaded from
        # (``hf.*``), but this folder ships the original self-contained shims.
        config["auto_map"] = {
            "AutoConfig": "configuration_bubba.BubbaHFConfig",
            "AutoModelForCausalLM": "modeling_bubba.BubbaHFForCausalLM",
        }
        write_json(config_path, config)

    weights = sorted(out.glob("*.safetensors"))
    base_hash = sha256_file(base / "model.safetensors")
    payload = {
        "kind": "merged",
        "created_at": now(),
        "run_id": run_dir.name,
        "checkpoint": checkpoint.name,
        "adapter_step": int(meta.get("step") or 0),
        "base_model": str(base),
        "base_sha256": base_hash,
        "adapter": {
            "r": int(meta.get("r") or 0),
            "alpha": float(meta.get("alpha") or 0.0),
            "scaling": scaling,
            "modules_merged": applied,
        },
        "files": [{"name": path.name, "bytes": path.stat().st_size} for path in weights]
        + [
            {"name": name, "bytes": (out / name).stat().st_size}
            for name in copied
            if (out / name).is_file()
        ],
        "notes": [
            "LoRA deltas folded into bf16 weights; optimizer state is not included.",
            f"Training graph: {meta.get('train_mode') or 'full'}; disabled sidecars: {', '.join(disabled) or 'none'}.",
            "All 9/11 sidecars and the gated bus are preserved in this output.",
            "This is a fine-tuned adapter result, not evidence of language quality.",
        ],
    }
    write_json(out / "export.json", payload)
    log(f"merged export ready: {out} ({human_bytes(sum(f['bytes'] for f in payload['files']))})")
    return out


def _safetensors_files(directory: Path) -> list[Path]:
    single = directory / "model.safetensors"
    if single.is_file():
        return [single]
    index = directory / "model.safetensors.index.json"
    if index.is_file():
        data = read_json(index)
        names = sorted(set(data.get("weight_map", {}).values()))
        return [directory / name for name in names]
    found = sorted(directory.glob("*.safetensors"))
    if not found:
        raise ExportError(f"no safetensors weights in {directory}")
    return found


def _iter_tensors(directory: Path) -> Iterator[tuple[str, Any]]:
    from safetensors import safe_open

    for path in _safetensors_files(directory):
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                yield key, handle.get_tensor(key)


def build_llama_dir(merged: Path, work: Path, base: Path) -> dict[str, Any]:
    """Write a Llama-format directory containing only the dense core."""
    from safetensors.torch import save_file

    config = read_json(merged / "config.json")
    model_config = config.get("model_config") or config

    tokenizer_path = merged
    token_ids = {"bos": 1, "eos": 2, "pad": 0, "unk": 3}
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))
        for name, token in (
            ("bos", "<bos>"),
            ("eos", "<eos>"),
            ("pad", "<pad>"),
            ("unk", "<unk>"),
        ):
            value = tokenizer.convert_tokens_to_ids(token)
            if isinstance(value, int) and value >= 0:
                token_ids[name] = value
        # The converter reads the tokenizer from this directory.
        for name in TOKENIZER_FILES:
            source = merged / name
            if source.is_file():
                shutil.copy2(source, work / name)
    except Exception as exc:  # noqa: BLE001 - tokenizer problems must be explicit
        raise ExportError(f"could not prepare the tokenizer for GGUF: {exc}") from exc

    kept: dict[str, Any] = {}
    dropped: list[str] = []
    dropped_params = 0
    for key, tensor in _iter_tensors(merged):
        if CORE_TENSOR.fullmatch(key):
            kept[key] = tensor
        else:
            dropped.append(key)
            dropped_params += int(tensor.numel())

    if len(kept) != EXPECTED_CORE_TENSORS:
        missing = EXPECTED_CORE_TENSORS - len(kept)
        raise ExportError(
            f"dense core is incomplete: kept {len(kept)} of "
            f"{EXPECTED_CORE_TENSORS} expected tensors ({missing} missing); "
            "refusing to write a GGUF that would silently miss weights"
        )

    save_file(kept, str(work / "model.safetensors"))

    core = _core_geometry(model_config)
    llama_config = {
        "architectures": ["LlamaForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": token_ids["bos"],
        "eos_token_id": token_ids["eos"],
        "head_dim": int(model_config.get("head_dim") or core.head_dim),
        "hidden_act": str(model_config.get("hidden_act") or "silu"),
        "hidden_size": int(model_config.get("hidden_size") or core.hidden_size),
        "initializer_range": float(model_config.get("initializer_range") or 0.02),
        "intermediate_size": int(model_config.get("intermediate_size") or core.intermediate_size),
        "max_position_embeddings": int(
            model_config.get("max_position_embeddings") or core.max_position_embeddings
        ),
        "mlp_bias": False,
        "model_type": "llama",
        "num_attention_heads": int(
            model_config.get("num_attention_heads") or core.num_attention_heads
        ),
        "num_hidden_layers": int(model_config.get("num_hidden_layers") or core.num_hidden_layers),
        "num_key_value_heads": int(
            model_config.get("num_key_value_heads") or core.num_key_value_heads
        ),
        "pad_token_id": token_ids["pad"],
        "rms_norm_eps": float(model_config.get("rms_norm_eps") or core.rms_norm_eps),
        "rope_theta": float(model_config.get("rope_theta") or core.rope_theta),
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16",
        "use_cache": True,
        "vocab_size": int(model_config.get("vocab_size") or core.vocab_size),
    }
    write_json(work / "config.json", llama_config)

    # llama.cpp cannot auto-detect this custom 65k vocabulary by hash. The
    # tokenizer is byte-level BPE with the GPT-2 regex, so name that
    # pre-tokenizer explicitly instead of letting conversion fail.
    tokenizer_pre = "gpt-2"
    try:
        tokenizer_json = read_json(work / "tokenizer.json")
        pre = tokenizer_json.get("pre_tokenizer") or {}
        if pre.get("type") != "ByteLevel":
            tokenizer_pre = "default"
    except Exception:  # noqa: BLE001 - fall back to the conservative default
        tokenizer_pre = "default"

    return {
        "kept_tensors": len(kept),
        "dropped_tensors": len(dropped),
        "dropped_parameters": dropped_params,
        "dropped_examples": dropped[:20],
        "token_ids": token_ids,
        "tokenizer_pre": tokenizer_pre,
        "config": llama_config,
    }


def find_converter() -> Path:
    converter = LLAMA_CPP / "convert_hf_to_gguf.py"
    if not converter.is_file():
        raise ExportError(
            "llama.cpp converter not found at "
            f"{converter}. Run .\\setup.ps1 -LlamaCpp (or clone "
            "https://github.com/ggml-org/llama.cpp into "
            f"{LLAMA_CPP}) before exporting GGUF."
        )
    return converter


def find_quantizer() -> Path | None:
    names = ("llama-quantize.exe", "llama-quantize", "quantize.exe", "quantize")
    for name in names:
        found = sorted(LLAMA_CPP.rglob(name))
        if found:
            preferred = [p for p in found if "release" in str(p).lower()]
            return (preferred or found)[0]
    return None


def _tail(text: str, limit: int = 4000) -> str:
    text = text.strip()
    return text[-limit:] if len(text) > limit else text


def convert_to_gguf(llama_dir: Path, out_file: Path, tokenizer_pre: str) -> Path:
    import importlib.util

    converter = find_converter()
    if importlib.util.find_spec("sentencepiece") is None:
        raise ExportError(
            "GGUF conversion needs the sentencepiece package (llama.cpp probes "
            "it before the BPE fallback). Install it with: "
            f'"{sys.executable}" -m pip install sentencepiece'
        )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if out_file.exists():
        out_file.unlink()
    # The converter calls get_vocab_base_pre(), which hashes a fixed probe text
    # and only recognizes shipped tokenizers. This vocabulary is custom, so the
    # wrapper pins the correct family before the converter's main() runs.
    wrapper = (
        "import runpy, sys\n"
        "from pathlib import Path\n"
        "conv = sys.argv[1]\n"
        "sys.path.insert(0, str(Path(conv).parent))\n"
        "from conversion.base import TextModel\n"
        f"TextModel.get_vocab_base_pre = lambda self, tokenizer: {tokenizer_pre!r}\n"
        "sys.argv = sys.argv[1:]\n"
        "runpy.run_path(conv, run_name='__main__')\n"
    )
    command = [
        sys.executable,
        "-c",
        wrapper,
        str(converter),
        str(llama_dir),
        "--outfile",
        str(out_file),
        "--outtype",
        "bf16",
    ]
    log("running: " + " ".join(f'"{part}"' if " " in part else part for part in command))
    result = subprocess.run(
        command,
        cwd=str(converter.parent),
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0 or not out_file.is_file():
        raise ExportError(
            "llama.cpp conversion failed:\n"
            + _tail((result.stdout or "") + "\n" + (result.stderr or ""))
        )
    return out_file


def quantize_gguf(source: Path, target: Path, quant: str) -> tuple[Path, bool, str]:
    label = QUANT_TARGET[quant]
    if label is None:
        if target != source:
            if target.exists():
                target.unlink()
            shutil.move(str(source), str(target))
        return target, False, "bf16"
    exe = find_quantizer()
    if exe is None:
        if target != source:
            if target.exists():
                target.unlink()
            shutil.move(str(source), str(target))
        return (
            target,
            False,
            "bf16 (llama-quantize not found; kept BF16 instead of "
            f"{label}. Build llama.cpp or drop a release binary into tools/llama.cpp)",
        )
    if target.exists():
        target.unlink()
    result = subprocess.run(
        [str(exe), str(source), str(target), label],
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0 or not target.is_file():
        raise ExportError(
            f"llama-quantize failed for {label}:\n"
            + _tail((result.stdout or "") + "\n" + (result.stderr or ""))
        )
    source.unlink(missing_ok=True)
    return target, True, label


def sidecar_logit_delta(model, input_ids) -> dict[str, Any]:
    """Max logit change caused by the open sidecars: what a core-only GGUF drops.

    The GGUF keeps only the dense core, so the honest number to publish is the
    difference the dropped sidecars make on a fixed prompt. A zero delta means
    the drop is a no-op for this checkpoint (FS-24).
    """

    import torch

    bus = getattr(getattr(model, "model", model), "bus", None)
    if bus is None:
        return {"status": "skipped", "reason": "the model has no sidecar bus"}

    def logits_for(ids):
        output = model(input_ids=ids)
        return output.logits if hasattr(output, "logits") else output

    state = bus.state()
    with torch.no_grad():
        open_logits = logits_for(input_ids)
        bus.close_all()
        try:
            closed_logits = logits_for(input_ids)
        finally:
            bus.load_state(state)
    delta = float((open_logits - closed_logits).abs().max().item())
    return {
        "status": "compared",
        "open_sidecars": int(state.get("open_count") or 0),
        "max_abs_logit_delta": delta,
        "note": (
            "0.0 means the open sidecars do not change the logits, so the "
            "core-only GGUF is faithful for this checkpoint"
        ),
    }


def sidecar_logit_delta_from_dir(
    merged: Path, *, max_parameters: int = 400_000_000
) -> dict[str, Any]:
    """Load a merged export and measure the sidecar contribution, or skip it."""

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(str(merged))
        ids = tokenizer("The quick brown fox", return_tensors="pt", add_special_tokens=False)[
            "input_ids"
        ]
        model = AutoModelForCausalLM.from_pretrained(
            str(merged),
            trust_remote_code=True,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        ).eval()
    except Exception as exc:  # noqa: BLE001 - a probe must not fail the export
        return {"status": "skipped", "reason": f"could not load the merged model: {exc}"}
    total = sum(parameter.numel() for parameter in model.parameters())
    if total > max_parameters:
        return {
            "status": "skipped",
            "reason": f"{total} parameters is too large for an in-process comparison",
        }
    return sidecar_logit_delta(model, ids)


def _core_geometry(model_config: dict[str, Any]) -> Any:
    """The shipped core preset that matches this export (TW-26).

    The Llama config used to repeat the geometry as magic numbers. The preset in
    ``bubba.config`` is the single source; the export's own ``config.json`` still
    wins whenever it has a value.
    """

    from bubba.config import CORE_1_785B, CORE_154M

    layers = int(model_config.get("num_hidden_layers") or 0)
    hidden = int(model_config.get("hidden_size") or 0)
    if layers >= 24 or hidden >= 1024:
        return CORE_1_785B
    return CORE_154M


def export_gguf(
    run_dir: Path,
    checkpoint: Path,
    base: Path,
    merged: Path,
    meta: dict[str, Any],
    quant: str,
    keep_work: bool,
) -> Path:
    run_out = EXPORTS / run_dir.name
    gguf_dir = run_out / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)

    work = Path(tempfile.mkdtemp(prefix="llama-core-", dir=str(run_out)))
    try:
        log("building a Llama-format directory from the dense core")
        stats = build_llama_dir(merged, work, base)
        logit_check = sidecar_logit_delta_from_dir(merged)
        log(f"sidecar logit check: {logit_check.get('status')}")

        temp_gguf = work / f"{run_dir.name}-core-bf16.gguf"
        convert_to_gguf(work, temp_gguf, stats["tokenizer_pre"])
        log(f"BF16 GGUF written: {human_bytes(temp_gguf.stat().st_size)}")

        # Never label a BF16 file as Q4 just because the quantizer is absent.
        effective = quant
        if quant != "bf16" and find_quantizer() is None:
            effective = "bf16"
        label = QUANT_TARGET[effective] or "BF16"
        target = gguf_dir / f"{run_dir.name}-core-{effective}.gguf"
        target, quantized, note = quantize_gguf(temp_gguf, target, effective)
        log(f"GGUF ready: {target} ({human_bytes(target.stat().st_size)}) - {note}")

        base_hash = sha256_file(base / "model.safetensors")
        warning = (
            "CORE-ONLY: this GGUF contains the 36 dense blocks remapped to the "
            "Llama architecture. Every model.bus.* tensor (engram, hypernetwork, "
            "looped_depth, cross_attention, concept, diffusion, jepa, liquid, "
            "recurrent and, when present, MoE/LatentMoE) was dropped. The file "
            "runs in llama.cpp/Ollama/LM Studio, but its outputs are NOT the "
            "full Bubba model. Use the merged HF export for the faithful model."
        )
        payload = {
            "kind": "gguf",
            "fidelity": "core-only",
            "warning": warning,
            "created_at": now(),
            "run_id": run_dir.name,
            "checkpoint": checkpoint.name,
            "adapter_step": int(meta.get("step") or 0),
            "base_model": str(base),
            "base_sha256": base_hash,
            "quant": label,
            "requested_quant": QUANT_TARGET[quant] or "BF16",
            "quantized": quantized,
            "quant_note": note,
            "core_tensors": stats["kept_tensors"],
            "dropped_tensors": stats["dropped_tensors"],
            "dropped_parameters": stats["dropped_parameters"],
            "dropped_examples": stats["dropped_examples"],
            "dropped_prefixes": ["model.bus.*"],
            "logit_check": logit_check,
            "tokenizer_pre": stats["tokenizer_pre"],
            "tokenizer_note": (
                "The custom 65k byte-level BPE vocabulary is not recognized by "
                "llama.cpp's hash detection; the exporter pins the GPT-2 "
                "byte-level pre-tokenizer, which matches its tokenizer.json. "
                "Verify token boundaries against the HF tokenizer before release."
            ),
            "llama_cpp": str(LLAMA_CPP),
            "files": [
                {
                    "name": target.name,
                    "path": str(target),
                    "bytes": target.stat().st_size,
                }
            ],
        }
        write_json(gguf_dir / "manifest.json", payload)
        return target
    finally:
        if keep_work:
            log(f"kept working directory: {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Export a TrainWebsite checkpoint to a merged bf16 HF model or a "
            "core-only GGUF. GGUF drops every sidecar; see trainer/export.py."
        )
    )
    parser.add_argument("--run-dir", required=True, help="runs/<run_id>")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="checkpoint directory, step number, or step_XXXXXX (default: latest)",
    )
    parser.add_argument("--kind", choices=("merged", "gguf"), required=True)
    parser.add_argument("--quant", choices=tuple(QUANT_TARGET), default="q4_k_m")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="allow replacing an existing merged directory",
    )
    parser.add_argument(
        "--keep-work",
        action="store_true",
        help="keep the temporary Llama-format directory for debugging",
    )
    args = parser.parse_args(argv)

    try:
        run_dir = resolve_run_dir(args.run_dir)
        checkpoint = resolve_checkpoint(run_dir, args.checkpoint)
        meta, modules, scaling = load_adapter(checkpoint)
        run_config_path = run_dir / "config.json"
        run_config = read_json(run_config_path) if run_config_path.is_file() else {}
        base = resolve_base_model(meta, run_config)
        log(f"run {run_dir.name} | checkpoint {checkpoint.name} | base {base.name}")

        merged_dir = EXPORTS / run_dir.name / "merged"
        merged_ready = (merged_dir / "config.json").is_file() and (
            merged_dir / "export.json"
        ).is_file()
        merged_checkpoint = None
        if merged_ready:
            try:
                merged_checkpoint = read_json(merged_dir / "export.json").get("checkpoint")
            except Exception:  # noqa: BLE001 - rebuild an unreadable export
                merged_checkpoint = None
        same_checkpoint = merged_ready and merged_checkpoint == checkpoint.name

        if args.kind == "merged" and same_checkpoint and not args.overwrite:
            raise ExportError(
                f"{merged_dir} already holds {checkpoint.name}; pass --overwrite to replace it"
            )
        if not same_checkpoint:
            if merged_ready:
                log(
                    f"merged export is from {merged_checkpoint or 'an unknown checkpoint'}; "
                    f"re-merging {checkpoint.name}"
                )
            merge_checkpoint(run_dir, checkpoint, base, meta, modules, scaling)
        else:
            log(f"reusing merged model: {merged_dir}")

        if args.kind == "gguf":
            target = export_gguf(
                run_dir,
                checkpoint,
                base,
                merged_dir,
                meta,
                args.quant,
                args.keep_work,
            )
            print(json.dumps({"ok": True, "kind": "gguf", "file": str(target)}))
        else:
            print(json.dumps({"ok": True, "kind": "merged", "dir": str(merged_dir)}))
        return 0
    except ExportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - surface the real failure
        traceback.print_exc()
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
