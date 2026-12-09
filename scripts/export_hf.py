"""Export a native Bubba checkpoint as a self-contained HF/Unsloth folder.

The exported folder carries a private copy of the runtime package, so loading it
does not require the project root on ``sys.path``. It is an inference artifact:
this script never trains, optimizes or saves an adapter.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

try:  # run as a script
    from _bootstrap import (
        ROOT,  # noqa: E402
        ensure_repo_on_path,  # noqa: E402
    )

except ModuleNotFoundError:  # imported as scripts.export_hf
    from scripts._bootstrap import (
        ROOT,  # noqa: E402
        ensure_repo_on_path,  # noqa: E402
    )

import torch  # noqa: E402

from bubba.config import CONFIGS  # noqa: E402
from bubba.modeling import BubbaForCausalLM  # noqa: E402
from bubba.modeling.architecture import ArchitectureSpec, release_architecture  # noqa: E402
from bubba.modeling.hf import BubbaHFConfig, BubbaHFForCausalLM  # noqa: E402
from bubba.tokenizer import BubbaTokenizer  # noqa: E402
from bubba.util import sha256_file  # noqa: E402

AUTO_MAP = {
    "AutoConfig": "configuration_bubba.BubbaHFConfig",
    "AutoModelForCausalLM": "modeling_bubba.BubbaHFForCausalLM",
}

# The transformers version stamped into config.json. Unsloth Desktop routes a
# custom-code config by this field: a newer value makes it offer (and wait on)
# that transformers install before a run starts. 5.5.4 is Desktop's default tier
# and the version the embedded shim is verified against.
COMPAT_TRANSFORMERS_VERSION = "5.5.4"

SHIM_RUNTIME = '''"""Embedded, self-contained Bubba runtime for Transformers dynamic loading.

Transformers copies only the module named by ``auto_map`` into its cache; this
file therefore carries the model sources itself rather than importing the
project or a sibling directory.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import types

_SOURCES = %s
_PACKAGES = set(%s)


class _EmbeddedLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return None

    def exec_module(self, module):
        name = module.__name__
        # Transformers probes a model class's module by opening ``__file__``
        # (e.g. the 5.5 grouped-MM check). A virtual path makes that open fail,
        # so every embedded module points at the real shim that imported it.
        module.__file__ = __file__
        module.__package__ = getattr(module, "__package__", None) or name.rpartition(".")[0]
        exec(compile(_SOURCES[name], "<embedded>/" + name + ".py", "exec"), module.__dict__)


class _EmbeddedFinder(importlib.abc.MetaPathFinder):
    _bubba_embedded = True

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in _SOURCES:
            return None
        return importlib.util.spec_from_loader(
            fullname, _EmbeddedLoader(), is_package=fullname in _PACKAGES
        )


if not any(getattr(finder, "_bubba_embedded", False) for finder in sys.meta_path):
    sys.meta_path.insert(0, _EmbeddedFinder())
'''


def _module_sources() -> tuple[dict[str, str], set[str]]:
    sources: dict[str, str] = {"_bubba_inline": ""}
    packages: set[str] = {"_bubba_inline"}
    files = [
        ("config", ROOT / "bubba" / "config.py"),
        ("util", ROOT / "bubba" / "util.py"),
    ]
    modeling_root = ROOT / "bubba" / "modeling"
    for path in sorted(modeling_root.rglob("*.py")):
        rel = path.relative_to(ROOT / "bubba")
        if path.name == "__init__.py":
            name = ".".join(rel.parent.parts)
            packages.add(f"_bubba_inline.{name}")
        else:
            name = ".".join(rel.with_suffix("").parts)
        files.append((name, path))
    for name, path in files:
        module = f"_bubba_inline.{name}" if name else "_bubba_inline"
        sources[module] = path.read_text(encoding="utf-8")
    return sources, packages


def _write_shims(out: Path, architecture: dict) -> None:
    sources, packages = _module_sources()
    runtime = SHIM_RUNTIME % (repr(sources), repr(sorted(packages)))
    (out / "configuration_bubba.py").write_text(
        runtime
        + '\nBubbaHFConfig = importlib.import_module("_bubba_inline.modeling.hf").BubbaHFConfig\n',
        encoding="utf-8",
    )
    (out / "modeling_bubba.py").write_text(
        runtime
        + '\nBubbaHFForCausalLM = importlib.import_module("_bubba_inline.modeling.hf").BubbaHFForCausalLM\n',
        encoding="utf-8",
    )
    support = out / "configs"
    support.mkdir(parents=True, exist_ok=True)
    (support / "architecture-release.json").write_text(
        json.dumps(architecture, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _prune_to_architecture(native, architecture) -> None:
    """Remove sidecars that are not part of the requested export."""

    keep = {module.name for module in architecture.modules}
    bus = native.model.bus
    for name in reversed(bus.names):
        if name not in keep:
            index = bus.names.index(name)
            del bus.sidecars[index]
            del bus._names[index]
    native.model.architecture = architecture
    bus.architecture = architecture.name


def _write_readme(
    out: Path,
    model_name: str,
    parameters: int,
    context_length: int,
    tokenizer_vocab_size: int,
    model_vocab_size: int,
    families: list[str],
    source_checkpoint: str | None,
    seed: int,
) -> None:
    provenance = (
        "randomly initialized from the project preset; this is **not a trained checkpoint**"
        if source_checkpoint is None
        else f"initialized from `{source_checkpoint}`"
    )
    if tokenizer_vocab_size == model_vocab_size:
        tokenizer_note = (
            f"The bundled tokenizer has {tokenizer_vocab_size:,} tokens, matching the "
            f"{model_vocab_size:,}-row embedding table; every embedding row is reachable."
        )
    else:
        tokenizer_note = (
            f"**Tokenizer limitation:** the bundled tokenizer has {tokenizer_vocab_size:,} "
            f"tokens, while the model embedding table has {model_vocab_size:,} rows. Only "
            f"IDs below {tokenizer_vocab_size:,} can be produced by this tokenizer; the "
            "remaining embedding rows are unreachable placeholders."
        )
    text = f"""# {model_name} - 256K Hugging Face export

This folder is a self-contained Transformers/Unsloth load target for the Bubba
clean-room architecture. It contains {parameters:,} parameters. Its configured
maximum context length is {context_length:,} tokens.

**Provenance:** {provenance} (seed {seed}). The weights must not be presented as
a trained model or used as evidence of model quality.

Enabled families: {", ".join(families) if families else "core only"}.

**Unsloth Desktop:** point Unsloth Desktop at this folder. The config is saved
with `transformers_version` 5.5.4, the default tier Unsloth Desktop ships, so
its model picker does not ask to install a newer transformers. Approve the
`trust_remote_code` prompt: the implementation is embedded in
`modeling_bubba.py` and needs no package outside this folder. Set Unsloth's
`max_seq_length` to the context you want to train (up to 262,144) and use 4-bit
QLoRA; Unsloth manages the memory and offload.

**LoRA targets:** leave Unsloth's target modules at their default, or choose
**All Linear** if the UI asks. The embedded model defines Unsloth's
`unsloth_lora_target_modules` hook, so either path adapts every `nn.Linear`
projection: attention, MLP, the bus sidecars and the MoE router/experts. If you
type a narrower list (for example only `q_proj` and `k_proj`), the projections
not in that list stay frozen.

{tokenizer_note}

Load with plain Transformers:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(".", trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained(".")
model.to("cuda")
inputs = tokenizer("The Bubba decoder is", return_tensors="pt").to("cuda")
output = model.generate(**inputs, max_new_tokens=16, do_sample=False)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

`use_cache` is `false` in this export because the core graph has no KV cache;
`generate()` recomputes the prefix on every step and is slower than a cached
model. Compare the two folders by loading each in a separate process with the
same prompt and comparing decoded text and logits.

Load with Unsloth 4-bit for a LoRA smoke (the same call Unsloth Desktop uses):

```python
from unsloth import FastModel

model, tokenizer = FastModel.from_pretrained(
    ".",
    load_in_4bit=True,
    max_seq_length=262144,  # 256K; lower only if your GPU needs it
    trust_remote_code=True,
)
# No target_modules: the model hook selects every Linear projection, including
# the bus sidecars and MoE experts. "all-linear" works the same way.
model = FastModel.get_peft_model(model, r=16, lora_alpha=32)
```

Both folders are independent checkpoints: load one at a time in a fresh process.
262,144 tokens is the configured architectural and tokenizer limit. Fitting the
full context is a memory question for Unsloth and your GPU, not a model cap.
"""
    (out / "README.md").write_text(text, encoding="utf-8")


def _family_names(bus) -> list[str]:
    return list(bus.names)


def _select_families(bus, families: str, gates: str) -> list[str]:
    available = _family_names(bus)
    if families == "core":
        selected: list[str] = []
    elif families == "non-moe":
        selected = [name for name in available if name not in {"moe", "latent_moe"}]
    elif families == "all":
        selected = available
    else:
        selected = [name.strip() for name in families.split(",") if name.strip()]
        unknown = sorted(set(selected) - set(available))
        if unknown:
            raise SystemExit(f"unknown families: {unknown}; choose from {available}")
    if gates == "closed":
        selected = []
    bus.close_all()
    for name in available:
        if name not in selected and name in {"moe", "latent_moe"}:
            bus.disable(name)
    for name in selected:
        bus.get(name).open_()
    return selected


def _architecture_for(families: str) -> ArchitectureSpec:
    architecture = release_architecture()
    if families not in {"core", "non-moe"}:
        return architecture
    if families == "core":
        modules = ()
    else:
        modules = tuple(
            module for module in architecture.modules if module.name not in {"moe", "latent_moe"}
        )
    return replace(architecture, name=f"{architecture.name}-{families}", modules=modules)


def _with_gates(architecture: ArchitectureSpec, selected: list[str]) -> ArchitectureSpec:
    """Make the serialized architecture agree with the bus gate state."""

    open_names = set(selected)
    modules = tuple(
        replace(module, gate="open" if module.name in open_names else "closed")
        for module in architecture.modules
    )
    return replace(architecture, modules=modules)


def main() -> int:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint")
    source.add_argument("--preset", choices=sorted(CONFIGS))
    parser.add_argument("--out", required=True)
    parser.add_argument("--tokenizer", default=str(ROOT / "checkpoints" / "tokenizer-smoke"))
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--low-memory",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="spill the native state to disk before building the HF copy",
    )
    parser.add_argument(
        "--families",
        default="all",
        help="core, non-moe, all, or a comma-separated sidecar list",
    )
    parser.add_argument(
        "--gates",
        choices=("open", "closed"),
        default="open",
        help="open the selected families or leave the whole graph closed",
    )
    parser.add_argument(
        "--open-families",
        default=None,
        help="deprecated alias for --families <comma list>",
    )
    args = parser.parse_args()
    if args.open_families:
        args.families = args.open_families
    if args.families not in {"core", "non-moe", "all"} and not args.families.strip():
        raise SystemExit("--families must name at least one family")

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    if args.preset:
        torch.manual_seed(args.seed)
        native = BubbaForCausalLM(CONFIGS[args.preset], architecture=release_architecture())
        architecture = _architecture_for(args.families)
        if args.families in {"core", "non-moe"}:
            _prune_to_architecture(native, architecture)
    else:
        architecture = _architecture_for(args.families)
        if args.families == "core":
            native = BubbaForCausalLM.from_pretrained(args.checkpoint, architecture=architecture)
        elif args.families == "non-moe":
            native = BubbaForCausalLM.from_pretrained(
                args.checkpoint, architecture=release_architecture()
            )
            _prune_to_architecture(native, architecture)
        else:
            native = BubbaForCausalLM.from_pretrained(args.checkpoint, architecture=architecture)
    dtype = getattr(torch, args.dtype)
    native = native.to(dtype=dtype)
    native.eval()
    selected = _select_families(native.model.bus, args.families, args.gates)
    gated_architecture = _with_gates(native.model.architecture, selected)
    native.model.architecture = gated_architecture
    native.model.bus.architecture = gated_architecture.name

    model_config = native.config.to_dict()
    architecture = gated_architecture.to_dict()
    gate_state = native.model.bus.state()
    model_name = native.config.name
    parameter_count = native.parameter_count()
    closed_gate = bool(native.model.bus.closed)

    config = BubbaHFConfig(
        model_config=model_config,
        architecture=architecture,
        gate_state=gate_state,
        architectures=["BubbaHFForCausalLM"],
        auto_map=AUTO_MAP,
    )
    if args.low_memory:
        from safetensors.torch import load_file, save_file

        handle = tempfile.NamedTemporaryFile(
            prefix=f".{out.name}-", suffix=".safetensors", dir=out.parent, delete=False
        )
        state_path = Path(handle.name)
        handle.close()
        try:
            save_file(
                {
                    name: tensor.detach().cpu().contiguous()
                    for name, tensor in native.state_dict().items()
                },
                str(state_path),
            )
            del native
            gc.collect()
            hf_model = BubbaHFForCausalLM(config).to(dtype=dtype)
            state = load_file(str(state_path))
            missing, unexpected = hf_model.load_state_dict(state, strict=False)
            del state
            gc.collect()
        finally:
            state_path.unlink(missing_ok=True)
    else:
        hf_model = BubbaHFForCausalLM(config).to(dtype=dtype)
        missing, unexpected = hf_model.load_state_dict(native.state_dict(), strict=False)
        del native
        gc.collect()
    if missing or unexpected:
        raise RuntimeError(
            f"native checkpoint does not map cleanly: missing={missing[:5]}, "
            f"unexpected={unexpected[:5]}"
        )
    hf_model.eval()
    hf_model.save_pretrained(out, max_shard_size="4GB")
    config.architectures = ["BubbaHFForCausalLM"]
    config.auto_map = AUTO_MAP
    config.save_pretrained(out)

    config_path = out / "config.json"
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    payload["architectures"] = ["BubbaHFForCausalLM"]
    payload["auto_map"] = AUTO_MAP
    payload["bubba_families"] = selected
    payload["bubba_gates"] = args.gates
    payload["bubba_self_contained"] = True
    payload["bubba_untrained"] = not bool(args.checkpoint)
    payload["use_cache"] = False
    # Unsloth Desktop routes custom-code configs by the `transformers_version`
    # saved here. The local build may be 5.26.0, which makes Studio offer (and
    # wait for) that install before a run; 5.5.4 is the tier Desktop ships and
    # the version this shim is verified against, so pin it for the export.
    payload["transformers_version"] = COMPAT_TRANSFORMERS_VERSION
    config_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_shims(out, architecture)

    tokenizer = BubbaTokenizer.load(args.tokenizer)
    _write_readme(
        out,
        model_name,
        parameter_count,
        int(model_config["max_position_embeddings"]),
        tokenizer.vocab_size,
        int(model_config["vocab_size"]),
        selected,
        str(Path(args.checkpoint).resolve()) if args.checkpoint else None,
        args.seed,
    )

    tokenizer.save(out)
    generation_config = {
        "bos_token_id": tokenizer.bos_id,
        "eos_token_id": tokenizer.eos_id,
        "pad_token_id": tokenizer.pad_id,
        "max_new_tokens": 2048,
        "do_sample": False,
        "use_cache": False,
        "temperature": 1.0,
        "top_k": 50,
        "top_p": 0.9,
    }
    (out / "generation_config.json").write_text(
        json.dumps(generation_config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    manifest = {
        "source_checkpoint": str(Path(args.checkpoint).resolve()) if args.checkpoint else None,
        "preset": args.preset,
        "dtype": args.dtype,
        "model": model_name,
        "parameters": parameter_count,
        "architecture": architecture,
        "untrained": not bool(args.checkpoint),
        "random_init": not bool(args.checkpoint),
        "context_length": int(model_config["max_position_embeddings"]),
        "transformers_version": COMPAT_TRANSFORMERS_VERSION,
        "model_vocab_size": int(model_config["vocab_size"]),
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "closed_gate": closed_gate,
        "families": selected,
        "gates": args.gates,
        "gates_state": gate_state,
        "auto_map": AUTO_MAP,
        "tokenizer": str(Path(args.tokenizer).resolve()),
        "tokenizer_hash": tokenizer.hash(),
        "seed": args.seed,
        "self_contained": True,
        "runtime_package": "embedded",
        "files": {
            name: sha256_file(out / name)
            for name in (
                "config.json",
                "generation_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
                "README.md",
                "configuration_bubba.py",
                "modeling_bubba.py",
            )
            if (out / name).exists()
        },
        "runtime_files": ["configuration_bubba.py", "modeling_bubba.py"],
    }
    (out / "bubba_export.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
