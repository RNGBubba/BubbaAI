"""Blueprint 9.6 release manifest for a self-contained export.

The manifest is evidence, not a claim that an untrained export is a release:
``release_candidate`` is false while ``training_stage`` is random initialization.
Per-file hashes make every byte auditable, and the code/data hashes make the
manifest reproducible without requiring this project to be a git checkout.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .util import now_iso, sha256_file, sha256_text

ROOT = Path(__file__).resolve().parent.parent
CODE_PATTERNS = ("bubba/**/*.py", "scripts/**/*.py", "configs/**/*.json", "pyproject.toml")


def _code_files(root: Path) -> list[Path]:
    files: set[Path] = set()
    for pattern in CODE_PATTERNS:
        files.update(path for path in root.glob(pattern) if path.is_file())
    return sorted(files)


def code_revision(root: Path = ROOT) -> dict[str, Any]:
    """A content hash of the code/config tree; no git repository is required."""

    entries = []
    digest = hashlib.sha256()
    for path in _code_files(root):
        relative = str(path.relative_to(root)).replace("\\", "/")
        file_hash = sha256_file(path)
        entries.append({"path": relative, "sha256": file_hash})
        digest.update(relative.encode("utf-8") + b"\0" + file_hash.encode("ascii") + b"\n")
    return {
        "kind": "source-tree-sha256",
        "sha256": digest.hexdigest(),
        "files": len(entries),
        "entries": entries,
    }


def data_manifest(root: Path = ROOT) -> dict[str, Any]:
    tokenizer_manifest = root / "checkpoints" / "tokenizer-65k" / "manifest.json"
    payload = json.loads(tokenizer_manifest.read_text(encoding="utf-8"))
    sources = []
    for source in payload.get("sources", []):
        path = root / source
        sources.append(
            {
                "path": str(source).replace("\\", "/"),
                "exists": path.exists(),
                "sha256": sha256_file(path) if path.exists() else None,
                "bytes": path.stat().st_size if path.exists() else None,
            }
        )
    manifest = {
        "kind": "tokenizer-training-corpus",
        "tokenizer_hash": payload.get("tokenizer_hash"),
        "documents": payload.get("documents"),
        "characters": payload.get("characters"),
        "sources": sources,
        "corpus_limit": payload.get("corpus_limit"),
    }
    # Hash the stable snapshot fields, not the wall-clock timestamp, so the
    # same corpus always produces the same manifest hash.
    manifest["sha256"] = sha256_text(json.dumps(manifest, sort_keys=True))
    manifest["created_at"] = now_iso()
    return manifest


def _file_hashes(export: Path, *, include_weights: bool = True) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in sorted(export.rglob("*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        if not include_weights and path.suffix == ".safetensors":
            continue
        hashes[str(path.relative_to(export)).replace("\\", "/")] = sha256_file(path)
    return hashes


def build_manifest(
    export: str | Path,
    *,
    root: str | Path = ROOT,
    data: dict[str, Any] | None = None,
    include_weights: bool = True,
) -> dict[str, Any]:
    export = Path(export)
    root = Path(root)
    summary_path = export / "bubba_export.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"missing {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    config_path = export / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    tokenizer_path = export / "tokenizer.json"
    tokenizer_hash = sha256_file(tokenizer_path) if tokenizer_path.exists() else None
    gates_state = summary.get("gates_state") or {}
    module_alphas = {
        name: list(values) for name, values in (gates_state.get("gates") or {}).items()
    }
    data = data or data_manifest(root)
    packed_path = root / "reports" / "data_pipeline" / "dry_run.json"
    packed = json.loads(packed_path.read_text(encoding="utf-8")) if packed_path.exists() else None
    packed_hash = sha256_text(json.dumps(packed, sort_keys=True)) if packed else None
    stage = "untrained_random_init" if summary.get("untrained") else "checkpoint"
    parameters = summary.get("parameters")
    revision = code_revision(root)
    return {
        "schema": "bubba-release-manifest/1",
        "model_id": summary.get("model"),
        "export": str(export),
        "parameter_count": parameters,
        "context_length": int(
            summary.get("context_length", config.get("max_position_embeddings", 0))
        ),
        "tokenizer_hash": tokenizer_hash or summary.get("tokenizer_hash"),
        "tokenizer_vocab_size": summary.get("tokenizer_vocab_size"),
        "data_manifest_hash": packed_hash,
        "data_manifest_kind": "packed-training-data" if packed else "not-present",
        "tokenizer_corpus_manifest_hash": data.get("sha256"),
        "data_manifests": {
            "tokenizer_corpus": {
                "path": "reports/data_manifest.json",
                "kind": data.get("kind"),
                "sha256": data.get("sha256"),
            },
            "packed_training_data": {
                "path": "reports/data_pipeline/dry_run.json",
                "kind": "bubba-data-programme-1",
                "sha256": packed_hash,
            },
        },
        "code_revision": revision["sha256"],
        "code_revision_detail": revision,
        "training_stage": stage,
        "random_init": bool(summary.get("random_init", False)),
        "release_candidate": stage != "untrained_random_init",
        "module_alphas": module_alphas,
        "module_gates": gates_state,
        "converters": {"transformers_version": summary.get("transformers_version")},
        "files": _file_hashes(export, include_weights=include_weights),
        "created_at": now_iso(),
        "notes": [
            "random-initialization export: not a trained release candidate",
            "module_alphas come from the exported gate state",
            "code_revision is a content hash of the project source tree, not a git commit",
        ],
    }


def write_manifest(
    export: str | Path,
    *,
    root: str | Path = ROOT,
    data: dict[str, Any] | None = None,
    include_weights: bool = True,
) -> dict[str, Any]:
    manifest = build_manifest(export, root=root, data=data, include_weights=include_weights)
    path = Path(export) / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


__all__ = [
    "build_manifest",
    "code_revision",
    "data_manifest",
    "write_manifest",
]
