from __future__ import annotations

import json
from pathlib import Path

import pytest

from bubba.release_manifest import build_manifest, data_manifest

EXPORTS = Path(__file__).resolve().parents[1] / "exports"
needs_exports = pytest.mark.skipif(
    not (EXPORTS / "bubba-1_785b-256k-non-moe" / "manifest.json").is_file(),
    reason=(
        "the 1.785B exports are not present (8.3 GB); run "
        "scripts/write_release_manifests.py after exporting"
    ),
)


@needs_exports
def test_manifest_has_required_fields_and_does_not_claim_release() -> None:
    export = Path("exports/bubba-1_785b-256k-non-moe")
    manifest = build_manifest(export, include_weights=False)
    assert manifest["schema"] == "bubba-release-manifest/1"
    assert manifest["parameter_count"] > 0
    assert manifest["context_length"] == 262144
    assert len(manifest["tokenizer_hash"]) == 64
    assert len(manifest["data_manifest_hash"]) == 64
    assert len(manifest["tokenizer_corpus_manifest_hash"]) == 64
    assert (
        manifest["data_manifests"]["packed_training_data"]["sha256"]
        == manifest["data_manifest_hash"]
    )
    assert len(manifest["code_revision"]) == 64
    assert manifest["training_stage"] == "untrained_random_init"
    assert manifest["release_candidate"] is False
    assert "config.json" in manifest["files"]
    assert "model.safetensors" not in manifest["files"]
    assert manifest["module_alphas"]


@needs_exports
def test_both_export_manifests_are_present_and_complete() -> None:
    for name in ("bubba-1_785b-256k-non-moe", "bubba-1_785b-256k-with-moe"):
        path = Path("exports") / name / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["schema"] == "bubba-release-manifest/1"
        assert manifest["release_candidate"] is False
        assert "model.safetensors" in manifest["files"]
        assert len(manifest["tokenizer_hash"]) == 64
        assert len(manifest["data_manifest_hash"]) == 64
        assert len(manifest["code_revision"]) == 64
        assert manifest["module_alphas"]


def test_data_manifest_records_hashes_and_limitations() -> None:
    payload = data_manifest()
    assert payload["tokenizer_hash"]
    assert payload["sources"]
    assert all("sha256" in source for source in payload["sources"])
    assert payload["corpus_limit"]


def test_written_manifest_is_valid_json(tmp_path) -> None:
    export = tmp_path / "export"
    export.mkdir()
    for name in ("config.json", "tokenizer.json", "bubba_export.json"):
        source = Path("exports/bubba-154m-hf") / name
        (export / name).write_bytes(source.read_bytes())
    (export / "model.safetensors").write_bytes(b"placeholder")
    from bubba.release_manifest import write_manifest

    manifest = write_manifest(export, include_weights=True)
    loaded = json.loads((export / "manifest.json").read_text(encoding="utf-8"))
    assert loaded["schema"] == manifest["schema"]
    assert "model.safetensors" in loaded["files"]
