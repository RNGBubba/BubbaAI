from __future__ import annotations

import json
from pathlib import Path

import pytest

from bubba.data_pipeline import (
    DataProgramme,
    DataProgrammeError,
    IngestError,
    PipelineConfig,
    clean_text,
    ingest_path,
    pack_tokens,
)
from bubba.data_pipeline.pipeline import main
from bubba.tokenizer import BubbaTokenizer, train_bpe

CORPUS = [
    "The clean corpus describes memory, graphs and evaluation in clear prose. " * 8,
    "def add(a, b):\n    return a + b\n" * 8,
]


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    root = tmp_path_factory.mktemp("data-programme-tokenizer")
    trained = train_bpe(CORPUS * 20, vocab_size=512, out_path=root / "tokenizer.json")
    wrapped = BubbaTokenizer(trained)
    wrapped.save(root)
    return wrapped, root


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _config(tmp_path: Path, tokenizer, **overrides) -> PipelineConfig:
    root = tmp_path / "input"
    root.mkdir(parents=True, exist_ok=True)
    values = {
        "input_path": root,
        "out_dir": tmp_path / "out",
        "tokenizer": tokenizer,
        "context_length": 16,
        "val_percent": 50.0,
        "min_chars": 20,
        "sequences_per_shard": 2,
        "license": "test-license",
        "skip_malformed": False,
    }
    values.update(overrides)
    return PipelineConfig(**values)


def test_clean_text_removes_controls_and_normalizes() -> None:
    assert clean_text("  hello\r\n\r\nworld\x00  ") == "hello\nworld"
    assert clean_text("\n\n") == ""


def test_ingest_records_source_hashes_and_licenses(tmp_path: Path) -> None:
    root = tmp_path / "input"
    _write(root / "a.txt", "A document with enough characters to survive.")
    sources, documents, errors = ingest_path(root, license="CC0")
    assert errors == []
    assert sources[0].path == "a.txt"
    assert sources[0].license == "CC0"
    assert len(sources[0].sha256) == 64
    assert len(documents) == 1
    assert documents[0].source_sha256 == sources[0].sha256


def test_exact_and_near_duplicates_are_rejected(tmp_path: Path, tokenizer) -> None:
    tokenizer, _ = tokenizer
    root = tmp_path / "input"
    base = "The graph memory document explains a durable corpus with several sentences. " * 4
    _write(root / "a.txt", base)
    _write(root / "b.txt", base)
    _write(root / "c.txt", base.replace(".", "!"))
    _write(root / "d.txt", "A separate document about serving and evaluation. " * 8)
    result = DataProgramme(_config(tmp_path, tokenizer)).run()
    assert result.manifest["counts"]["exact_duplicates"] == 1
    assert result.manifest["counts"]["near_duplicates"] >= 1
    assert result.manifest["counts"]["kept"] == 2


def test_pack_tokens_preserves_context_and_eos_boundaries() -> None:
    tokens = [1, 2, 9, 3, 4, 9, 5, 6, 7, 8]
    packed, boundaries, dropped = pack_tokens(
        tokens, context_length=4, eos_id=9, sequences_per_shard=2
    )
    assert packed == tokens[:8]
    assert boundaries == [[2], [1]]
    assert dropped == 2


def test_shards_carry_tokenizer_context_and_boundaries(tmp_path: Path, tokenizer) -> None:
    tokenizer, _ = tokenizer
    root = tmp_path / "input"
    _write(root / "a.txt", ("A long document for shard packing and metadata. " * 20))
    _write(root / "b.txt", ("Another long document for validation packing. " * 20))
    config = _config(tmp_path, tokenizer, val_percent=50.0)
    result = DataProgramme(config).run()
    shards = result.manifest["shards"]
    assert shards["train"]
    shard = config.out_dir / shards["train"][0]["path"]
    meta = json.loads(shard.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["tokenizer_hash"] == tokenizer.hash()
    assert meta["context_length"] == 16
    assert meta["eos_id"] == tokenizer.eos_id
    assert meta["sequences"] * meta["context_length"] == meta["count"]
    assert len(meta["document_boundaries"]) == meta["sequences"]
    assert all(isinstance(row, list) for row in meta["document_boundaries"])


def test_manifest_is_provenanced_and_does_not_claim_training(tmp_path: Path, tokenizer) -> None:
    tokenizer, _ = tokenizer
    root = tmp_path / "input"
    _write(root / "a.txt", ("Provenance document with known license text. " * 15))
    result = DataProgramme(_config(tmp_path, tokenizer)).run(command="pytest dry-run")
    manifest = result.manifest
    assert manifest["schema"] == "bubba-data-programme-1"
    assert manifest["training"] is False
    assert manifest["license"] == "test-license"
    assert manifest["source_manifest_hash"]
    assert manifest["tokenizer"]["hash"] == tokenizer.hash()
    assert manifest["counts"]["train_tokens"] > 0
    assert (tmp_path / "out" / "manifest.json").exists()
    assert any("20-50 GB" in note for note in manifest["limitations"])


def test_malformed_jsonl_is_reported_not_silently_dropped(tmp_path: Path, tokenizer) -> None:
    tokenizer, _ = tokenizer
    root = tmp_path / "input"
    (root / "bad.jsonl").parent.mkdir(parents=True, exist_ok=True)
    (root / "bad.jsonl").write_text("{not json}\n", encoding="utf-8")
    _write(root / "good.txt", ("A valid document that should not hide the malformed file. " * 8))
    with pytest.raises(IngestError):
        DataProgramme(_config(tmp_path, tokenizer)).run()


def test_short_corpus_reports_no_full_window(tmp_path: Path, tokenizer) -> None:
    tokenizer, _ = tokenizer
    root = tmp_path / "input"
    _write(root / "tiny.txt", "tiny but valid document")
    with pytest.raises(DataProgrammeError, match="full context-length"):
        DataProgramme(_config(tmp_path, tokenizer, min_chars=1, context_length=512)).run()


def test_cli_round_trip_writes_report(tmp_path: Path, tokenizer) -> None:
    tokenizer, tokenizer_dir = tokenizer
    root = tmp_path / "input"
    _write(root / "a.txt", ("CLI pipeline document with enough words for packing. " * 20))
    out = tmp_path / "out"
    report = tmp_path / "report.json"
    code = main(
        [
            "--input",
            str(root),
            "--out",
            str(out),
            "--tokenizer",
            str(tokenizer_dir),
            "--context-length",
            "16",
            "--sequences-per-shard",
            "1",
            "--max-chars",
            "100000",
            "--val-percent",
            "50",
            "--license",
            "test-license",
            "--report",
            str(report),
        ]
    )
    assert code == 0
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["training"] is False
    assert payload["counts"]["train_tokens"] > 0
    assert (out / "manifest.json").exists()
