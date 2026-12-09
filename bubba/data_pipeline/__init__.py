"""The Bubba data programme: ingest, clean, deduplicate, tokenize and pack.

This module is deliberately separate from the training loop. It produces
uint16 shards and a manifest that a training run can consume; it never creates
an optimizer, updates a weight or writes into an export folder.
"""

from .pipeline import (
    CleanStats,
    CorpusDocument,
    DataProgramme,
    DataProgrammeError,
    IngestError,
    PipelineConfig,
    PipelineResult,
    SourceRecord,
    clean_text,
    ingest_path,
    pack_tokens,
)

__all__ = [
    "CleanStats",
    "CorpusDocument",
    "DataProgramme",
    "DataProgrammeError",
    "IngestError",
    "PipelineConfig",
    "PipelineResult",
    "SourceRecord",
    "clean_text",
    "ingest_path",
    "pack_tokens",
]
