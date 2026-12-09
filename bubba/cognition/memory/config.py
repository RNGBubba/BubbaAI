"""Configuration for the persistent machine memory.

All paths live under the project root on E:. Nothing here requires torch, so the
memory service starts on a machine with no CUDA installation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ...budgets import BUDGET_TOKENS
from ...config import ProjectPaths


@dataclass(frozen=True)
class MemoryConfig:
    root: Path
    store: Path
    vault: Path
    inbox: Path
    reports: Path
    db_path: Path
    budgets: dict[str, int] = field(default_factory=lambda: dict(BUDGET_TOKENS))
    # Empty means "the registered default"; a hard-coded name drifts when the
    # default embedder is renamed.
    embedder: str = ""
    # ``max_chars`` was declared and never enforced; the per-item cap in the
    # retriever is the real limit, so the dead field is gone (ML-24).
    extractor_version: str = "bubba-memory-0.1"
    vector_compaction_ratio: float = 0.3
    # Evidence packs are an audit trail, not a log: keep the newest N and prune
    # the rest on a consolidation pass (ML-17 / GR-04).
    evidence_pack_retention: int = 20
    # An automatic session with no record activity for this long is closed on a
    # pass, so its working memory can be promoted (ML-19). 0 disables it.
    session_idle_seconds: int = 3600

    @classmethod
    def from_paths(cls, paths: ProjectPaths | None = None) -> MemoryConfig:
        paths = paths or ProjectPaths.from_env()
        store = paths.store
        return cls(
            root=paths.root,
            store=store,
            vault=paths.vault,
            inbox=paths.inbox,
            reports=paths.reports,
            db_path=store / "memory.sqlite3",
        )

    def ensure(self) -> None:
        for directory in (self.store, self.vault, self.inbox, self.reports):
            directory.mkdir(parents=True, exist_ok=True)
        (self.store / "raw").mkdir(parents=True, exist_ok=True)
        (self.store / "vectors").mkdir(parents=True, exist_ok=True)
        (self.inbox / "processed").mkdir(parents=True, exist_ok=True)

    def budget(self, name: str) -> int:
        if name not in self.budgets:
            raise KeyError(f"unknown budget {name!r}; known: {sorted(self.budgets)}")
        return self.budgets[name]
