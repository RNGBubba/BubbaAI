"""The documentation the code points at must exist.

Two places reference documents by path:

* ``bubba.cognition.memory.vault_mirror.PROJECT_SOURCES`` copies them into the
  Obsidian vault.
* ``scripts/prepare_smoke_data.py`` globs them into the tokenizer smoke corpus.

Both silently skipped a missing file before this test existed (audit R-04,
FS-16, FS-26, R-28).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bubba.cognition.memory.vault_mirror import PROJECT_SOURCES

ROOT = Path(__file__).resolve().parents[1]

# Kept in sync with scripts/prepare_smoke_data.py::gather_documents.
SMOKE_PATTERNS = (
    "BUBBA_CUSTOM_256K_BLUEPRINT.md",
    "README.md",
    "MODEL_CARD.md",
    "HANDOFF.md",
    "docs/*.md",
    "bubba/**/*.py",
    "tests/*.py",
    "scripts/*.py",
    "configs/*.json",
)


@pytest.mark.parametrize("relative,_title", PROJECT_SOURCES)
def test_project_source_exists(relative: str, _title: str) -> None:
    path = ROOT / relative
    assert path.is_file(), (
        f"{relative} is listed in vault_mirror.PROJECT_SOURCES but does not exist; "
        "the vault mirror would silently skip it"
    )


@pytest.mark.parametrize("pattern", SMOKE_PATTERNS)
def test_smoke_glob_matches_at_least_one_file(pattern: str) -> None:
    matches = [path for path in ROOT.glob(pattern) if path.is_file()]
    assert matches, f"prepare_smoke_data pattern {pattern!r} matches no file"


def test_smoke_patterns_still_match_the_script() -> None:
    """Catch drift between this test's list and the script's own list."""

    source = (ROOT / "scripts" / "prepare_smoke_data.py").read_text(encoding="utf-8")
    for pattern in SMOKE_PATTERNS:
        assert f'"{pattern}"' in source, (
            f"{pattern!r} is no longer in scripts/prepare_smoke_data.py; update this test"
        )


def test_docs_are_not_empty() -> None:
    docs = sorted((ROOT / "docs").glob("*.md"))
    assert len(docs) >= 7, f"expected the seven referenced docs, found {len(docs)}"
    for path in docs:
        assert path.stat().st_size > 200, f"{path.name} is a stub"
