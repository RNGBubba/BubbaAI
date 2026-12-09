"""One path bootstrap for every script in this folder (audit R-25).

A script run directly has ``scripts/`` on ``sys.path``, so ``from _bootstrap
import ROOT`` works. Importing it as ``scripts._bootstrap`` also works because
the repository root is added before anything else is imported.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def ensure_repo_on_path() -> Path:
    """Put the repository root first on ``sys.path`` and return it."""

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    return ROOT


ensure_repo_on_path()
