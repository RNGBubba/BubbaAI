"""CLI wrapper for the Bubba data programme (no training, no weight writes)."""

from __future__ import annotations

import sys
from pathlib import Path

from _bootstrap import ROOT  # noqa: E402

from bubba.data_pipeline.pipeline import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
