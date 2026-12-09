#!/usr/bin/env python
"""Wrapper for the inference-only Bubba serving CLI."""

from __future__ import annotations

import sys
from pathlib import Path

from _bootstrap import ROOT  # noqa: E402

from bubba.serving.__main__ import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
