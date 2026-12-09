"""One identity normaliser for nodes, aliases and assertion subjects (GK-16).

Before this module the graph and the contradiction detector each normalised a
name in their own way, so the same entity could key differently in the two
tables. Both now call these functions.
"""

from __future__ import annotations

import re
import unicodedata

_PUNCT_RE = re.compile(r"[^\w\s-]+", re.UNICODE)


def normalize_name(value: str) -> str:
    """NFKC, casefold, punctuation to spaces, collapse whitespace."""

    text = unicodedata.normalize("NFKC", str(value)).casefold()
    text = _PUNCT_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_relation(value: str) -> str:
    """A relation key: lowercase, non-alphanumerics to underscores."""

    return re.sub(r"[^a-z0-9_]+", "_", str(value).casefold()).strip("_")
