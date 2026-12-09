"""No secret is committed (audit R-06).

The scan is a shape check, not a proof: it catches the common token prefixes.
CI runs the same test.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PATTERNS = {
    "huggingface": re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    "openai": re.compile(r"\bsk-[A-Za-z0-9]{20,}"),
    "github": re.compile(r"\bghp_[A-Za-z0-9]{20,}"),
    "aws": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
}

# Documentation and the audit quote the shapes on purpose.
SKIP_PREFIXES = ("audit/", "docs/", ".env.example", "tests/test_secrets_hygiene.py")
SKIP_SUFFIXES = (".safetensors", ".gguf", ".npz", ".parquet", ".png", ".jpg")


def _tracked_files() -> list[Path]:
    try:
        output = subprocess.run(
            ["git", "ls-files"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return [path for path in ROOT.rglob("*") if path.is_file()]
    return [ROOT / line for line in output.splitlines() if line]


def test_no_tracked_file_contains_a_token_shape():
    hits: list[str] = []
    for path in _tracked_files():
        relative = path.relative_to(ROOT).as_posix()
        if relative.startswith(SKIP_PREFIXES) or relative.endswith(SKIP_SUFFIXES):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for name, pattern in PATTERNS.items():
            if pattern.search(text):
                hits.append(f"{relative}: {name}")
    assert not hits, "possible secret in tracked files: " + ", ".join(hits)


def test_env_file_is_ignored_and_the_template_is_not():
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in ignored
    assert "!.env.example" in ignored
    template = (ROOT / ".env.example").read_text(encoding="utf-8")
    for name in ("BUBBA_ROOT", "BUBBA_LOG_LEVEL", "TRAINWEBSITE_ALLOW_UNVERIFIED"):
        assert name in template
