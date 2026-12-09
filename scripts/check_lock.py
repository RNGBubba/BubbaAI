"""Check that `requirements.lock` targets the interpreter the project declares (N-R-02).

`requirements.lock` starts with a small header::

    # interpreter: 3.12.10
    # extra-index: https://download.pytorch.org/whl/cu132

This script compares that header with `.python-version` and with
``requires-python`` in `pyproject.toml`, and fails on a mismatch. The point is
that a lock frozen on one interpreter and declared for another cannot pass
silently again.

Usage::

    python scripts/check_lock.py
    python scripts/check_lock.py --lock path/to/requirements.lock
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INTERPRETER = re.compile(r"^#\s*interpreter:\s*(\d+)\.(\d+)(?:\.(\d+))?\s*$", re.M)
EXTRA_INDEX = re.compile(r"^#\s*extra-index:\s*(\S+)\s*$", re.M)
VERSION = re.compile(r"^[A-Za-z].*==[0-9][^\s#;]*$", re.M)

try:  # `tomllib` is 3.11+; the `dev` extra installs `tomli` on 3.10.
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - 3.10 only
    import tomli as tomllib  # type: ignore[no-redef]


def _declared_python(root: Path) -> tuple[int, int]:
    text = (root / ".python-version").read_text(encoding="utf-8").strip()
    parts = text.split(".")
    return int(parts[0]), int(parts[1])


def _requires_python(root: Path) -> str:
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    return str(data.get("project", {}).get("requires-python", ""))


def check(lock: Path, root: Path = ROOT) -> list[str]:
    """Return a list of problems; an empty list means the lock agrees."""

    if not lock.is_file():
        return [f"no lock file at {lock}"]
    text = lock.read_text(encoding="utf-8")
    problems: list[str] = []

    match = INTERPRETER.search(text)
    if match is None:
        problems.append(
            "the lock has no '# interpreter: X.Y.Z' header, so the interpreter it "
            "was frozen on is unknown"
        )
    else:
        frozen = (int(match.group(1)), int(match.group(2)))
        declared = _declared_python(root)
        if frozen != declared:
            problems.append(
                f"the lock was frozen on Python {match.group(1)}.{match.group(2)} but "
                f".python-version declares {declared[0]}.{declared[1]}; re-freeze on the "
                "declared interpreter"
            )

    requires = _requires_python(root)
    floor = re.match(r"^>=\s*(\d+)\.(\d+)", requires.strip())
    if floor is not None:
        low = (int(floor.group(1)), int(floor.group(2)))
        declared = _declared_python(root)
        if declared < low:
            problems.append(
                f".python-version {declared[0]}.{declared[1]} is below "
                f"requires-python {requires.strip()}"
            )
    else:
        problems.append(f"cannot read a '>=' floor from requires-python {requires!r}")

    pins = VERSION.findall(text)
    local = [pin for pin in pins if "+" in pin]
    if local and EXTRA_INDEX.search(text) is None:
        problems.append(
            f"{len(local)} pin(s) carry a local version (for example {local[0]!r}) that "
            "PyPI does not host, but the lock names no '# extra-index:' line"
        )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the lock file's interpreter header")
    parser.add_argument("--lock", default=str(ROOT / "requirements.lock"))
    args = parser.parse_args(argv)

    lock = Path(args.lock)
    problems = check(lock, ROOT)
    if problems:
        print(f"{lock}: NOT OK")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    text = lock.read_text(encoding="utf-8")
    match = INTERPRETER.search(text)
    assert match is not None
    print(
        f"{lock}: OK - frozen on Python {match.group(0).split(':', 1)[1].strip()}, "
        f"{len(VERSION.findall(text))} pins, {len(EXTRA_INDEX.findall(text))} extra index"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
