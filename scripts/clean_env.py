"""Report, and optionally remove, the local caches that grow without a policy.

Dry run by default (audit R-15). ``--apply`` is required to delete anything.

    python scripts/clean_env.py
    python scripts/clean_env.py --apply
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from _bootstrap import ensure_repo_on_path

ensure_repo_on_path()

from bubba.util import human_bytes  # noqa: E402

# ``.cache`` already contains ``.cache/pip``; listing both double-counts it.
TARGETS = (
    ".cache",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "unsloth_compiled_cache",
)


def _size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for child in path.rglob("*"):
        try:
            if child.is_file():
                total += child.stat().st_size
        except OSError:
            continue
    return total


def plan(root: Path) -> list[dict[str, object]]:
    """Return one row per existing target, with its size and action."""

    rows: list[dict[str, object]] = []
    for relative in TARGETS:
        path = root / relative
        if not path.exists():
            continue
        rows.append(
            {
                "path": relative,
                "bytes": _size(path),
                "action": "delete" if path.is_dir() else "delete",
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report or remove local caches")
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--apply", action="store_true", help="actually delete")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    rows = plan(root)
    total = sum(int(row["bytes"]) for row in rows)
    for row in rows:
        print(f"{row['action']:6} {human_bytes(int(row['bytes'])):>10}  {row['path']}")
    print(f"total {human_bytes(total)} in {len(rows)} targets (dry_run={not args.apply})")
    if not args.apply:
        return 0
    for row in rows:
        path = root / str(row["path"])
        try:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
        except OSError as exc:
            print(f"could not remove {row['path']}: {exc}", file=sys.stderr)
            return 1
    print(f"removed {len(rows)} targets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
