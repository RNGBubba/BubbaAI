"""Retire a vector shard left behind by an embedder rename (audit N-ML-02).

The embedder is now ``hashing-1024-v3`` (GR-12 changed the character shingles).
The index keys on the model name, so an existing store keeps its old vectors in
``vectors/hashing-1024/`` and has none for the active model. Nothing reads the
old shard again: a consolidation pass or the daemon re-embeds into the new one.

Dry run by default. ``--apply`` deletes the stale shard folder only. The script
never opens or changes ``memory.sqlite3``.

    python scripts/retire_embedder_shard.py --store store                # dry run
    python scripts/retire_embedder_shard.py --store store --apply        # delete

The script refuses a path under the project ``store/`` unless
``BUBBA_ALLOW_LIVE_STORE=1`` is set. Copy the store first.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from _bootstrap import ROOT, ensure_repo_on_path

ensure_repo_on_path()

from bubba.cognition.memory.embeddings import get_embedder  # noqa: E402


def _refuse_live(path: Path) -> None:
    live = (ROOT / "store").resolve()
    try:
        path.resolve().relative_to(live)
    except ValueError:
        return
    if os.environ.get("BUBBA_ALLOW_LIVE_STORE") != "1":
        print(
            f"refusing a path under the live store: {path}\n"
            "Copy the store first and point --store at the copy:\n"
            "  python scripts/backup_memory.py --verify\n"
            "  python scripts/retire_embedder_shard.py --store backups/<stamp>/store --apply"
        )
        raise SystemExit(2)


def _size(path: Path) -> int:
    total = 0
    for child in path.rglob("*"):
        if child.is_file():
            try:
                total += child.stat().st_size
            except OSError:
                continue
    return total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", required=True, help="store directory holding vectors/")
    parser.add_argument(
        "--apply", action="store_true", help="delete the stale shard (default: dry run)"
    )
    parser.add_argument(
        "--retire",
        action="append",
        default=None,
        help="model name to retire; repeatable (default: every shard but the active one)",
    )
    args = parser.parse_args(argv)

    store = Path(args.store)
    _refuse_live(store)
    vectors = store / "vectors"
    if not vectors.is_dir():
        print(f"nothing to do: {vectors} does not exist")
        return 0

    active = get_embedder(None).name
    wanted = set(args.retire) if args.retire else None
    stale = [
        folder
        for folder in sorted(vectors.iterdir())
        if folder.is_dir() and folder.name != active and (wanted is None or folder.name in wanted)
    ]

    print(f"store:  {store.resolve()}")
    print(f"active embedder: {active}")
    if not stale:
        print("nothing to retire: every shard belongs to the active embedder")
        return 0

    print(f"{'delete' if args.apply else 'would delete'}:")
    for folder in stale:
        print(f"  {folder.name}/  {_size(folder) / 1024:.1f} KiB")
    print(
        "\nvector_entry rows for a retired model stay in the database and are never read again.\n"
        "The next consolidation pass re-embeds the records into the active shard:\n"
        "  bubba memory pass"
    )
    if not args.apply:
        print("\ndry run: nothing was deleted. Add --apply to delete the folders above.")
        return 0
    for folder in stale:
        shutil.rmtree(folder)
        print(f"deleted {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
