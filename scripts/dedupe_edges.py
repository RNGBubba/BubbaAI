"""Find, and optionally close, duplicate open facts in the knowledge graph.

Dry run by default (audit GK-14). A duplicate is two edges with the same
``(src, dst, relation)`` and no ``valid_to``. The newest row keeps the fact;
the older rows get a ``valid_to`` and their sources move to the kept row.

The unique index ``idx_edge_open_fact`` cannot be created while a duplicate
exists, so run this on a copy, then on the real store, before the next open.

    python scripts/dedupe_edges.py --store backups/store-2026-12-09/store
    python scripts/dedupe_edges.py --store backups/store-2026-12-09/store --apply

Never point this at the live store while the app runs: copy ``store/`` first.
The script refuses a path under the project ``store/`` unless
``BUBBA_ALLOW_LIVE_STORE=1`` is set.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path

from _bootstrap import ROOT, ensure_repo_on_path

ensure_repo_on_path()

from bubba.util import now_iso  # noqa: E402


def _refuse_live(path: Path) -> None:
    live = (ROOT / "store").resolve()
    try:
        path.resolve().relative_to(live)
    except ValueError:
        return
    if os.environ.get("BUBBA_ALLOW_LIVE_STORE") != "1":
        raise SystemExit(
            f"refusing to touch {path}: copy store/ to a backup and pass the copy, "
            "or set BUBBA_ALLOW_LIVE_STORE=1 if the app is stopped"
        )


def plan(connection: sqlite3.Connection) -> list[dict]:
    """Return one action per duplicate open fact. Reads only."""

    rows = connection.execute(
        "SELECT id, src, dst, relation, valid_from, created_at FROM graph_edge "
        "WHERE valid_to IS NULL ORDER BY created_at DESC, id DESC"
    ).fetchall()
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["src"], row["dst"], row["relation"]), []).append(dict(row))
    actions: list[dict] = []
    for (src, dst, relation), group in sorted(groups.items()):
        if len(group) < 2:
            continue
        keep = group[0]
        for duplicate in group[1:]:
            actions.append(
                {
                    "keep": keep["id"],
                    "close": duplicate["id"],
                    "fact": {"src": src, "dst": dst, "relation": relation},
                }
            )
    return actions


def apply(connection: sqlite3.Connection, actions: list[dict]) -> dict:
    """Close the older duplicate and move its sources to the kept row."""

    closed = 0
    moved = 0
    stamp = now_iso()
    with connection:
        for action in actions:
            moved += connection.execute(
                "INSERT OR IGNORE INTO graph_edge_source(edge_id, source_record) "
                "SELECT ?, source_record FROM graph_edge_source WHERE edge_id = ?",
                (action["keep"], action["close"]),
            ).rowcount
            connection.execute(
                "UPDATE graph_edge SET valid_to = ? WHERE id = ? AND valid_to IS NULL",
                (stamp, action["close"]),
            )
            connection.execute(
                "DELETE FROM graph_edge_source WHERE edge_id = ?", (action["close"],)
            )
            closed += 1
    return {"closed": closed, "sources_moved": moved}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plan or apply duplicate-edge cleanup")
    parser.add_argument("--store", required=True, help="a copy of a store directory")
    parser.add_argument("--apply", action="store_true", help="close the duplicates")
    args = parser.parse_args(argv)

    store = Path(args.store).expanduser()
    _refuse_live(store)
    db_path = store / "memory.sqlite3" if store.is_dir() else store
    if not db_path.is_file():
        print(f"no memory.sqlite3 at {db_path}", file=sys.stderr)
        return 2
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    try:
        actions = plan(connection)
        payload: dict = {
            "dry_run": not args.apply,
            "duplicates": len(actions),
            "actions": actions,
            "store": str(db_path),
        }
        if args.apply:
            payload["applied"] = apply(connection, actions)
    finally:
        connection.close()
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
