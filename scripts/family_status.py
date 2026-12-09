"""Print and persist the 19-family implementation status."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from _bootstrap import ROOT  # noqa: E402

from bubba.modeling.families import family_status  # noqa: E402


def main() -> int:
    payload = family_status()
    path = ROOT / "reports" / "families" / "status.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for family in payload["families"]:
        print(
            f"{family['id']:02d} {family['name']:<18} {family['kind']:<10} "
            f"{family['training']:<9} {family['implementation']}"
        )
    for sidecar in payload["sidecars"]:
        print(
            f"    sidecar {sidecar['name']:<16} {sidecar['kind']:<14} "
            f"family={sidecar['family'] or '-'}"
        )
    print(
        f"total={payload['count']} sidecars={payload['sidecar_count']} "
        f"report={path.relative_to(ROOT)}"
    )
    return 0 if payload["count"] == 19 and payload["sidecar_count"] == 11 else 1


if __name__ == "__main__":
    raise SystemExit(main())
