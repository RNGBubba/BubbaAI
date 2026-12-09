"""Write the blueprint 9.6 manifests for both 1.785B 256K exports.

This adds only new manifest files. It never loads or writes model weights beyond
reading them for per-file hashes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from _bootstrap import ROOT  # noqa: E402

from bubba.release_manifest import data_manifest, write_manifest  # noqa: E402


def main() -> int:
    data = data_manifest(ROOT)
    reports = ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "data_manifest.json").write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    for name, report_name in (
        ("bubba-1_785b-256k-non-moe", "release_manifest_non_moe.json"),
        ("bubba-1_785b-256k-with-moe", "release_manifest_with_moe.json"),
    ):
        export = ROOT / "exports" / name
        manifest = write_manifest(export, root=ROOT, data=data)
        (reports / report_name).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            f"{name}: files={len(manifest['files'])} "
            f"params={manifest['parameter_count']} "
            f"stage={manifest['training_stage']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
