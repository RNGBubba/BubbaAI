"""List the curated Hugging Face datasets for Unsloth Desktop.

Nothing is downloaded: Unsloth takes the dataset id, config and split directly.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "configs" / "hf_datasets.json"


def load() -> dict:
    payload = json.loads(CATALOG.read_text(encoding="utf-8"))
    keys = [(entry["id"], entry.get("subset", "")) for entry in payload["datasets"]]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate dataset id/subset in catalog")
    known = {entry["id"] for entry in payload["datasets"]}
    for stage, entries in payload["stages"].items():
        for entry in entries:
            base = entry.split("#", 1)[0]
            if base not in known:
                raise ValueError(f"stage {stage!r} names unknown dataset {base!r}")
    return payload


def label(entry: dict) -> str:
    suffix = f" / {entry['subset']}" if entry.get("subset") else ""
    return f"{entry['id']}{suffix}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=["smoke", "pretrain_1.785b", "anneal", "sft", "preference"]
    )
    parser.add_argument("--category")
    parser.add_argument("--ids-only", action="store_true")
    args = parser.parse_args()
    payload = load()
    if args.ids_only:
        entries = payload["datasets"]
        if args.category:
            entries = [entry for entry in entries if entry["category"] == args.category]
        for entry in entries:
            print(label(entry))
        return 0
    if args.stage:
        by_key = {(entry["id"], entry.get("subset", "")): entry for entry in payload["datasets"]}
        by_id: dict[str, dict] = {}
        for entry in payload["datasets"]:
            by_id.setdefault(entry["id"], entry)
        print(f"# {args.stage}")
        for item in payload["stages"][args.stage]:
            base, _, subset = item.partition("#")
            if subset:
                entry = dict(by_key[(base, subset)])
            else:
                entry = dict(by_id[base])
            print(f"{label(entry):<70} {entry['format']:<10} {entry['license']}")
        return 0
    categories = sorted({entry["category"] for entry in payload["datasets"]})
    for category in categories:
        if args.category and category != args.category:
            continue
        print(f"## {category}")
        for entry in payload["datasets"]:
            if entry["category"] == category:
                print(f"{label(entry):<70} {entry['size']:<32} {entry['license']}")
    print(f"\ntotal={len(payload['datasets'])} catalog={CATALOG.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
