"""Compare a with-MoE and a pruned non-MoE HF export.

Sidecar indices shift when MoE modules are removed, so compare tensors by their
module path with the sidecar index normalized. The base core must match exactly;
every shared sidecar tensor must also match exactly for a controlled ablation.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parent.parent
SIDECAR = re.compile(r"model\.bus\.sidecars\.(\d+)\.")


def _sidecar_names(directory: Path) -> list[str]:
    export = json.loads((directory / "bubba_export.json").read_text(encoding="utf-8"))
    architecture = export.get("architecture")
    if not architecture:
        architecture = json.loads((directory / "config.json").read_text(encoding="utf-8"))[
            "architecture"
        ]
    return [module["name"] for module in architecture["modules"]]


def normalized(key: str, names: list[str]) -> str:
    def replace(match: re.Match[str]) -> str:
        return f"model.bus.sidecars.{names[int(match.group(1))]}."

    return SIDECAR.sub(replace, key)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--non-moe", default=str(ROOT / "exports" / "bubba-1_785b-256k-non-moe"))
    parser.add_argument("--with-moe", default=str(ROOT / "exports" / "bubba-1_785b-256k-with-moe"))
    parser.add_argument("--report", default=str(ROOT / "reports" / "hf" / "model_pair.json"))
    args = parser.parse_args()

    a_root = Path(args.non_moe)
    b_root = Path(args.with_moe)
    a_names = _sidecar_names(a_root)
    b_names = _sidecar_names(b_root)
    a_dir = a_root / "model.safetensors"
    b_dir = b_root / "model.safetensors"
    with (
        safe_open(str(a_dir), framework="pt", device="cpu") as a,
        safe_open(str(b_dir), framework="pt", device="cpu") as b,
    ):
        a_keys = set(a.keys())
        b_keys = set(b.keys())
        a_norm = {normalized(key, a_names): key for key in a_keys}
        b_norm = {normalized(key, b_names): key for key in b_keys}
        shared = sorted(set(a_norm) & set(b_norm))
        unequal = []
        for name in shared:
            left = a.get_tensor(a_norm[name])
            right = b.get_tensor(b_norm[name])
            if (
                left.shape != right.shape
                or left.dtype != right.dtype
                or not torch.equal(left, right)
            ):
                unequal.append(name)
        base_keys = [name for name in shared if "model.bus." not in name]
        sidecar_keys = [name for name in shared if "model.bus." in name]
        moe_keys = [key for key in b_keys - a_keys if "moe" in key.lower()]
        result = {
            "non_moe": str(Path(args.non_moe).resolve()),
            "with_moe": str(Path(args.with_moe).resolve()),
            "keys_non_moe": len(a_keys),
            "keys_with_moe": len(b_keys),
            "base_tensors": len(base_keys),
            "shared_sidecar_tensors": len(sidecar_keys),
            "unequal": unequal[:50],
            "moe_tensors_absent_from_non_moe": len(moe_keys),
            "status": "ok" if not unequal else "failed",
        }
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
