"""Measure the five recurrent kernels against the same step/parallel contract."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch  # noqa: E402
from _bootstrap import ROOT  # noqa: E402

from bubba.modeling.lrc import build_kernel  # noqa: E402


def measure(name: str, hidden: int = 64, heads: int = 4, length: int = 16) -> dict[str, object]:
    torch.manual_seed(0)
    kernel = build_kernel(name, hidden, num_heads=heads)
    x = torch.randn(2, length, hidden)
    parallel = kernel.parallel(x)
    state = kernel.initial_state(2, x.device, x.dtype)
    stepped = []
    for position in range(length):
        state, value = kernel.step(state, x[:, position, :])
        stepped.append(value)
    stacked = torch.stack(stepped, dim=1)
    changed = x.clone()
    changed[:, -1] += 1.0
    perturbed = kernel.parallel(changed)
    return {
        "kernel": name,
        "parameters": sum(p.numel() for p in kernel.parameters()),
        "step_parallel_max_abs": float((parallel - stacked).abs().max().detach()),
        "causal_earlier_equal": bool(torch.equal(parallel[:, :-1], perturbed[:, :-1])),
        "finite": bool(torch.isfinite(parallel).all()),
    }


def main() -> int:
    results = [measure(name) for name in ("gdn", "mamba3", "rwkv7", "retnet", "lstm")]
    report = {"hidden": 64, "heads": 4, "length": 16, "kernels": results}
    path = ROOT / "reports" / "families" / "kernels.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if all(item["causal_earlier_equal"] and item["finite"] for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
