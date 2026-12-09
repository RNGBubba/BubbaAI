"""Evaluate both 1.785B 256K exports on held-out WikiText-2 and sidecar ablations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from _bootstrap import ROOT  # noqa: E402

from bubba.evaluation.harness import EvalConfig, evaluate_checkpoint  # noqa: E402
from bubba.util import now_iso  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            str(ROOT / "exports" / "bubba-1_785b-256k-non-moe"),
            str(ROOT / "exports" / "bubba-1_785b-256k-with-moe"),
        ],
    )
    parser.add_argument("--heldout", default=str(ROOT / "data" / "eval" / "wikitext2-valid.txt"))
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--max-windows", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default=str(ROOT / "reports" / "eval" / "evaluation.json"))
    args = parser.parse_args()
    reports = []
    for model_path in args.models:
        config = EvalConfig(
            model=Path(model_path),
            heldout=Path(args.heldout),
            seq_len=args.seq_len,
            max_windows=args.max_windows,
            device=args.device,
            ablate=True,
        )
        print(f"evaluating {model_path}", file=sys.stderr)
        report = evaluate_checkpoint(config)
        report["command"] = " ".join(
            [
                sys.executable,
                str(Path(__file__)),
                "--models",
                *args.models,
                "--heldout",
                args.heldout,
                "--seq-len",
                str(args.seq_len),
                "--max-windows",
                str(args.max_windows),
                "--device",
                args.device,
            ]
        )
        reports.append(report)
    payload = {
        "claim": "held-out loss/perplexity and in-memory sidecar ablations for both 256K exports",
        "created_at": now_iso(),
        "heldout": args.heldout,
        "device": args.device,
        "samples": sum(int(report.get("samples", 0)) for report in reports),
        "control": "same checkpoint with each sidecar disabled in memory",
        "result": "measured",
        "results": reports,
        "limitations": [
            "random initialization: losses measure the harness and architecture, not capability",
            "no benchmark suites were run because there is no trained checkpoint or licensed data",
            "ablation changes only in-memory gates; weights are never written",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
