"""Gate 7 evidence: run the J-space readouts on a tiny model and save the result.

This is the artifact the audit said was missing (JS-13). It runs the real code
paths -- forward-hook capture, the logit lens, the averaged Jacobian row and the
stability aggregate -- on a small random model, writes ``reports/jspace/eval.json``
and exits non-zero if any structural check fails.

It is not a capability benchmark and it makes no claim about a trained model.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

try:  # run as a script
    from _bootstrap import ROOT  # noqa: E402

except ModuleNotFoundError:  # imported as scripts.jspace_eval
    from scripts._bootstrap import ROOT  # noqa: E402

import torch  # noqa: E402

from bubba.cognition.jspace.hooks import ActivationMonitor  # noqa: E402
from bubba.cognition.jspace.jacobian import jacobian_average  # noqa: E402
from bubba.cognition.jspace.lens import aggregate_stability, logit_lens  # noqa: E402
from bubba.config import ModelConfig  # noqa: E402
from bubba.modeling import BubbaForCausalLM  # noqa: E402
from bubba.modeling.architecture import ArchitectureSpec  # noqa: E402

TINY = ModelConfig(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    vocab_size=512,
    max_position_embeddings=256,
)

PROMPTS = (
    (1, 2, 3, 4, 5, 6),
    (7, 8, 9, 10, 11),
    (12, 13, 14, 15, 16, 17, 18),
)


def build_model() -> BubbaForCausalLM:
    torch.manual_seed(0)
    spec = ArchitectureSpec(
        name="jspace-eval",
        version="test",
        modules=(),
        policy={},
        parameter_budget={},
    )
    model = BubbaForCausalLM(TINY, architecture=spec, with_sidecars=False)
    model.eval()
    return model


def run(out_dir: Path) -> dict:
    model = build_model()
    monitor = ActivationMonitor(model, max_layers=4)
    reports = []
    prompt_rows = []
    for tokens in PROMPTS:
        ids = torch.tensor([list(tokens)])
        capture = monitor.capture(ids, layers=[0, 1, 2, 3], positions=[-1])
        report = logit_lens(model, capture, top_k=3)
        reports.append(report)
        with torch.no_grad():
            out = model(input_ids=ids)
            logits = getattr(out, "logits", out)
            own = logits[0, -1].argmax().item()
        prompt_rows.append(
            {
                "tokens": len(tokens),
                "input_sha256": capture.input_sha256,
                "lens_top1": int(report.final_top1[-1]),
                "model_top1": int(own),
                "matches_model": int(report.final_top1[-1]) == int(own),
                "stability": round(float(report.stability()), 6),
            }
        )

    stability = aggregate_stability(reports)
    matrix = jacobian_average(
        model,
        [torch.tensor([list(tokens)]) for tokens in PROMPTS],
        layer=0,
        target_token=7,
        position=-1,
        seeds=(0, 1),
    )
    matrix_path = matrix.save(out_dir / f"jacobian_L{matrix.layer}_T{matrix.target_token}.npz")

    checks = {
        "lens_matches_the_model_head": all(row["matches_model"] for row in prompt_rows),
        "stability_in_range": 0.0 <= stability["mean"] <= 1.0,
        "jacobian_row_nonzero": float(matrix.matrix.norm()) > 0.0,
        "jacobian_saved": matrix_path.exists(),
        "matrix_rows_match_prompts_and_seeds": matrix.rows == len(PROMPTS) * 2,
    }
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": {
            "layers": TINY.num_hidden_layers,
            "hidden_size": TINY.hidden_size,
            "vocab_size": TINY.vocab_size,
            "sidecars": False,
            "weights": "random, untrained",
        },
        "prompts": prompt_rows,
        "lens": {
            "layers": sorted(reports[0].layers),
            "stability": stability,
        },
        "jacobian": {
            **matrix.to_dict(),
            "file": matrix_path.relative_to(ROOT).as_posix()
            if matrix_path.is_relative_to(ROOT)
            else str(matrix_path),
        },
        "gate7": {
            "pass": all(checks.values()),
            "checks": checks,
            "claim": (
                "logit lens + one averaged exact Jacobian row + additive steering "
                "with a matched random control; no averaged J-lens"
            ),
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    out_dir = Path(args[0]) if args else ROOT / "reports" / "jspace"
    payload = run(out_dir)
    gate = payload["gate7"]
    print(
        f"jspace eval: pass={gate['pass']} stability_mean={payload['lens']['stability']['mean']:.3f} "
        f"report={out_dir / 'eval.json'}"
    )
    for name, ok in gate["checks"].items():
        if not ok:
            print(f"FAILED check: {name}", file=sys.stderr)
    return 0 if gate["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
