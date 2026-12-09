"""Plan checkpoint and job pruning (audit T-13).

Dry run by default: it prints what it would remove and how many bytes that
frees. Nothing is deleted unless ``--apply`` is passed.

Usage::

    python scripts/prune.py
    python scripts/prune.py --apply --keep-latest 2 --keep-best 1
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from _bootstrap import ROOT


def _tree_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _best_step(run: Path) -> str | None:
    """Return the step folder named by ``status.json``'s ``best_step``, if any."""

    status = run / "status.json"
    if not status.is_file():
        return None
    try:
        payload = json.loads(status.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    best = payload.get("best_step")
    return str(best) if best is not None else None


def scan(checkpoints: Path) -> dict:
    """Report what the planner sees, so a zero-action run is explainable."""

    runs = 0
    steps = 0
    if checkpoints.is_dir():
        for run in checkpoints.iterdir():
            if run.is_dir():
                runs += 1
                steps += sum(1 for path in run.iterdir() if path.is_dir())
    return {"runs": runs, "steps": steps}


def plan(
    checkpoints: Path,
    jobs: Path,
    *,
    keep_latest: int = 3,
    keep_best: int = 1,
    job_days: int = 30,
    now: float | None = None,
) -> list[dict]:
    """Return the actions a prune would take. Pure: it deletes nothing."""

    now = time.time() if now is None else now
    actions: list[dict] = []

    if checkpoints.is_dir():
        for run in sorted(path for path in checkpoints.iterdir() if path.is_dir()):
            steps = sorted(
                (path for path in run.iterdir() if path.is_dir()),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
            keep = set(steps[: max(0, keep_latest)])
            if keep_best > 0:
                best = _best_step(run)
                for step in steps:
                    if best is not None and step.name == best:
                        keep.add(step)
            for step in steps:
                if step not in keep:
                    actions.append(
                        {
                            "kind": "checkpoint",
                            "path": str(step),
                            "bytes": _tree_bytes(step),
                            "reason": f"not in the newest {keep_latest} and not the best step",
                        }
                    )

    if jobs.is_dir():
        cutoff = now - job_days * 86400
        for job in sorted(jobs.glob("*.json")):
            if job.stat().st_mtime < cutoff:
                actions.append(
                    {
                        "kind": "job",
                        "path": str(job),
                        "bytes": job.stat().st_size,
                        "reason": f"older than {job_days} days",
                    }
                )

    return actions


def apply(actions: list[dict]) -> dict:
    """Delete the planned paths. Returns what was removed."""

    removed = 0
    freed = 0
    for action in actions:
        path = Path(action["path"])
        if not path.exists():
            continue
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        removed += 1
        freed += int(action["bytes"])
    return {"removed": removed, "freed_bytes": freed}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plan or apply checkpoint and job pruning")
    parser.add_argument("--checkpoints", default=str(ROOT / "checkpoints"))
    parser.add_argument("--jobs", default=str(ROOT / "TrainWebsite" / "data" / "jobs"))
    parser.add_argument("--keep-latest", type=int, default=3)
    parser.add_argument("--keep-best", type=int, default=1)
    parser.add_argument("--job-days", type=int, default=30)
    parser.add_argument("--apply", action="store_true", help="delete the planned paths")
    args = parser.parse_args(argv)

    actions = plan(
        Path(args.checkpoints),
        Path(args.jobs),
        keep_latest=args.keep_latest,
        keep_best=args.keep_best,
        job_days=args.job_days,
    )
    payload: dict = {
        "dry_run": not args.apply,
        "actions": actions,
        "would_free_bytes": sum(int(action["bytes"]) for action in actions),
        "free_bytes": shutil.disk_usage(ROOT).free,
        "scanned": scan(Path(args.checkpoints)),
    }
    if args.apply:
        payload["applied"] = apply(actions)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
