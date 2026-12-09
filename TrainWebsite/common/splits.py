"""One eval/train split rule for the downloader and the trainer (TW-19, TW-24).

The dashboard estimates tokens and the trainer builds batches. They used to
carry two copies of the same arithmetic, and eval was always carved from the
*first* rows of the downloaded split. That threw away the head of the corpus and
ignored a dataset's own validation split.

Now both call :func:`split_bounds`. Eval is the **tail** of the downloaded rows,
so training keeps the head, and a recorded validation split wins when present.
"""

from __future__ import annotations


def eval_rows_for(total: int, validation_rows: int | None = None) -> int:
    """Return how many rows belong to eval for a dataset of ``total`` rows."""

    total = int(total or 0)
    if total <= 0:
        return 0
    if validation_rows and int(validation_rows) > 0:
        return min(int(validation_rows), max(1, total - 1))
    if total > 500:
        rows = max(8, min(2048, total // 50))
    else:
        rows = max(1, total // 5)
    return min(rows, max(1, total - 1))


def split_bounds(total: int, validation_rows: int | None = None) -> tuple[int, int]:
    """Return ``(eval_rows, train_rows)``; eval is the tail of the rows."""

    total = int(total or 0)
    if total <= 0:
        return 0, 0
    eval_rows = eval_rows_for(total, validation_rows)
    return eval_rows, max(1, total - eval_rows)
