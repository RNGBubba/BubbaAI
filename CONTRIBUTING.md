# Contributing

## Setup

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -e ".[dev,model]"
.venv/Scripts/python.exe -m pytest -q
```

Python 3.12 is the supported interpreter (`.python-version`). The library and
the memory tests run without a GPU; the model tests build on the `meta` device.

## Before you send a change

1. `python -m pytest -q` is green. It runs `tests/` and `TrainWebsite/tests/`.
2. `python -m compileall -q bubba scripts` is clean.
3. New behaviour has a test that fails before the change.
4. No new dependency without a reason in the commit message.
5. No writes into `exports/`, no writes to `store/` from a test.

## Style

- Match the file you are editing. The code base uses `from __future__ import
  annotations`, type hints on public functions, and short docstrings.
- Do not rename public functions or move modules unless the change needs it.
- Keep claims honest: if a number is not measured, say so in the docstring.

## Commits

One logical change per commit. The message names the finding IDs it closes, for
example `fix(memory): close ML-01, ML-06 — evidence fence and forgotten text`.

## Data

Never commit weights, `checkpoints/`, `store/` or dataset shards. `.gitignore`
already excludes them; do not override it.
