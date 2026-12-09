# Handoff

Read this first if you are picking the project up.

## Where things stand

- The model graph is real and parameter-accounted; the weights are untrained.
- The memory system is real and tested; it is not connected to inference.
- The training console works on this machine; it has no auth (accepted risk).
- There is no trained base. Nothing here demonstrates language quality.

## Read in this order

1. `README.md` — what exists and what is not claimed.
2. `docs/ARCHITECTURE.md` — the layers and the request path.
3. `docs/MEMORY.md` — the six stores and the write path.
4. `docs/TRAINING.md` — how to run a training job.
5. `docs/GATES.md` — what may be claimed.
6. `audit/README.md` and `audit/consolidated-findings.md` — 252 findings, ranked.
7. `audit/fix-plan.md` — the ordered repair plan.

## The three things that matter most

1. **The memory-to-inference pipe is missing.** `EvidencePack.prompt_block()`
   has no caller; `CognitionRuntime` is built only in a test. Until that is
   fixed, the product cannot answer with citations.
2. **The shipped exports contradict their own policy.** Every gate is open at
   `alpha = 1.0` while the metadata says gates start shut.
3. **Nothing guards a change.** There is now git and CI; keep them green.

## Environment

- Python 3.12 is the supported interpreter (`.python-version`).
- `.venv` (3.15.2) runs the library tests; `.venv-unsloth` (3.12.10) runs the
  model stack.
- `pip install -e ".[dev,model]"` then `python -m pytest -q`.
- The console: `.\TrainWebsite\start.ps1`, then <http://127.0.0.1:8765>.

## Do not

- Do not write into `exports/`.
- Do not open `store/memory.sqlite3` read-write from a viewer or a script.
- Do not run the trainer while another run is active.
- Do not claim a capability that has no report behind it.

## Backup

A pre-fix copy of source, configs, tests, audit and the live store is at
`<repo-root>`. Git history starts at the baseline commit.
