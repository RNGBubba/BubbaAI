# Changelog

All notable changes to this project. Format: Keep a Changelog; versions follow
the package version in `pyproject.toml`.

## Unreleased

### Added

- `docs/`: ARCHITECTURE, MEMORY, TRAINING, GATES, DECISIONS, MODEL_CARD,
  HANDOFF, RELEASING. Closes R-04, FS-16, FS-26, R-17.
- `LICENSE` (Apache-2.0), `NOTICE` (llama.cpp MIT), `CONTRIBUTING.md`,
  `SECURITY.md`, `.gitattributes`, `.python-version`, `requirements.lock`.
  Closes R-03, R-22.
- `.github/workflows/ci.yml`: Python 3.10/3.12 on Ubuntu and Windows, compile
  check and the full test suite. Closes T-01.
- `tests/conftest.py`, `tests/test_docs.py`, `tests/test_jobs.py`.
- `model` extra in `pyproject.toml` for torch/transformers/tokenizers/safetensors.

### Changed

- `pyproject.toml`: `testpaths` now includes `TrainWebsite/tests`, so its 11
  tests run. `--strict-markers` is on. Closes T-06, T-17.
- `README.md`: the intro no longer says the repository does not train; it names
  `TrainWebsite/` and adds a repository map. Closes R-05.
- The eval split is now the tail of the rows (or the dataset's validation split)
  and one `split_bounds()` is shared by the dashboard and the trainer. This
  changes the train/eval split of any run started before this change. Closes
  TW-19, TW-24.
- The blueprint coverage matrix lives only in `reports/blueprint_coverage.md`;
  the README links to it. Closes R-16.

### Fixed

- Documented the supported interpreter (3.12) and locked the working set, so a
  fresh environment can be rebuilt. Closes R-02.

## 0.1.0

- Initial public snapshot: 1.785B interface exports (untrained), memory system,
  cognition layer, serving layer, training console, audit reports.
