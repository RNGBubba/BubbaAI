# Configuration

Two kinds of configuration: model geometry in `configs/*.json`, and process
settings in environment variables. Nothing else is read at import time.

## Model geometry

`configs/core-154m.json`, `configs/core-1.785b.json` and
`configs/long-256k.json` are the source of truth. `bubba/config.py` loads them
at import and falls back to the built-in defaults only when a file is missing.
An edit to a JSON file therefore changes `CORE_154M`, `CORE_1_785B` and
`LONG_256K` on the next import (audit `R-11`).

`configs/architecture-release.json` and `configs/architecture-non-moe.json`
describe the sidecar graph, not the core geometry.

## Environment variables

Every name below is read by code in this repository. `.env.example` is the
template; `.env` is ignored by git.

| Variable | Read by | Default | Meaning |
|---|---|---|---|
| `BUBBA_ROOT` | `bubba/config.py` | the checkout | Project root for `ProjectPaths`. |
| `BUBBA_LOG_LEVEL` | `bubba/cli.py`, `bubba/serving/__main__.py` | `INFO` | Log level. |
| `BUBBA_LOG_FILE` | same | none | Rotating log file (10 MB x 3). Stderr when unset. |
| `HF_TOKEN` | the Hub client | none | Token for gated datasets. Not read by `bubba` code. |
| `HUGGING_FACE_HUB_TOKEN` | the Hub client | none | Same, older name. |
| `TRAINWEBSITE_ALLOW_UNVERIFIED` | `TrainWebsite/app/config.py` | unset | `1` allows an export with no recorded weight hash. A hash mismatch is always refused. |
| `BUBBA_SERVING_ALLOW_REMOTE` | `bubba/serving/server.py` | unset | **Unsafe.** `1` lets the inference server bind a non-loopback address. The server has no authentication, so anyone who can reach the port can use the model and read the memory store. Leave it unset; the default bind is `127.0.0.1` only. |

`BUBBA_STORE_GUARD` is set by the test suite only. It makes the memory layer
refuse to open a path under `store/` read-write, so a test cannot touch the
live store.

## Secrets

No secret is stored in the tree. `tests/test_secrets_hygiene.py` scans every
tracked file for token shapes and fails on a hit; CI runs it (audit `R-06`).
