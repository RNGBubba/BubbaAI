# Security

## Scope

This is a local, single-user project. The training console binds
`127.0.0.1:8765` and has **no authentication**. That is an accepted risk,
recorded in `audit/consolidated-findings.md` (TW-01, TW-03, TW-04, TW-05).

## Rules that keep the risk bounded

1. Never bind the console or the serving API to a non-loopback interface.
2. Never put a secret in `web/` or in a committed file. `HF_TOKEN` is read from
   the environment only.
3. Never load a model folder you did not produce. `trust_remote_code=True`
   executes Python from the folder.
4. Do not commit weights, `store/` or dataset shards.

## Reporting

Open an issue with the affected path and the smallest reproduction. Do not
include tokens, personal data or model weights.

## Known open items

| Item | Status |
|---|---|
| Console has no auth or Host allowlist | accepted by owner, local only |
| `trust_remote_code` on any folder under `exports/` | fix in progress (TW-02) |
| Inference server accepts any `--host` | open (AI-12, FS-12) |
| No secret scanner in CI | open (R-06) |

## Supported versions

Only the current `main` is supported. There are no maintained release branches.
