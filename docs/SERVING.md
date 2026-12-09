# Serving

The inference server is a small stdlib HTTP server around an exported checkpoint.
It never trains, never writes weights and never updates the store.

```bash
python -m bubba.serving --model exports/bubba-1_785b-256k-non-moe
```

## Bind policy (audit AI-12, FS-12 — accepted by owner, local only)

The server has **no authentication**. It binds `127.0.0.1` and refuses any other
address. A refused host prints this and exits with code 2, before the model is
loaded:

```
refusing to bind '0.0.0.0': the inference server has no authentication and runs
on loopback only. Set BUBBA_SERVING_ALLOW_REMOTE=1 only if you accept that
anyone who can reach the port can use the model and read the memory store.
```

`BUBBA_SERVING_ALLOW_REMOTE=1` is the only way to bind a non-loopback address.
It is **unsafe**: there is no token, no host allowlist and no TLS. Use it only
on a network you control, and stop it when you are done. The server logs a loud
warning at start-up when it is set.

The same check runs in `create_server()`, so a programmatic caller cannot
bypass it.

## Endpoints

| Method | Path | Notes |
|---|---|---|
| GET | `/health` | status, model id, window, chat, memory, jspace, concurrency |
| GET | `/v1/models` | the one served model |
| POST | `/v1/completions` | raw prompt completion |
| POST | `/v1/chat/completions` | messages, one renderer, optional memory |

Every response carries `serving.request_id` and the `X-Request-Id` header.

## Options

| Flag | Meaning |
|---|---|
| `--model PATH` | exported checkpoint folder; the hash is checked against `manifest.json` before `trust_remote_code` |
| `--host`, `--port` | bind address; loopback only unless `BUBBA_SERVING_ALLOW_REMOTE=1` |
| `--max-model-len` | clamped to the checkpoint's `max_position_embeddings` |
| `--default-max-len`, `--default-max-tokens` | request defaults; above the window returns 413 |
| `--max-concurrency` | generations at once (default 1); further requests queue |
| `--memory-store DIR` | enables `use_memory` and `remember` on chat |
| `--jspace` | capture a J-space readout per chat request (needs `--memory-store`) |

The served path has no KV cache and no streaming; `use_cache` is reported as
`false` because that is true. A queued request waits `queue_timeout_s`
(30 s) and then gets 503 `queue_timeout`.

## Memory

With `--memory-store`, a chat request with `use_memory: true` inserts the
rendered evidence pack between the system and user turns, inside the
`<evidence>` / `<end_evidence>` fence. `remember: true` writes the finished turn
back as one episodic record; it is off by default.

A query verb never writes. `bubba ask` and the MCP view tools pass
`persist=False`, so no `evidence_pack` row and no access counter changes.
