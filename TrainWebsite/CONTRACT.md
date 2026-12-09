# TrainWebsite internal contract

Local-only trainer for `exports/bubba-1_785b-256k-non-moe` and
`exports/bubba-1_785b-256k-with-moe`. No Unsloth, no TRL, no PEFT: plain
PyTorch + Transformers + bitsandbytes 4-bit, hand-rolled LoRA, native
`model.gradient_checkpointing`.

Server: `127.0.0.1:8765`. Static UI from `web/`. JSON API under `/api`.
State lives under `TrainWebsite/` and never inside `exports/`.

## Disk layout

```
runs/<run_id>/config.json       run config (see RunConfig)
runs/<run_id>/status.json       {state, message, pid, updated_at}
runs/<run_id>/metrics.jsonl     one JSON object per line (see Metrics)
runs/<run_id>/train.log         trainer stdout/stderr
runs/<run_id>/checkpoints/step_000100/{adapter.safetensors,optimizer.pt,state.json}
data/datasets/<slug>/manifest.json
data/datasets/<slug>/shards/*.parquet
data/jobs/<job_id>.json         download job progress
exports/<run_id>/...            merged HF and/or GGUF
doctor.json                     last doctor report
```

Run states: `queued | starting | running | stopping | stopped | completed | failed`.
Download states: `queued | starting | running | cancelling | cancelled | completed | failed`.
Metrics `type`: `step | eval | status | note`.

Step metric fields (all optional except type/step):
`type, step, loss, lr, grad_norm, tok_s, samples_s, tokens, elapsed,
eta, vram_alloc_gb, vram_reserved_gb, gpu_util, gpu_temp, gpu_power,
token_acc, loss_avg`
`token_acc` is the measured top-1 next-token accuracy of that step's forward
pass. There is no `epoch` field: packed text does not map rows to steps, so the
old value was misleading. With `max_steps: 0`, the run length is an estimate
from the row count and the trainer logs a warning.
Eval metric fields: `type:"eval", step, eval_loss, ppl, token_acc, elapsed`.
Status: `type:"status", state, message, pid`; after the first eval it also carries
`best_eval` and `best_step` (the best held-out loss and the step that produced it).
The checkpoint `state.json` records the same pair.

## RunConfig

```json
{
  "name": "non-moe smoke",
  "model": "non-moe",
  "dataset_id": "roneneldan__TinyStories/default/train",
  "seq_len": 4096,
  "batch_size": 1,
  "grad_accum": 8,
  "max_steps": 100,
  "epochs": 1,
  "lr": 0.0002,
  "weight_decay": 0.01,
  "warmup_steps": 5,
  "lr_scheduler": "linear",
  "lora_r": 16,
  "lora_alpha": 32,
  "lora_dropout": 0.05,
  "max_grad_norm": 1.0,
  "eval_steps": 25,
  "save_steps": 25,
  "seed": 3407,
  "load_in_4bit": true,
  "gradient_checkpointing": true,
  "packing": true,
  "train_mode": "fast",
  "resume_from": null
}
```
`model` is `non-moe`, `moe`, or an export folder name. The backend resolves it
against `../exports` and rejects anything outside that directory.

The API also records dataset-only estimates (`dataset_estimated_tokens`,
`dataset_train_tokens`, `dataset_train_rows`, `dataset_eval_rows`) and
`model_untrained` in `config.json`. They preserve the budget context the run was
started with; training still reads the dataset itself.

`train_mode` is `fast` (default; skips the per-token liquid/recurrent sidecars),
`full` (all sidecars) or `core` (no bus at all). The trainer records the exact
list in `adapter.json` as `disabled_sidecars`; for `core` that is every module in
the architecture manifest. Merged and GGUF exports close exactly those gates and
write `disabled_sidecars` into the merged `config.json`, so the export matches the
trained graph.

## API

- `GET /api/health` → `{ok, cuda, gpu, version}`
- `GET /api/models` → `{items:[{id,label,path,params,sidecars,context,hash,training_stage,untrained,fine_tuned,usage}]}`; `untrained` is true for known random-init exports and README-marked development checkpoints. `usage` is `{tokens,steps,runs,last_trained_at}` summed across that model's runs (checkpoint `tokens_seen` plus post-checkpoint steps; zero-token failed runs are not counted as runs).
- `GET /api/gpu` → `{name, util, mem_used, mem_total, temp, power, ts}`
- `GET /api/doctor` → last `doctor.json` or `{available:false}`
- `POST /api/doctor` → `{started:true}`; runs trainer/doctor.py
- `GET /api/runs` → `{items:[RunSummary]}`
- `GET /api/runs/{id}` → `{config, status, summary, checkpoints, usage, model_usage}`; `usage` is this run's cumulative tokens/steps and `model_usage` is the same aggregate as the model's `/api/models` item.
- `POST /api/runs` body `RunConfig` → `{id, status}` (409 if a run is active)
- `POST /api/runs/{id}/stop` → `{ok:true}`
- `GET /api/runs/{id}/metrics?since=0&offset=0&tail=true` → `{items:[Metrics], offset}`; `tail=true` (default) returns the newest records, `tail=false` pages from the byte `offset`. `offset` in the response is the byte offset the read started at; pass it to `/events` as `metrics_offset` so nothing written in between is lost
- `GET /api/runs/{id}/log?offset=0&tail=false` → `{text, offset}`; `offset` is a byte offset and `offset=0` means the start of the file. `tail=true` returns the last ~32 KB and its byte offset.
- `GET /api/runs/{id}/events?metrics_offset=&log_offset=` → SSE; events `metrics`, `log`, `status`, `gpu`, `ping`. `metrics_offset` and `log_offset` are the byte offsets the page already holds (from `/metrics` and `/log`); with no offset the stream starts at the current end. Pass them, or the bytes written between the page load and the stream opening are lost
- `GET /api/runs/{id}/checkpoints` → `{items:[{step,path,adapter,size}]}`
- `POST /api/runs/{id}/export` body `{kind:"merged"|"gguf", quant:"q4_k_m"|"q5_k_m"|"q8_0"|"bf16", checkpoint, overwrite}` → `{job_id}`; 409 while a run is active, and 409 while another export is running (one export at a time, across all runs)
- `GET /api/runs/{id}/export` → `{state, message, kind, quant, effective_quant, requested_quant, quant_fallback, files:[{name,path,size}], log}`; `effective_quant` is what the GGUF manifest records, so a BF16 fallback is visible
- `GET /api/exports/{id}/serve-command` → `{path, command, verified}`; the exact `python -m bubba.serving` command for the merged export, or 404 when there is none
- `GET /api/exports/{id}/{file_path}` → the export file itself (path-traversal guarded)
- `GET /api/datasets/search?q=&limit=20` → `{items:[{id,downloads,likes,license,gated,updated}]}`
- `GET /api/datasets/info?repo=` → `{id,license,gated,description,configs:[{name,splits:[{name,rows,bytes}]}]}`
- `POST /api/datasets/preview` `{repo,config,split,rows,text_field,format}` → `{columns,rows}`; same detection controls as download
- `POST /api/datasets/download` `{repo,config,split,rows,text_field,format,name,full}` → `{job_id}`
- `GET /api/datasets` → `{items:[{id,name,repo,config,split,rows,bytes,chars,estimated_tokens,eval_rows,train_rows,train_tokens,format,text_field,created_at}]}`; token/row values are estimates used for the epoch warning
- `GET /api/datasets/jobs?include_stale=false` → `{items:[{id,repo,name,state,rows_done,rows_total,rows_target,skipped_rows,bytes_done,message,stale}]}`; `rows_total` is the source split count for full downloads. A finished record older than 24 h is `stale` and hidden unless `include_stale=true`
- `POST /api/datasets/jobs/{job_id}/cancel` → cancels a queued/running download at its next row
- `POST /api/datasets/download-all` `{mode:"full"|"slice", rows}` → `{jobs:[id]}`
- `DELETE /api/datasets/{id}` → `{ok:true}`; 409 if the active run trains on it

Errors: HTTP status + `{"error":{"message","type","code"}}`, with `detail` kept
as an alias for the dashboard. This is the same envelope the inference server
uses. No auth; server binds loopback only. Mutating requests require
`X-TrainWebsite: 1` and a same-origin `Origin` when present.

## Summary shape

```json
{"id":"20261208-120000-ab12","name":"...","state":"running","model":"non-moe",
 "dataset_id":"...","step":25,"max_steps":100,"loss":4.2,"eval_loss":4.0,
 "best_eval":4.0,"best_step":25,"token_acc":0.31,"ppl":54.6,"tok_s":820,"elapsed":120.5,"eta":360.0,
 "vram_gb":7.1,"created_at":"...","started_at":"...","finished_at":null,
 "error":null}
```

## Frontend

`web/index.html`, `web/app.js`, `web/styles.css`. No build step, no CDN at
runtime. Vanilla ES modules + hand-rolled canvas charts. Dark console style:
near-black background, thin borders, monospace numerals, one accent per run.
Sections: Overview, Datasets, Runs, Export, Doctor. The nav entry `07 Internals`
opens `web/internals.html`. Must stay usable at 1280×800 and degrade to one
column at 900 px.

## Internals viewer

`web/internals.html` + `web/internals.js` show what the model and the memory
store are doing. The page has three tabs:

| Tab | State |
|---|---|
| J-Space | Built (phases 3 and 4 of `TrainWebsiteExpansion.md`). Title: "J-Space — logit lens, Jacobian row, steering", with the note "logit lens plus one exact Jacobian row, not the corpus-averaged J-lens". |
| Graph | Built. Nodes, edges, contradictions and a node detail panel. |
| Graph RAG | Built (phase 2 of `TrainWebsiteExpansion.md`). Title: "Graph RAG trace", with seeds and hops on the left, the pack items with channel and confidence in the middle, and the rendered `prompt_block()` text with the timings on the right. |

The graph is drawn with Cytoscape.js 3.35.0 (MIT), vendored at
`web/vendor/cytoscape.min.js`. There is no CDN call and no build step, so the
page works offline.

### Endpoints

All reads are `GET` and serve the snapshot copy. Every `POST` needs
`X-TrainWebsite: 1` like every other mutation; the capture `POST` also starts a
job, which is described under J-Space below. The J-Space and Graph RAG tabs
share a Cancel button, a History list and a JSON export; they are described
under Cancel, history and export (phase 5).

| Method | Path | Query / body | Returns |
|---|---|---|---|
| GET | `/api/internals/status` | — | `{store, snapshot, graph, views, trainer, error}`; `views` says which tab is available and why not, `trainer.active` is the run that owns the GPU |
| POST | `/api/internals/snapshot` | — | `{ok, path, bytes, taken_at, method, source_bytes, source_modified_at}`: a new snapshot copy |
| GET | `/api/internals/graph` | `types` (comma list), `as_of` (ISO instant), `limit` (default 500, max 2000), `expired` (default true) | `{nodes, edges, meta}`; `meta` holds `node_count`, `edge_count`, `truncated`, `types`, `relations`, `snapshot_taken_at` |
| GET | `/api/internals/graph/node/{node_id}` | — | `{node, neighbours, records, assertions, meta}`; 404 for an unknown id |
| GET | `/api/internals/contradictions` | `status` (default `disputed`, `all` for every row), `limit` (default 200) | `{items, meta}`; each item carries both assertions |

`limit` is a ceiling on graph elements, not on nodes alone. When the view is
trimmed, `meta.truncated` is true and the page says so. `as_of` keeps only what
existed at that instant: an edge whose validity window does not contain the
instant is dropped. An expired edge is otherwise kept, and the page draws it
faded.

### J-Space capture (phases 3 and 4)

The J-Space tab runs a capture and draws it while it runs: type a prompt, pick
an export, press Run, and the layer x token grid fills one layer at a time. A
click on a cell picks that layer and position for the steering panel and shows
that cell's top-1, confidence, KL to the final layer, entropy and top-k token
ids; the bar chart always shows the Jacobian row the capture recorded, at its own
layer and position. The panel runs a second capture with `steer` set and shows
the baseline, the steered pass and the matched random control, with `restored`
and `changed` for each.

| Method | Path | Query / body | Returns |
|---|---|---|---|
| POST | `/api/internals/jspace/capture` | `{model, prompt, layers?, positions?, top_k?, target_token?, jacobian_layer?, steer?}`; `steer` is `{layer?, scale?, target_token?, seed?, direction?}` or `false`. `direction` must be `jacobian`: a random steer arm would draw the same vector as the control (same seed), so the comparison would be meaningless | `{job_id}`; 409 while a training run is active, 409 while another capture runs, 422 for a bad body |
| GET | `/api/internals/jspace/jobs` | — | `{items}`: recent captures, newest first, 20 at most |
| GET | `/api/internals/jspace/jobs/{job_id}` | — | the job state, and the finished result when there is one |
| GET | `/api/internals/jspace/jobs/{job_id}/events` | — | SSE: replays the events written so far, then tails them and closes after `done` or `error` |

`GET /api/internals/status` now reports `views.jspace` too: whether a capture is
possible, why not, and whether one is already running. The page reads the model
list from `GET /api/models`.

Event names on the stream, with the fields that matter to the page (a few are
sent for a later view and the page ignores them):

| Event | Fields |
|---|---|
| `status` | `stage`, `text`: loading, tokenizing, capturing, lens, jacobian, steering |
| `meta` | `model`, `model_hash`, `prompt_sha256`, `tokens`, `token_texts`, `layers`, `positions`, `top_k`, `precision`, `quantized`, `warning`, `note` |
| `layer` | `layer`, `top1`, `topk`, `top1_text`, `confidence`, `kl_to_final`, `entropy`, `positions` (one value per captured position) |
| `final` | `final_top1`, `final_top1_text`, `positions` |
| `jacobian` | `layer`, `position`, `target_token`, `target_logit`, `gradient_norm`, `top_dimensions` (`index`, `value`), `method` |
| `stage` | `stage` (baseline, steered, restored), `top1`, `top1_logit`, `target_token`, `target_logit`, `control` |
| `intervention` | `kind`, `layer`, `positions`, `scale`, `target_token`, `baseline_top1`, `intervened_top1`, `target_delta`, `delta_norm`, `changed`, `restored`, `control` |
| `control` | `comparison`: `steered_delta`, `control_delta`, `excess`, `ratio`, `matched` |
| `done` | `elapsed_s`, `events`, `result_path` |
| `error` | `message`, `type` |

The capture is one short process (`trainer/internals.py`): it loads the export
once, writes the events, writes `result.json` and exits. It is not a warm
worker; that is Phase 5. Because of that, moving the scale slider and pressing
Run steering starts a new capture, and so does a second prompt.

One GPU tenant, the same rule as `POST /api/doctor`, enforced in both
directions: a capture is refused with 409 while a training run is active, a
second capture is refused while one is running, and a **training run** started
during a capture is refused with 409 too, because the capture already holds a
loaded model. The graph and snapshot tabs are CPU-only and stay available during
a run.

The matched control takes both norms on the CPU. The Jacobian row that seeds a
steering run lives on the GPU, so a CPU norm on one side and a GPU norm on the
other mixed devices and failed on the owner's card. A regression test covers it.

### Capture safety

`trainer/internals.py` refuses to load a model unless `TRAINWEBSITE_JSPACE=1` is
in its environment. Only the console sets it. A normal training run never sets
it, never passes a lens callback and never starts this script, so training loss,
the model code and the inference server are unchanged. The new `progress`
callbacks on `logit_lens` and `intervene` default to `None` and are off unless a
caller asks for them.

Precision: the capture uses bf16 when the free VRAM covers the weights plus one
forward pass, and 4-bit with a warning when it does not. The page shows which
one was used. A lens on 4-bit weights is approximate: the numbers are close, not
exact.

Caps, so one capture cannot exhaust memory: 12 layers, 32 positions, 512 prompt
tokens, `top_k` at most 20, 512 MiB per lens readout, 2048 MiB for the whole
readout (`DEFAULT_MAX_TOTAL_LOGITS_BYTES` in `bubba/cognition/jspace/lens.py`),
and a steer scale within +/-16. A body over a route limit is a 422; a capture
that would exceed a runtime cap ends with an `error` event and no result.

The PEFT norm lookup is not a new fix: `bubba/cognition/jspace/hooks.py` already
resolves every path through `_LAYER_PATHS`, and `final_norm()` walks the
prefixes of `layer_prefix()`, so the lens finds the norm on a
`base_model.model.model` wrapper as well.

A capture writes only under `TrainWebsite/data/internals/jobs/<job_id>/`:
`request.json`, `events.jsonl`, `result.json` and `capture.log`. The last 20 jobs
are kept. It never reads or writes `store/`. `job.json` never holds the prompt
text or a hash of it: it records the prompt length (`prompt_chars`) only. The
prompt text and its `prompt_sha256` live in `request.json`, `events.jsonl` and
`result.json`, all of which are local to this machine.

### Store safety

The viewer never opens `store/memory.sqlite3` with SQLite. It reads
`memory.sqlite3` and `memory.sqlite3-wal` with a plain file copy into
`TrainWebsite/data/internals/shadow.sqlite3`, then reads that copy with
`mode=ro` and `PRAGMA query_only=ON`.

Why: the store is in WAL mode. A read-only SQLite open of a WAL database still
writes `memory.sqlite3-shm`, and on Windows that open failed outright. A plain
file copy touches no lock file and no shared-memory index.

A snapshot refreshes only on the "Refresh snapshot" button, and at most once
every 60 s. The page shows the time of the copy: "Snapshot taken at HH:MM:SS.
Nothing here writes to the live store." A copy taken during a trainer write can
miss the newest row; press the button again after the write.

### Graph RAG trace (phase 2)

The Graph RAG tab answers one question: why did an answer come out the way it
did. It runs the production retrieval path on a throwaway copy of the store and
returns every step of it: the seeds, the two-hop walk, the pack items and the
exact text the model receives. Nothing is re-implemented.

| Method | Path | Query / body | Returns |
|---|---|---|---|
| POST | `/api/internals/rag/trace` | `{query, budget="standard", max_tokens?, reason?, limit?}` | the trace payload below, or one of the errors in the next table |
| GET | `/api/internals/rag/latest` | — | `{trace}`: the newest trace record on disk, or `null` |

| Status | Cause |
|---|---|
| 403 | no `X-TrainWebsite: 1` header (the page sends it) |
| 422 | the body breaks a route limit: an empty query, more than 2000 characters, an unknown budget, `max_tokens` outside 256..262144, or `limit` outside 1..120 |
| 400 | a whitespace-only query, or `deep` without a reason of 12+ characters (the retriever's own rule) |
| 404 | there is no store to copy |
| 503 | the copy or the database fails, including a vector row that points past the end of a missing shard |

The trace is CPU only: no model, no GPU. It can run while a training run holds
the card. One trace at a time inside a process: a module lock serialises them.
Two processes can trace at once, each in its own sandbox, because the trace id
ends in a 4-hex random tail. The query is used exactly as the request sent it:
no part of it is trimmed, so the pack's `query=` attribute is the text you
typed. Only the empty check ignores surrounding spaces.
`GET /api/internals/status` reports `views.rag`; `rag_trace.availability()` also
gives the store size, its modified time and the number of kept traces.

**The copy.** `data/internals/traces/<trace_id>/store/` holds
`memory.sqlite3`, its `-wal`, `raw/` and `vectors/`, taken with plain file
copies. The WAL is folded into the copy with `PRAGMA journal_mode=DELETE` and
checked with `quick_check`, whose result is read: a damaged copy fails with a
503 before any retrieval runs. The live store is never opened by SQLite, for the
reason given under Store safety.

The whole `traces/<trace_id>/` directory is removed after a trace, not only
`store/` inside it: opening the memory fabric also creates `vault/`, `inbox/`
and `reports/` in that directory, so the sandbox goes as one piece. The caller
can set `keep_copy` to keep it for a look (tests and debugging only). A
`rag-<trace_id>.json` record is kept, and the newest 10 stay; pruning also
removes their sandboxes, and removes a sandbox older than 10 minutes that has no
record.

**Nothing persists.** `persisted: false` and `store_written: false` mean what
they say: nothing from the trace reaches the live store. The pack is built with
`build_evidence(persist=False)`, which skips the `evidence_pack` insert and the
`records.touch()` bump on up to 10 hits. That is the only difference from a real
query: no audit row and no access count. Hits, items, tokens and text cannot
change, so a trace shows what a real query returns.

**What the trace holds.**

| Part | Fields |
|---|---|
| `seeds` | every hit in fusion order: `record_id`, `kind`, `score`, `channels`, `confidence`, an excerpt, and `used`, which marks the first 12 as the graph seeds |
| `seed_nodes` | `id`, `name`, `type`, `confidence`, `hop` (0 at a seed), and `how`: `record` when the node's `source_record` is one of the seed records, `query` otherwise. The label is this module's reading, not the retriever's account |
| `walk` | `seed_count`, `nodes`, `edges`, `max_hops`, `items_produced`, `items_unplaced`, and `graph_items`: each emitted graph item with `hop`, `kind` (edge or node), quote, confidence and `source_ids`. An edge item also carries `edge_id`, `relation`, `src`, `dst`, `src_name` and `dst_name`; a node item has none of those |
| `items` | the pack in pack order: `index`, `record_id`, `kind`, `graph`, `channels`, `confidence`, quote, `summary`, `source_ids`, `truncated`; `items_total` and `items_truncated` sit beside the list |
| `pack` | `id`, `budget`, `tokens`, `max_tokens`, `items`, `graph_items`, `confidence`, `stopped_short`, `per_item_chars` |
| text | `plan` (the retriever's own plan), `rendered`, and `prompt_block()` |
| `timings_ms` | `search`, `graph` (seed nodes, walk and graph items), `pack`, `retrieve`, `copy`, `total` |

`hop` is 0 for a node at a seed and for an edge whose two ends are both seeds,
and 1 or 2 after that.

Item quotes in `items` and `walk.graph_items` are cut at 400 characters, seed
excerpts at 200 and item summaries at 300. `items` shows at most 60 rows, and
`items_truncated: true` with `items_total` says so instead of dropping rows
silently. The `prompt_block` is never cut, so the text the model gets is the text
on screen.

| Limit | Value | Where it is enforced |
|---|---|---|
| query | 2000 characters | `RagTrace.query`, and `rag_trace.MAX_QUERY` again in the recorder |
| `limit` | 1..120 hits | `RagTrace.limit` |
| `max_tokens` | 256..262144 | `RagTrace.max_tokens`, then `build_evidence` |
| budget | `cheap` (2048), `standard` (8192), `deep` (253,952) | `MemoryConfig.budgets`; `deep` needs a `reason` of 12+ characters, in `build_evidence` |
| hits | 25, or 120 for `deep`, or `limit` | `graphrag.DEFAULT_HIT_LIMIT` / `DEEP_HIT_LIMIT` |
| graph seeds | 12 | `graphrag.SEED_RECORDS` |
| graph items | 6 | `graphrag.DEFAULT_MAX_GRAPH_ITEMS` |
| hops | 2 | fixed in `trainer/rag_trace.py` |
| walk | 60 nodes, 100 edges | `graph.traverse`, inside `graph_evidence_items` |

The vector channel is reported, not hidden. Today the store's 49 vectors belong
to the retired `hashing-1024` embedder while the active embedder is
`hashing-1024-v3`, so the index reads no rows and the fusion is lexical only.
`channels` carries `embedder`, `dim`, `vector_rows`, `other_models` and a `note`,
and the page prints the note under the channel line. `warnings` does not repeat
it: it carries real problems only, such as an empty pack, graph items that did
not fit the budget, or a kept copy. The trace does not re-embed and does not
retire the old shard: `scripts/retire_embedder_shard.py` is untouched.

### Cancel, history and export (phase 5)

| Method | Path | Body | Returns |
|---|---|---|---|
| POST | `/api/internals/jspace/jobs/{job_id}/cancel` | — | `{job_id, state, removed, was_running}`; 404 for an unknown id; `was_running: false` and `removed: false` when the capture had already finished |
| POST | `/api/internals/rag/cancel` | — | `{cancelled}`: true when a trace was running and took the flag |
| GET | `/api/internals/history` | — | `{items, limit, note, restart_loses_it}`: the last 20 captures and traces, newest first |
| GET | `/api/internals/jspace/jobs/{job_id}/export` | — | the capture's `result.json` as a download; 404 when there is no result |
| GET | `/api/internals/rag/trace/{trace_id}` | — | `{trace}`: one record from memory or from `traces/<id>.json`; 404 when it is gone |
| GET | `/api/internals/rag/trace/{trace_id}/export` | — | the recorder's JSON as a download, or the same payload from the history row when the file is pruned; 404 when it is in neither memory nor `traces/` |

**Cancel a capture.** For a running capture the manager kills its process tree,
which frees the card, writes one `error` line into `events.jsonl` so a page that
is still streaming sees why its stream ended, writes `state: stopped` into
`job.json`, and then removes the job folder: no sandbox, no log and no
`result.json` are left behind. A capture that already finished is left alone,
because its folder is the record of what it did: the call returns 200 with
`was_running: false` and `removed: false` instead of an error, and its history
row keeps its final state (`completed`), because `stop()` returns before it
reaches any history update. A second cancel of a capture that was already
stopped is a 404 `capture not found`: the folder that `stop()` removed is what
the id is validated against, so the 200 with `was_running: false` applies only
to a capture that finished and still has its folder.

**Cancel a trace.** `POST /api/internals/rag/cancel` sets a flag that the
recorder checks between its steps: before and after the copy, after the search,
after the two-hop walk and before the pack. A cancelled trace raises, its
sandbox is removed by the same `finally` that removes a finished one, and no
JSON record is written, so a cancelled trace leaves nothing behind and never
appears in the history. **A trace takes about 150 milliseconds**, so the flag is
for a slow trace (a `deep` budget on a large store) and usually arrives after
the trace has already finished; the button is honest about that rather than
pretending to interrupt 10-millisecond steps.

**History.** `GET /api/internals/history` serves `app/history.py`, a list held in
the server process: at most 20 entries, newest first, and a repeat of the same
kind and id replaces its old row instead of adding a second one. A capture is
remembered when it starts and updated when it ends, including when it is
stopped. A trace row keeps its whole
payload in memory, so reopening a trace does not depend on the ten-file JSON
ring; a capture row keeps only its job id and the page replays its
`events.jsonl` through the SSE route. **The list is lost when the server
restarts.** The files under `data/internals/jobs` and `data/internals/traces`
stay, so a capture or trace can still be found there, but the list itself starts
empty and the page says so.

**Export.** The capture export serves the capture's `result.json` as a file. A
capture with no result does not export: a stopped capture has no folder left at
all (404 `capture not found`), and a failed capture keeps its folder but writes
no result (404 `this capture has no result to export`). The trace export serves
the `rag-<trace_id>.json` record, and when that record has already been pruned
out of the ten-file ring it serves the same payload rebuilt from the in-memory
history row. Both trace routes therefore read memory first: a pruned trace is
still readable and exportable until the server restarts, and only after a
restart, with the file gone as well, is it a 404 (`this trace is no longer on
disk`). The download name says what it is and when it ran, and holds only
`[A-Za-z0-9._-]`: `jspace-capture-<model>-<YYYYmmdd-HHmmss>.json` and
`rag-trace-<question>-<YYYYmmdd-HHmmss>.json`. `<model>` is the model id with
every run of characters outside `[A-Za-z0-9._-]` replaced by `-`, trimmed of
dashes and dots, cut at 60 characters, and `model` when nothing is left.
`<question>` is the first 40 characters of the question, lowercased, with every
run of characters outside `[a-z0-9]` replaced by `-` and the dashes trimmed, and
`question` when nothing is left, so a question with no ASCII letters or digits
at all gets the name `rag-trace-question-<stamp>.json`.

**One tenant at a time (unchanged).** A capture refuses with 409 while a
training run holds the GPU and while another capture runs; a training run
refuses with 409 while a capture holds the model. A trace needs no GPU and no
model, so it runs during a training run.

### Deviations from the plan

| Plan said | Built as | Why |
|---|---|---|
| Phase 3 proof: a capture on `exports/bubba-154m-hf` streams 8 `layer` events then `done` | Tests run the capture against a tiny in-process model, and the manager against a fake process. A capture on the 154M export is a manual check. | A test suite cannot load a real export on a machine without the GPU free, and a 154M load would put a minute and a few hundred MB into every run. |
| Copy the store with `Connection.backup()` from a `mode=ro` open | Copy `memory.sqlite3` and its `-wal` as files, then fold the WAL into the copy | The read-only open of a WAL store writes `memory.sqlite3-shm`, and Windows refused it |
| A warm capture worker that keeps the model loaded | One-shot subprocess per capture | Owner decision, twice: a warm process on a 12 GB card is extra risk for little gain, so it is not built at all (not even in phase 5). Each capture loads the model again |
| A `progress` callback only on the lens | Also on `intervene` and `random_direction_control`, with the stages baseline, steered and restored | The steering panel wants the baseline before the steered result |
| The phase 2 recorder runs "against the shadow copy" | Each trace takes its own fresh copy under `data/internals/traces/<trace_id>/store` | The shared `data/internals/shadow.sqlite3` has no `raw/` or `vectors/` beside it, so graph citations would resolve to nothing and the vector index would be empty; and a write-enabled store reused as a sandbox would race with the graph tab |
| The trace builds a pack "without `build_evidence()`'s insert" | `build_evidence(persist=False)` skips the insert and the access-count bump; the copy is still taken | `VectorIndex.__init__` creates its shard directory and writes `meta.json` on open, and `MemoryFabric` opens the database read-write, so even a no-insert call needs a copy to write into |
| The plan's middle column shows "seeds → hop 1 → hop 2" as the retriever reports them | The hop label is derived by a breadth-first walk over the same subgraph the retriever returned | The retriever returns no depth per item. The label is a display aid and is not part of the pack |
| Section 6.3 sketched `seeds[].rrf`, `hop1` and `hop2[].via_edge` | The payload reports `seeds[].score`, `seed_nodes[]` and `walk.graph_items[]`, each with a `hop` integer | The retriever returns RRF-fused scores, not separate channel ranks, and one flat walk, not per-hop buckets. Per-hop buckets would have to be invented |

## Hard rules

- Never write to `../exports/**`.
- Never load an export whose `model.safetensors` hash does not match its
  `manifest.json`. `TRAINWEBSITE_ALLOW_UNVERIFIED=1` is the only exception, and
  only for a folder with no recorded hash.
- Never spawn a shell string; use argv lists.
- Only one training process at a time.
- Stop must set `runs/<id>/STOP` first, then terminate the process tree.
- The GGUF button produces a **core-only** GGUF (dense 36-block Llama layout)
  and says so in the UI. The faithful Bubba arch needs a llama.cpp C++ port and
  is not shipped here.
