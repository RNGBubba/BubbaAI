# TrainWebsite Expansion — three internals viewers

| Field | Value |
|---|---|
| Status | **Plan only.** No product code, config or data was changed. This file is the only write. |
| Date | 2026-12-08 |
| Audience | The developer who builds this in a later run |
| Target app | `TrainWebsite/` — FastAPI + vanilla JS, `127.0.0.1:8765`, local, single user, no auth (accepted risk) |
| Inputs | `audit/findings/{j-space,graph-knowledge,graph-rag,cross-links,memory-layer}.md`, `audit/consolidated-findings.md`, `audit/fix-plan.md` |
| Research | 4 parallel research tracks, ~120 URLs read, 45 cited below with dates and versions |

---

## 1. The goal, in plain words

The owner wants to see what the model and the memory system are doing, from the same local web page he already uses to train. Three views:

1. **Live J-Space** — watch the logit lens, the Jacobian row and steering interventions as they run.
2. **Graph knowledge** — see the nodes, edges and contradictions that live in the SQLite tables.
3. **Graph RAG** — see the seeds, the two hops of graph expansion and the evidence pack, for a query he types.

"See" means: open a page, pick or type something, and get a picture plus the numbers behind it. Not a notebook, not a second app on a second port, not a cloud dashboard.

### 1.1 What "done" looks like, per viewer

| Viewer | Done means | Not done means |
|---|---|---|
| **J-Space** | From the dashboard: type a prompt, press Run, and within one capture see a layer × token grid of top-1 tokens with confidence, a bar chart of the Jacobian row for a chosen layer and token, and a steering panel that shows baseline vs steered vs random-control with the `restored: true` check. Every number carries the model folder and the input hash. | A screenshot in a README. A notebook. A page that only works on a 4-layer toy model. A page that claims "J-lens". |
| **Graph knowledge** | A node-link view of the real store: nodes coloured by type, edges labelled by relation, expired edges faded, contradictions marked, click a node for its attributes and source record, filter by type and by `as_of` date. Counts match a SQL query the developer can run by hand. | A static export. A view that needs Neo4j. A view that writes to the store. |
| **Graph RAG** | Type a query, see the seeds (which records and why), hop 1 and hop 2 as two labelled stages with the edge that caused each hop, the final pack with per-item channel/confidence/truncated flags, the rendered `prompt_block()` text, and the timings. | A single list of results with no provenance. A view that silently persists a pack into the live store. |

---

## 2. Current state: what the code actually is

This section is the ground truth the design must fit. It comes from the two audit passes; do not re-derive it from names.

### 2.1 The four parts and their real paths

| Part | Paths | Size | What it is |
|---|---|---|---|
| J-Space | `bubba/cognition/jspace/hooks.py` (189), `lens.py` (176), `jacobian.py` (113), `interventions.py` (197), `__init__.py` (51) | 726 lines | `ActivationMonitor.capture()` installs forward hooks on selected decoder blocks for one forward pass and keeps only selected token positions (`hooks.py:125-189`). `logit_lens()` applies the final RMSNorm and the tied head to each captured state, then top-k, KL to final, entropy, confidence (`lens.py:159-176`). `jacobian_row()` returns **one** exact autograd row `∂ logit(target) / ∂ h_layer` at **one** position (`jacobian.py:63-116`). `intervene()` adds `scale × direction` at one layer, re-runs the baseline, and reports `restored` (`interventions.py:86-190`); `random_direction_control()` repeats it with a matched-norm random vector (`:193-243`). |
| Graph knowledge | `bubba/cognition/memory/graph.py` (487), `contradictions.py` (222), `schema.sql` (215) | 3 SQLite tables + 2 | `graph_node` (`UNIQUE(name_key,type)`), `graph_alias`, `graph_edge` (`src`,`dst`,`relation`,`qualifiers`,`valid_from`,`valid_to`,`status`,`confidence`,`source_record`), plus `assertion` and `contradiction`. No graph database. `graph_evidence_items()` refuses an edge without a raw source (`graph.py:455-458`). |
| Graph RAG | `bubba/cognition/memory/graphrag.py` (140), `retrieval.py` (351), `embeddings.py` (321), `lexical.py`, `dedupe.py` | 5 modules | `GraphRAG.retrieve()` runs hybrid search, takes the top 12 record ids as seeds, expands at most 2 hops (`max_nodes=60`, `max_edges=100`), then calls `build_evidence(extra_items=graph_items)` (`graphrag.py:41-76`). `build_evidence()` fuses lexical + vector hits with RRF, applies a char-based budget, renders `<evidence_pack>` XML, **inserts a row into `evidence_pack`**, and `touch()`es up to 10 records (`retrieval.py:255-351`). `EvidencePack.prompt_block()` returns `self.rendered` (`retrieval.py:153`). |
| The hub | `bubba/cognition/runtime.py` (163), `workspace.py` (218), `cognitive_router.py` (233) | 614 lines | `CognitionRuntime.run()` is the only object that combines router + workspace + evidence + J-space. It is constructed **only** in `tests/test_memory.py:210`. |

### 2.2 Connection verdicts (from `audit/findings/cross-links.md`)

| Pair | Verdict | Evidence |
|---|---|---|
| memory → graph | connected (explicit only) | `api.py:243-273`, `:508-540`; a plain `observe(text)` writes no node |
| memory → graph RAG | connected | `api.py:302-311` |
| graph → graph RAG | connected | `graphrag.py:52-65` → `graph.py:432-483` |
| **graph RAG → inference** | **not connected** | `prompt_block()` has zero callers; `server.py:212-217` calls `backend.generate(prompt: str)` |
| **memory → inference** | **not connected** | `CognitionRuntime` only at `tests/test_memory.py:210` |
| **J-space → memory** | **not connected** | `jspace/` imports no memory module |
| **J-space → graph** | **not connected** | `active_concepts` slot written by no product code (`workspace.py:19,73`) |
| **J-space → inference** | **not connected** | `ActivationMonitor` only at `tests/test_cognition.py:122` |
| J-space → workspace | half-connected | `runtime.py:145-156`, test-only |
| **workspace → inference** | **not connected** | `to_dict()`/`to_json()` have no product caller |
| **all four → TrainWebsite** | **not connected** | only `TrainWebsite/exports/probe_models.py:20` imports `bubba.serving.backend` |
| **inference → memory (write-back)** | **not connected** | no `observe()` in any request path |
| memory → storage | connected | `api.py:180-285` |
| **router/workspace trace → storage** | **not connected** | `cognitive_router.py:196-199` |

### 2.3 The exact gaps that block a live view

These are the blockers, in the order they bite:

1. **No process holds the model and the memory at the same time.** `TrainWebsite` loads a model only inside short-lived subprocesses (`trainer/train.py`, `trainer/doctor.py`, `trainer/export.py`). `bubba.serving` is a separate process on port 8000. Nothing in the app can call `ActivationMonitor` today.
2. **No instrumentation events.** `logit_lens`, `jacobian_row` and `intervene` return whole objects at the end (`lens.py:159`, `jacobian.py:63`, `interventions.py:86`). There is no per-layer callback, no progress event, no cancellation check. A 36-layer capture is one blocking call.
3. **No API surface.** `TrainWebsite/app/main.py` has 26 routes; none touch `bubba.cognition`. The only SSE stream is per training run (`main.py:189-235`).
4. **The RAG read path writes.** `build_evidence()` inserts into `evidence_pack` and updates `last_access` (`retrieval.py:335-351`). `VectorIndex` rewrites `vectors/meta.json` on every open (`embeddings.py:144-167`, audit `ML-21`). A viewer that calls the normal API mutates the live store.
5. **The lens cannot run at the advertised context.** `logit_lens` materialises `(positions, 65,536)` logits per layer; at 262,144 positions that is 34.4 GB in bf16 and 68.7 GB after the fp32 upcast (`lens.py:170-176`, audit `JS-03`). A viewer must cap positions and layers.
6. **The PEFT path breaks the lens.** `hooks.decoder_layers()` knows `base_model.model.model.layers`; `lens._resolve_norm()` does not know the PEFT nesting (`lens.py:14-24`, audit `JS-06`). The console loads 4-bit QLoRA, so this matters.
7. **The GPU is single-tenant.** `POST /api/doctor` already refuses while a run is active (`main.py:88-99`). A capture must do the same, or it will OOM the trainer.
8. **The graph has no read API.** `GraphStore` is reachable only through `MemoryFabric` (`api.py:77`), which opens the store read-write.

### 2.4 What must exist first, for a view to be *live*

| Need | Where it goes | Why |
|---|---|---|
| A **capture job** that owns a loaded model | New `TrainWebsite/trainer/internals.py`, started by a new manager in `app/jobs.py` (same pattern as `DoctorManager`) | The model must be loaded in a process the app controls |
| **Progress events** during a capture | A callback/iterator added to `lens.py` / `jacobian.py` / `interventions.py` (or a thin wrapper in `trainer/internals.py` that calls them per layer) | "Live" means layer-by-layer, not one blob at the end |
| **SSE stream** for those events | New route `/api/internals/jobs/{job_id}/events`, reusing `config.sse()` (`config.py:305`) and the loop shape at `main.py:189-235` | The app already has one working SSE implementation; do not add a second transport |
| **Read-only store access** | New `TrainWebsite/app/internals.py` opening a **shadow copy** of `store/memory.sqlite3` with `mode=ro` | The normal path writes (`retrieval.py:335`) |
| **Graph read endpoints** | `/api/internals/graph`, `/api/internals/graph/node/{id}`, `/api/internals/contradictions` | Nothing exposes the graph today |
| **RAG trace recorder** | A wrapper that calls `search()` + `graph_evidence_items()` and builds a pack **without** `build_evidence()`'s insert | Keeps the store untouched |
| **A page per viewer** | `TrainWebsite/web/internals.html` + `internals.js` (or three pages), linked from the existing nav | The UI is vanilla JS with no build step (`CONTRACT.md:130-140`) |

---

## 3. Options considered, per viewer

Every option is judged on: what it is, licence, what it needs from us, fit with the code above, cost, risk, and whether it opens a port or phones home. **A second port or any outbound call is a rejection reason** for this app: it is loopback-only, has no auth, and the owner accepted that risk on the understanding that nothing new is exposed.

### 3.1 Viewer 1 — Live J-Space

| Option | What it is | Licence / version | Needs from us | Fit with this code | Cost | Risk | Verdict |
|---|---|---|---|---|---|---|---|
| **A. Custom page in TrainWebsite** (layer grid + Jacobian bar chart + steering panel), fed by a capture job and the existing SSE | ~600 lines of JS + ~250 lines of Python, no new dependency | ours | A capture job, progress events, 3 routes, 1 page | **Direct.** `LensReport.to_dict()`, `JacobianRow.to_dict()`, `InterventionResult.to_dict()` are already JSON-shaped (`lens.py:60-80`, `jacobian.py:29-46`, `interventions.py:46-66`) | 4–6 d | Low | **Pick** |
| **B. Adapt `Sweaterdog/J-Space-Explorer`** | FastAPI + vanilla JS app, layer × token table, `/api/lens`, `/api/intervene`, guided tour | Apache-2.0, 0.1.0, last commit 2026-07-20, 10 stars, no releases | Its own model loader (`transformers`, `output_hidden_states`, `attn_implementation="eager"`, bf16, GPU, `trust_remote_code`), its own port **8000**, a fitted full Jacobian per layer cached in `~/.cache/jspace/lens.pt` | **Partial.** Its lens and steer/baseline endpoints are close to ours, but it fits an **averaged Jacobian matrix**, not one row; it has no random-control arm; it loads the model itself, so it cannot see the 4-bit model the trainer holds; and it is a second app on a second port | 5–8 d to fork and strip | Medium–High | **Reject as a dependency; borrow ideas** |
| **C. Neuronpedia (hosted or self-hosted)** | Feature dashboards, steering, J-Lens, attribution graphs | Apache-2.0, live service; self-host = Postgres 16 + pgvector + Next.js + GPU inference service | Trained SAEs for Bubba, a model adapter in its inference stack, a second server | **No.** No SAEs exist for this model; self-hosting is a multi-service stack; hosted sends prompts off-machine | 2–4 weeks | High | **Reject** |
| **D. Streamlit / Gradio / Dash / Panel host** | A Python UI framework in a second process | Streamlit 1.68.0 (Apache-2.0), Gradio 6.33.0 (Apache-2.0), Dash 4.5.2 (MIT), Panel 1.11.2 (BSD-3) | A second server (8501 / 7860 / 8050 / 5006), a second UI language, duplicated styling | **No.** The app already has a working UI, SSE and job manager; a second port doubles the surface and Streamlit/Gradio send telemetry by default | 2–3 d | Medium | **Reject** (keep as a prototyping tool only) |
| **E. circuitsvis** | React components for attention/tokens, emitted as HTML | MIT, 1.43.3 (2024-12-18), slow maintenance | Arrays + token strings; an HTML host | **Possible inside A** for token colouring, but our grid is a table and our Jacobian is a bar chart; adds a JS dependency for little gain | +0.5 d | Low | **Optional later** |

**Pick: A.** Reason: the three result objects are already serialisable, the app already has SSE, a job manager and a dark console style, and the honest scope (one row, not a J-lens) is a table and a bar chart — not a 3D explorer. Borrow from B: the "baseline vs steered" side-by-side layout and the click-a-cell-to-inspect interaction.

**Naming rule for the UI:** the page is titled **"J-Space — logit lens, Jacobian row, steering"** with a one-line note: *"This is a logit lens plus one exact Jacobian row per layer, not the corpus-averaged J-lens. No subspace is computed."* The audit (`JS-01`, `JS-02`) shows the project-level claim is already too strong; the viewer must not repeat it.

### 3.2 Viewer 2 — Graph knowledge

| Option | What it is | Licence / version | Needs from us | Fit | Cost | Risk | Verdict |
|---|---|---|---|---|---|---|---|
| **A. Cytoscape.js, vendored** | Canvas graph library, one `<script>`, JSON `{elements:[…]}` | MIT, 3.35.0 (2026-11-10) | One static file (~431 kB min, ~136 kB gzip), one HTML page, one JSON endpoint | **Direct.** Edge `data` can carry `valid_from`/`valid_to`/`status`; selectors style expired edges faded and contradictions dashed red; `cose`/`concentric` layouts built in | 2–3 d | Low | **Pick** |
| **B. vis-network** | Canvas graph with physics | Apache-2.0, 10.1.5 (2026-11-08) | Same as A | Good, but 323 open issues and known label/fit bugs; less styling control | 2–3 d | Medium | Runner-up |
| **C. sigma.js + graphology** | WebGL graph | MIT, sigma 4.0.6 (2026-11-10), graphology 0.26.0 (2025-02-08) | Same as A, plus graphology model | Overkill for ~40 nodes / ~100 edges; WebGL pays off at 10k+ | 3 d | Low | Reject for now |
| **D. Neo4j Bloom / Neo4j Browser** | Graph explorer | Bloom commercial (free only inside Neo4j Desktop for Desktop DBs); Browser bundled, classic repo GPL-3.0 | A Neo4j Enterprise server + Bloom plugin + activation key; data migrated to Neo4j | **No.** Second server, licence, and the data is SQLite | 1–2 weeks | High | **Reject** |
| **E. Memgraph Lab** | Graph UI | Proprietary EULA, 3.14.2 (2026-11-03) | Memgraph server (Bolt 7687) + Lab container (:3000); CSV import into Memgraph | **No.** Second server, non-OSS licence, telemetry on by default | 1 week | High | **Reject** |
| **F. Oxigraph + SPARQL UI** | RDF store + YASGUI | MIT/Apache-2.0, 0.5.13 (2026-10-22) | RDF triples + a SPARQL endpoint on :7878; lossy reification of temporal edges | **No.** Wrong data model, second process | 1 week | Medium | **Reject** |
| **G. Gephi / Gephi Lite** | Desktop / web graph analysis | Gephi 0.11.4 (2026-11-01) CDDL/GPL; Lite v1.1 (2026-10-07) GPL-3.0 | Manual GEXF/GraphML export each time; Lite has no CSV and its hosted instance uses a Matomo pixel | Snapshot only, not live | 1 d | Low | **Reject as the viewer; keep as an export** |
| **H. Obsidian vault mirror (already built)** | `vault_mirror.py` writes `02-Entities/*.md`, `Knowledge.canvas`, `Memory.base` | already in the repo | Nothing new; the vault already exists at `vault/` | **Snapshot, not live.** Obsidian's graph view derives edges from wikilinks, has no query UI, and cannot be embedded; the canvas is a static JSON file | 0.5 d (a button) | Low | **Keep as "Open in Obsidian", not as the viewer** |

**Pick: A.** Reason: zero new infrastructure, no build step, no CDN, no telemetry, and the schema maps cleanly. The Obsidian mirror stays as a one-click export for offline reading.

### 3.3 Viewer 3 — Graph RAG

| Option | What it is | Licence / version | Needs from us | Fit | Cost | Risk | Verdict |
|---|---|---|---|---|---|---|---|
| **A. Custom trace view in TrainWebsite** (seeds → hop 1 → hop 2 → pack, plus rendered text) | ~400 lines JS + ~200 Python | ours | A trace recorder that does not persist, 2 routes, 1 page | **Direct.** `Hit`, `EvidenceItem.to_dict()` and `pack.plan` already carry channels, confidence, source ids and truncation (`retrieval.py:100-140`, `:305-330`) | 2–3 d | Low | **Pick** |
| **B. Arize Phoenix (local)** | OTLP trace UI, retriever spans, documents and scores | **ELv2** (not OSI), arize-phoenix 22.1.0 (2026-11-26) | A second server on **6006** (+4317 gRPC), OTel/OpenInference instrumentation, `PHOENIX_TELEMETRY_ENABLED=false` | Good UI, but a second port, a second datastore (`~/.phoenix` SQLite), a non-OSI licence, and telemetry on by default | 3–4 d | Medium | **Reject now; note as the upgrade path** if span trees are wanted later |
| **C. Langfuse self-hosted** | Full LLM observability | MIT core, v4.94.0 (2026-12-04) | Docker Compose with **7 services** (web, worker, ClickHouse, MinIO, Redis, Postgres), ~16 GiB RAM, ports 3000/9090/3031, PostHog telemetry unless disabled | **No.** Violates "no second database" three times over | 1 week | High | **Reject** |
| **D. LangSmith / W&B Weave / Logfire / Langtrace Cloud** | Hosted trace SaaS | proprietary | Account + API key; traces leave the machine | **No.** Disqualified by the local-only rule | — | — | **Reject** |
| **E. TruLens** | MIT eval + Streamlit dashboard | MIT, 2.16.0 (2026-10-19) | Streamlit on 8501, SQLAlchemy, its own recorder | Local and MIT, but eval-first, a second port, and it does not know about graph hops | 2–3 d | Medium | Fallback only |
| **F. Ragas** | Eval metrics library | Apache-2.0, 0.4.4 (2026-11-14) | A judge model | No UI at all | — | — | **Not a viewer** |

**Pick: A.** Reason: the thing to show is specific — two hops, the edge that caused each hop, and the pack that would be rendered. A generic span tree hides exactly that. Use the OTel GenAI *attribute names* only as an export mapping later (the spec is `Development` status, v0.1.0, 2026-11-21 — do not build storage on it).

---

## 4. Where I disagree with the two example links

| Example | What it is good for | Why it is not the answer here |
|---|---|---|
| `Sweaterdog/J-Space-Explorer` | The closest existing UX to what the owner wants: a layer × token grid, click-to-inspect, steer/ablate/swap with a baseline comparison. Apache-2.0, readable code, no telemetry. | It is built for the **real J-lens**: it fits and caches an averaged `hidden × hidden` Jacobian per layer (`~/.cache/jspace/lens.pt`) and needs a full bf16 HF model with eager attention on a GPU. Bubba has **one row**, no averaging, and the model lives in a 4-bit training process. Adopting it means forking a 5-month-stale 10-star project, replacing its model loader, and disabling its main feature. Borrow the UI, not the dependency. |
| `lyon-industries/graphrag-workbench` | A polished 3D graph (three.js + d3-force-3d), MIT, 712 stars, v2.0.0 (2026-07-12). Good reference for interaction design. | It is a **Next.js app on port 3000 plus a Python GraphRAG engine**, and it hard-codes Microsoft GraphRAG's four JSON artifacts (`entities`, `relationships`, `communities`, `community_reports`). Bubba has three SQLite tables and **no communities**. It also has **no retriever** — its search is a client-side substring filter, and chat was removed in 2.0. So it cannot show seeds or hops at all, which is the whole point of viewer 3. |

Both links are useful as **design references**. Neither is a dependency. The owner's instinct — "show me the internals" — is right; the two repos are the wrong shape for this code.

---

## 5. Do not do this

| Do not | Why |
|---|---|
| Add a second web server (Streamlit, Gradio, Phoenix, Langfuse, Next.js) | The app is loopback-only with no auth. A second port is a second unauthenticated surface, and the owner's acceptance covers the app he has, not a new one. |
| Load the model a second time while a training run is active | 12 GB VRAM, one tenant. `POST /api/doctor` already returns 409 for this reason (`main.py:88-99`); a capture must do the same. |
| Call `MemoryFabric.pack()` / `build_evidence()` from a viewer | It **writes** `evidence_pack` rows and `touch()`es records (`retrieval.py:335-351`). A read-only view must not mutate the store. |
| Open `store/memory.sqlite3` read-write from the web process | Same reason, plus `VectorIndex` rewrites `meta.json` on open (`ML-21`). Use a shadow copy with `mode=ro`. |
| Render the full 262,144-position lens | 34–69 GB of logits (`JS-03`). Cap positions (default 32) and layers (default 8, evenly spaced — `hooks.py:104-118` already does this). |
| Call the page "J-lens" or "J-space" without the caveat | The audit measured the gap (`JS-01`, `JS-02`). The page must say what it computes. |
| Use a CDN for Cytoscape or any asset | The app is offline-first and local-only; vendor the file. |
| Ship a viewer that needs a trained SAE | No SAE exists for this model. SAE dashboards (SAE-Vis, SAEDashboard, Neuronpedia features) are dead on arrival. |
| Use TransformerLens as the hook layer | 4.0 removed `HookedTransformer`; `boot_transformers` dispatches on the `architectures` string and `BubbaForCausalLM` is not registered. Plain forward hooks already work (`hooks.py:150-166`). |
| Build the trace schema on OTel GenAI attribute names | The spec is `Development` status and broke once already (v0.1.0, 2026-11-21). Map at export time if ever needed. |
| Add a WebSocket for the capture stream | One-way data; SSE is already implemented and works (`main.py:189-235`). |

---

## 6. Recommended design

One new page with three tabs, one new read-only module, one new capture job, and one new SSE stream. No new process, no new port, no new dependency except one vendored JS file.

### 6.1 Where each piece sits in the existing app

| Piece | File | Pattern it copies |
|---|---|---|
| Read-only store access | **new** `TrainWebsite/app/internals.py` | `app/metrics.py` (read-only views over `runs/`) |
| Capture job manager | **new** `TrainWebsite/trainer/internals.py` + a `InternalsManager` in `app/jobs.py` | `DoctorManager` (`app/jobs.py:357-376`) |
| Routes | **edit** `TrainWebsite/app/main.py` (add a section, ~120 lines) | existing route style, `config.require_mutation` for POST |
| SSE stream | **edit** `main.py` — `/api/internals/jspace/jobs/{job_id}/events` | the run stream at `main.py:189-235`, `config.sse()` at `config.py:305` |
| Page | **new** `TrainWebsite/web/internals.html`, `web/internals.js`, `web/vendor/cytoscape.min.js` | `web/index.html` + `web/app.js` (vanilla ES module, no build step) |
| Nav entry | **edit** `web/index.html` (one link) | existing tab bar |
| Contract | **edit** `TrainWebsite/CONTRACT.md` (new section) | the existing endpoint tables |

### 6.2 Routes

All under `/api/internals`. Reads are `GET`; the two `POST`s call `config.require_mutation(request)` exactly like the existing mutating routes.

| Method | Path | Body / query | Returns | Notes |
|---|---|---|---|---|
| GET | `/api/internals/status` | — | `{store, model, jspace, trainer}` | Tells the page what is available and why not |
| GET | `/api/internals/graph` | `types?`, `as_of?`, `limit?=500` | `{nodes, edges, meta}` | Read-only shadow copy |
| GET | `/api/internals/graph/node/{node_id}` | — | `{node, neighbours, records, assertions}` | Click-through detail |
| GET | `/api/internals/contradictions` | `status?=disputed` | `{items}` | The `contradiction` table joined to `assertion` |
| POST | `/api/internals/rag/trace` | `{query, budget="standard", max_tokens?, hops=2}` | `{trace}` | **Does not persist**; see 6.4 |
| POST | `/api/internals/jspace/capture` | `{model, prompt, layers?, positions?, top_k=5, target_token?, steer?}` | `{job_id}` | 409 if a training run is active |
| GET | `/api/internals/jspace/jobs/{job_id}` | — | `{state, result}` | Reload a finished capture |
| GET | `/api/internals/jspace/jobs/{job_id}/events` | — | SSE | `meta`, `layer`, `jacobian`, `intervention`, `done`, `error` |
| GET | `/api/internals/jobs` | — | `{items}` | Recent captures, newest first |

### 6.3 Data contracts

**Graph** (`GET /api/internals/graph`):

```json
{
  "nodes": [{"id":"nod_…","type":"model","name":"Bubba-Core-1.785B","aliases":["1.785B"],
             "confidence":0.99,"degree":4,"source_record":"rec_…","attributes":{}}],
  "edges": [{"id":"edg_…","src":"nod_a","dst":"nod_b","relation":"has_parameter_count",
             "valid_from":"2026-12-06T10:00:00Z","valid_to":null,"status":"asserted",
             "confidence":0.99,"source_record":"rec_…","qualifiers":{}}],
  "meta": {"node_count":41,"edge_count":118,"as_of":"2026-12-08T12:00:00Z",
           "shadow":true,"source_bytes":524288,"truncated":false}
}
```

**RAG trace** (`POST /api/internals/rag/trace`):

```json
{
  "query": "how many parameters does the 1.785B core have",
  "budget": "standard", "max_tokens": 8192,
  "seeds": [{"record_id":"rec_…","kind":"semantic","channels":["lexical","vector"],
             "rrf":0.0328,"confidence":0.9}],
  "hop1": [{"node_id":"nod_…","name":"Bubba-Core-1.785B","via":"seed"}],
  "hop2": [{"node_id":"nod_…","name":"1,785,312,768","via_edge":{"id":"edg_…",
             "relation":"has_parameter_count","src":"nod_a","dst":"nod_b"}}],
  "pack": {"id":"evp_…","tokens":1840,"confidence":0.94,
           "plan":{"budget":"standard","channels":["graph","lexical","vector"],
                   "retriever":"graphrag","graph_hops":2,"graph_items":6},
           "items":[{"record_id":"graph:edg_…","kind":"graph","quote":"…",
                      "confidence":0.99,"channels":["graph"],"source_ids":["sha256:…"],
                      "truncated":false}]},
  "rendered": "<evidence_pack …>",
  "timings_ms": {"search":41,"graph":12,"pack":3},
  "persisted": false
}
```

**J-Space capture events** (`GET …/events`):

```
event: meta
data: {"job_id":"int-…","model":"non-moe","model_hash":"1f1954…","prompt_sha256":"…",
       "tokens":14,"layers":[0,5,10,15,20,25,30,35],"positions":[13],"dtype":"bfloat16",
       "quantized":false,"note":"logit lens + one Jacobian row; not the J-lens"}

event: layer
data: {"layer":10,"top1":[1234],"top1_text":[" the"],"topk":[[1234,88,7,3,1]],
       "confidence":[0.41],"kl_to_final":[2.13],"entropy":[3.02],"positions":[13]}

event: jacobian
data: {"layer":10,"position":13,"target_token":1234,"target_logit":9.81,
       "gradient_norm":0.77,"top_dimensions":[{"index":512,"value":0.031}],
       "method":"autograd-exact-row"}

event: intervention
data: {"layer":10,"positions":[13],"scale":2.0,"target_token":1234,
       "baseline_top1":1234,"intervened_top1":77,"target_delta":-1.4,
       "delta_norm":3.2,"changed":true,"restored":true,"control":false}

event: done
data: {"job_id":"int-…","elapsed_s":41.2,"result_path":"data/internals/int-…/result.json"}
```

These shapes are the existing `to_dict()` outputs (`lens.py:60-80`, `jacobian.py:29-46`, `interventions.py:46-66`) plus a job envelope. Do not invent new field names for values the code already names.

### 6.4 The one place the design must deviate from the current code

`Retriever.build_evidence()` writes. It inserts an `evidence_pack` row and calls `records.touch()` on up to 10 hits (`retrieval.py:335-351`). A viewer must not do that.

Two honest options:

| Option | How | Trade-off |
|---|---|---|
| **A. Shadow copy + real call** (recommended) | Copy the DB to `TrainWebsite/data/internals/shadow.sqlite3` with `sqlite3.Connection.backup()` from a `mode=ro` source, then run the **real** `build_evidence()` against the copy | The pack is exactly what production would build, including the insert; the write lands in the throwaway copy. Costs one file copy (512 kB today) and a refresh policy |
| B. Read-only re-implementation | Call `search()` + `graph_evidence_items()` and assemble a pack in the viewer module without the insert | No copy, but the viewer's pack can drift from the real one — a second implementation of the budget logic |

Pick **A**, with the copy refreshed on demand (a "Refresh snapshot" button) and at most every 60 s. Label the page: *"Snapshot of the memory store taken at HH:MM:SS. Nothing here writes to the live store."*

### 6.5 Diagram

```
 browser (web/internals.html + internals.js)
   │  GET  /api/internals/graph          ──► app/internals.py ──► shadow.sqlite3 (mode=ro)
   │  GET  /api/internals/graph/node/{id} ─►        │
   │  GET  /api/internals/contradictions ─►        │
   │  POST /api/internals/rag/trace      ──► app/internals.py ──► GraphRAG.retrieve()
   │                                                              └─ on the shadow copy
   │  POST /api/internals/jspace/capture ──► jobs.InternalsManager
   │  GET  …/jobs/{id}/events  (SSE)     ◄── trainer/internals.py (subprocess)
   │                                              │ loads the export once
   │                                              ├─ ActivationMonitor.capture()  → event: layer
   │                                              ├─ jacobian_row()               → event: jacobian
   │                                              └─ intervene() + random control → event: intervention
   ▼
 Cytoscape.js (vendored) renders nodes/edges; a plain table renders the lens grid;
 canvas bars render the Jacobian row; the pack is rendered as text + a table.
```

### 6.6 UI shape (keep it boring)

One page, three tabs, same dark console style as `web/styles.css`.

| Tab | Left | Centre | Right |
|---|---|---|---|
| **J-Space** | prompt box, model select, layers/positions, Run | layer × token grid (top-1 + confidence), click a cell to select layer/position | Jacobian bar chart (top 8 dims), steering panel (scale slider, direction = lens row or random, Run control), baseline vs steered vs control table |
| **Graph** | filters (type, `as_of`, show expired, show contradictions), counts | Cytoscape canvas | selected node: type, aliases, attributes, source record, neighbours, assertions |
| **Graph RAG** | query box, budget, hops | three columns: seeds → hop 1 → hop 2, each item showing channel and score | pack table (kind, confidence, channels, truncated) + rendered `prompt_block()` text + timings |

No 3D, no animation, no auto-orbit. The graph is 40 nodes; a 2D canvas with a force layout is enough and stays readable at 1280×800 (`CONTRACT.md:139`).

---

## 7. Build order

Six phases. Each one ships something usable and leaves the app working. Effort is for one developer who knows the tree; it excludes review.

| Phase | What ships | Effort | Depends on | Proof it works |
|---|---|---|---|---|
| **0. Read-only foundation** | `app/internals.py`: shadow copy, `mode=ro` open, counts; `GET /api/internals/status`; nav link; empty page with three tabs | 1 d | nothing | `GET /api/internals/status` returns counts that match `sqlite3 store/memory.sqlite3 "select count(*) from graph_node"`; `store/` mtime unchanged after 100 requests |
| **1. Graph viewer** | `GET /graph`, `/graph/node/{id}`, `/contradictions`; Cytoscape vendored; filters; detail panel | 2–3 d | 0 | Node/edge counts match SQL; expired edges render faded; a contradiction is visible; no write to `store/` (check mtime + `PRAGMA data_version`) |
| **2. Graph RAG trace** | Trace recorder on the shadow copy; `POST /rag/trace`; three-column view; rendered pack text; timings | 2–3 d | 0 | The same query returns the same seeds twice in a row; `persisted:false`; the live `evidence_pack` row count does not change |
| **3. J-Space capture (lens only)** | `trainer/internals.py`, `InternalsManager`, capture route, SSE, layer grid; caps on layers/positions | 3–4 d | 0 | A capture on `exports/bubba-154m-hf` streams 8 `layer` events then `done`; a capture while a run is active returns 409; peak VRAM is logged |
| **4. Jacobian row + steering** | `jacobian` and `intervention` events; bar chart; steering panel with random control | 2 d | 3 | `restored:true` on every intervention; the random control reports `control:true` and a different `target_delta`; the same seed gives the same control vector |
| **5. Warm worker + polish** | Optional persistent capture process, cancel, history (last 20), JSON export, docs | 2–3 d | 3, 4 | A second capture on the same model starts in <5 s; cancel stops within one layer; `CONTRACT.md` matches the routes |

**Total: 12–16 working days.** Phases 1 and 2 are independent of 3–5 and can be done in either order; phase 0 is a hard prerequisite for all of them.

### 7.1 What phase 3 must add to the library (small, surgical)

| Change | File | Why |
|---|---|---|
| A `progress` callback on `logit_lens` (called per layer) | `bubba/cognition/jspace/lens.py:159` | Otherwise the first event arrives after the whole capture |
| A `progress` callback on `intervene` (before, after, restored) | `interventions.py:86` | The steering panel wants the baseline before the steered result |
| PEFT-aware norm resolution | `lens.py:14-24` (reuse `hooks.decoder_layers`'s path list) | The console loads 4-bit QLoRA (`JS-06`) |
| A hard cap on `positions × layers` | `lens.py:159` | Prevents the 34–69 GB tensor (`JS-03`) |

These are library edits, not viewer edits. They are also fixes the audit already asks for (`fix-plan.md` step 2.6), so they should land as one change with tests, not as viewer glue.

### 7.2 Tests and checks per phase

| Phase | Automated | Manual |
|---|---|---|
| 0 | `TestClient` test: `/api/internals/status` 200; `store/` mtime unchanged | Open the page, see counts |
| 1 | Test: graph JSON has every edge's `src`/`dst` in `nodes`; test: `as_of` filter drops an expired edge | Click a node, check the source record resolves |
| 2 | Test: trace on a fixture DB returns `persisted:false` and leaves `evidence_pack` count unchanged | Compare the rendered text to `bubba memory evidence` output for the same query |
| 3 | Test: capture job on the 154M export emits `meta` then N `layer` events then `done`; test: 409 while a run is active | Watch the grid fill layer by layer |
| 4 | Test: `restored` is true; test: control uses a different direction with the same norm | Move the scale slider, see the top-1 change and the control not change |
| 5 | Test: cancel sets the STOP file and the job ends `cancelled`; test: history prunes to 20 | Reload the page and reopen a finished capture |

---

## 8. Data safety

| Rule | How |
|---|---|
| **Never write to `store/`** | Open the source with `sqlite3.connect("file:…?mode=ro", uri=True)`; copy with `Connection.backup()` into `TrainWebsite/data/internals/shadow.sqlite3`; open the copy with `mode=ro` and `PRAGMA query_only=ON` |
| **Never call the write path** | The RAG viewer runs `build_evidence()` only against the copy. If a future refactor adds `dry_run=True`, switch to it and delete the copy |
| **Refresh, do not poll** | The copy refreshes on a button press or after 60 s, never per request |
| **Do not touch the running trainer** | `POST /api/internals/jspace/capture` returns 409 while `jobs.trainer.active()` is set, exactly like `POST /api/doctor` (`main.py:88-99`). Graph and RAG views are CPU-only and stay available |
| **Cap the GPU work** | Default 8 layers, 32 positions, `top_k=5`; refuse a capture whose `layers × positions × 65,536 × 2 bytes` exceeds a configured ceiling (default 2 GB) |
| **No new port** | Everything is served by the existing app on `127.0.0.1:8765` |
| **No outbound calls** | Vendor Cytoscape; no CDN, no fonts, no analytics |
| **No secrets in the page** | The capture job receives a model folder name, not a path; `config.resolve_model()` already restricts it to `exports/` |
| **Retention** | Captures live in `TrainWebsite/data/internals/<job_id>/` (result JSON + log); keep the last 20 and prune on start, like `cleanup_stale()` does for runs |
| **Honest labels** | The J-Space tab states it is a logit lens + one Jacobian row; the RAG tab states the pack is from a snapshot and is not persisted |

---

## 9. Open decisions for the owner

| # | Decision | Options | My default | Why |
|---|---|---|---|---|
| 1 | Where the model loads for a capture | (a) one-shot subprocess per capture, (b) warm worker that stays alive | **(a) first, (b) in phase 5** | (a) is 60 lines and cannot leak GPU memory; (b) is faster but adds a second long-lived process to supervise |
| 2 | Precision for the capture | bf16 (exact lens) vs 4-bit (matches the trainer) | **bf16 when VRAM is free, else 4-bit with a warning** | A lens on quantised weights is approximate; say so on the page |
| 3 | RAG trace source | shadow copy vs read-only re-implementation | **shadow copy** | Same code path as production; no drift |
| 4 | Page naming | "J-Space" vs "Activation lens" | **"J-Space — logit lens, Jacobian row, steering"** with the caveat line | Keeps the owner's word, drops the false claim |
| 5 | Keep the Obsidian mirror | keep as an "Open in Obsidian" button vs drop | **keep** | It already exists (`vault_mirror.py`), costs one button, and is the best offline view |
| 6 | Auth on the new routes | none (consistent with the accepted risk) vs a token | **none for GET, `X-TrainWebsite` for POST** | Matches the app; the owner accepted the local risk. Revisit if the console ever binds non-loopback |
| 7 | Capture history | keep 20 vs keep none | **keep 20** | Lets the owner compare two prompts without re-running |
| 8 | Graph size ceiling | 500 elements vs unlimited | **500 with a "truncated" flag** | The store is small today; the flag prevents a silent lie later |

---

## 10. Sources

Versions and dates as read on 2026-12-08. A source is listed only if it changed a decision above.

### The two example repos

| Source | Version / date | What it settled |
|---|---|---|
| [Sweaterdog/J-Space-Explorer](https://github.com/Sweaterdog/J-Space-Explorer) | Apache-2.0, 0.1.0, last commit 2026-07-20, 10 stars, no releases | Borrow the grid + steer/baseline UX; reject as a dependency (fits an averaged Jacobian, own port 8000, own model loader) |
| [its `server.py`](https://raw.githubusercontent.com/Sweaterdog/J-Space-Explorer/main/src/jspace/server.py) | 2026-07-20 | `/api/lens`, `/api/intervene` shapes; `include_baseline` idea |
| [its `config.py`](https://raw.githubusercontent.com/Sweaterdog/J-Space-Explorer/main/src/jspace/config.py) | 2026-07-20 | `127.0.0.1:8000`, `attn_implementation="eager"`, bf16, `trust_remote_code` |
| [lyon-industries/graphrag-workbench](https://github.com/lyon-industries/graphrag-workbench) | MIT, v2.0.0 tag, last commit 2026-07-18, 712 stars | Reject as a dependency (Next.js on 3000 + GraphRAG engine, hard-coded four JSON artifacts, no retriever) |
| [its `lib/graphData.ts`](https://raw.githubusercontent.com/lyon-industries/graphrag-workbench/main/lib/graphData.ts) | 2026-07-18 | Proves the schema mismatch: `entities/relationships/communities/community_reports` |
| [its `GraphVisualizer.tsx`](https://raw.githubusercontent.com/lyon-industries/graphrag-workbench/main/components/GraphVisualizer.tsx) | 2026-07-18 | three.js + d3-force-3d interaction reference |
| [issue #5 "Failed to fetch entities.json"](https://github.com/lyon-industries/graphrag-workbench/issues) | opened 2025-11-28, closed 2026-07-12 | Its loader is brittle; another reason not to adopt |

### Interpretability

| Source | Version / date | What it settled |
|---|---|---|
| [TransformerLens](https://pypi.org/project/transformer-lens/) | 4.5.0, 2026-12-06 | `HookedTransformer` removed in 4.0; adapter registration needed for a custom arch → reject as the hook layer |
| [TransformerLens 4.0 release notes](https://transformerlensorg.github.io/TransformerLens/content/news/release-4.0.html) | 2026-09-21 | Confirms the removal |
| [External adapter registration](https://transformerlensorg.github.io/TransformerLens/content/adapter_development/external-adapter-registration.html) | 2026 | The only supported path for `BubbaForCausalLM`; still cannot see the 4-bit instance |
| [Neuronpedia docs](https://docs.neuronpedia.org/) · [self-hosting](https://docs.neuronpedia.org/open-source/self-hosting) | live service, 2026 | Needs SAEs + Postgres/pgvector + a GPU inference service → reject |
| [circuitsvis](https://github.com/TransformerLensOrg/CircuitsVis) | MIT, 1.43.3, 2024-12-18 | Model-agnostic token/attention renderer; optional inside our page |
| [nnsight](https://pypi.org/project/nnsight/) | MIT, 0.8.4, 2026-11-23 | The only general tracer that plausibly wraps `trust_remote_code`; still loads its own weights → not used |
| [SAELens](https://pypi.org/project/sae-lens/) | MIT, 6.56.15, 2026-12-06 | Framework-agnostic, but needs a trained SAE that does not exist |
| [SAE-Vis](https://pypi.org/project/sae-vis/) | MIT, 0.3.7, 2026-02-27 | Author stopped maintaining; needs an SAE → reject |
| [SAEDashboard](https://pypi.org/project/sae-dashboard/) | MIT, 0.8.0, 2026-04-24 | TransformerLens hook names + an SAE → reject |
| [nostalgebraist — the logit lens](https://www.alignmentforum.org/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens) | 2020 | The method we actually have; ~30 lines, no library |
| [tuned-lens](https://github.com/AlignmentResearch/tuned-lens) | MIT, 0.2.0, 2023-07-18 | Stale; a training job, not a viewer |
| [LogitLensKit](https://github.com/davidbau/logitlenskit) | MIT, 2026 | Good renderer reference; hard-coded model registry → not adopted |
| [Drowse](https://github.com/a9lim/drowse) | **AGPL-3.0**, 6.1.4, 2026-11-12 | Local lens/steering dashboard, but AGPL and assumes standard block paths → reject |
| [Streamlit](https://pypi.org/project/streamlit/) | Apache-2.0, 1.68.0, 2026-12-01 | Port 8501, telemetry on by default → reject as host |
| [Gradio](https://pypi.org/project/gradio/) | Apache-2.0, 6.33.0, 2026-12-01 | Port 7860, analytics on by default → reject as host |
| [Plotly Dash](https://pypi.org/project/dash/) | MIT, 4.5.2, 2026-11-27 | Best multi-panel host if a framework were allowed; not needed |
| [Panel](https://github.com/holoviz/panel/releases) | BSD-3, 1.11.2, 2026-12-01 | Same |
| [NiceGUI](https://pypi.org/project/nicegui/) | MIT, 4.1.0, 2026-11-24 | Binds `0.0.0.0` by default → reject |
| [RepE](https://github.com/andyzoujm/representation-engineering) · [repeng](https://github.com/vgel/repeng) | MIT, 2024 / active | Steering-vector method reference; no UI |

### Graph visualisation

| Source | Version / date | What it settled |
|---|---|---|
| [Cytoscape.js 3.35.0](https://github.com/cytoscape/cytoscape.js/releases/tag/v3.35.0) | MIT, 2026-11-10 | **The pick**: canvas, no build step, JSON elements, CSS-like selectors |
| [Cytoscape performance notes](https://github.com/cytoscape/cytoscape.js/blob/master/documentation/md/performance.md) | 2026 | 40 nodes / 100 edges is far below the problem size |
| [Cytoscape extensions](https://github.com/cytoscape/cytoscape.js/blob/unstable/documentation/md/extensions.md) | 2026 | `fcose`/`dagre` available if the default layout is not enough |
| [vis-network](https://github.com/visjs/vis-network/releases) | Apache-2.0, 10.1.5, 2026-11-08 | Runner-up; 323 open issues |
| [sigma.js 4.0.6](https://github.com/jacomyal/sigma.js/releases) · [graphology 0.26.0](https://github.com/graphology/graphology/releases/tag/0.26.0) | MIT, 2026-11-10 / 2025-02-08 | WebGL wins only at 10k+ nodes → reject for now |
| [d3-force](https://d3js.org/d3-force) | ISC, d3 7.9.2, 2026-11-03 | Hand-rolling costs hundreds of lines for what Cytoscape gives in ~40 |
| [Neo4j Bloom FAQ](https://neo4j.com/product/bloom-faq/) · [prerequisites](https://neo4j.com/docs/bloom-user-guide/current/bloom-installation/bloom-prerequisites) | Bloom 6.x-2.37.1, 2026-10-23 | Enterprise + plugin + activation key → reject |
| [Memgraph Lab install](https://memgraph.com/docs/getting-started/install-memgraph/docker) · [EULA](https://download.memgraph.com/legal/memgraph-lab-user-license-agreement.pdf) | 3.14.2, 2026-11-03 | Proprietary, second server, telemetry → reject |
| [Oxigraph](https://pypi.org/project/oxigraph/) | MIT/Apache-2.0, 0.5.13, 2026-10-22 | RDF + SPARQL endpoint on 7878 → reject |
| [Gephi 0.11.4](https://github.com/gephi/gephi/releases/tag/v0.11.4) · [Gephi Lite v1.1](https://gephi.wordpress.com/2026/10/07/gephi-lite-v1-1/) | CDDL/GPL, 2026-11-01; GPL-3.0, 2026-10-07 | Snapshot only; Lite has no CSV and its hosted build uses a Matomo pixel → reject as the viewer |
| [Obsidian graph view](https://help.obsidian.md/plugins/graph) · [Canvas](https://help.obsidian.md/canvas) · [JSON Canvas spec](https://github.com/obsidianmd/jsoncanvas) | Obsidian 1.15.1, 2026-11-12 | The existing vault mirror is a snapshot, not an explorer → keep as an export button |
| [sqliteviz graph docs](https://sqliteviz.com/docs/graph) | Apache-2.0, 0.30.0, 2026-04-15 | Wants the `.db` uploaded into the browser → reject |

### RAG tracing and streaming

| Source | Version / date | What it settled |
|---|---|---|
| [Arize Phoenix licence](https://arize.com/docs/phoenix/self-hosting/license) · [configuration](https://arize.com/docs/phoenix/self-hosting/configuration) | ELv2, arize-phoenix 22.1.0, 2026-11-26 | Local and capable, but a second port (6006/4317), a second datastore, telemetry on by default → reject now, note as upgrade path |
| [Langfuse self-hosting](https://langfuse.com/self-hosting) · [docker-compose](https://langfuse.com/self-hosting/deployment/docker-compose) · [LICENSE](https://github.com/langfuse/langfuse/blob/main/LICENSE) | MIT core, v4.94.0, 2026-12-04 | 7 services, 3 databases → reject |
| [LangSmith self-hosted](https://docs.langchain.com/langsmith/self-hosted) · [pricing](https://www.langchain.com/pricing) | proprietary, Enterprise licence key | Off-machine or Enterprise → reject |
| [W&B Weave](https://docs.wandb.ai/weave) | SaaS | Account + API key, traces leave the machine → reject |
| [Logfire](https://pypi.org/project/logfire) | SDK MIT 5.6.0, 2026-11-11; platform closed | Hosted by default → reject |
| [TruLens](https://www.trulens.org/getting_started/dashboard/) | MIT, 2.16.0, 2026-10-19 | MIT local fallback; Streamlit on 8501 |
| [Ragas](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/) | Apache-2.0, 0.4.4, 2026-11-14 | No UI → not a viewer |
| [OTel GenAI semconv](https://github.com/open-telemetry/semantic-conventions-genai) · [retrieval.md](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/retrieval.md) | v0.1.0, 2026-11-21, status **Development** | Use as an export mapping only, never as the storage schema |
| [MDN — server-sent events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events) | last modified 2026-09-03 | The 6-connection limit is per browser + origin; one stream per tab |
| [FastAPI SSE](https://fastapi.tiangolo.com/tutorial/server-sent-events) · [sse-starlette](https://github.com/sysid/sse-starlette) | FastAPI native SSE; sse-starlette BSD-3 | The app's existing `StreamingResponse` + `config.sse()` is enough; `Last-Event-ID` resume is the upgrade if reconnects matter |

### What I could not research or check

| Item | Why |
|---|---|
| Whether the 1.785B export loads in bf16 on this 12 GB card alongside Windows desktop use | Needs a real load; the audit did not run one |
| Real capture latency (model load + 8 layers + Jacobian + intervention) | Needs a GPU run; the estimate in phase 3 is a guess from the 3.5 GB weight size |
| Whether `lens.py` works on the 4-bit QLoRA model without the PEFT fix | Derived from the path lists (`lens.py:14-24` vs `hooks.py:16-30`), not executed |
| Whether Cytoscape's `cose` layout is readable at 40 nodes with 118 edges | Needs the real data rendered; the count comes from `vault/02-Entities/` (41 notes) |
| Exact `evidence_pack` row count today | Would need a query against the live store; only the 512 kB file size was measured |
| Whether any second person or process uses the console | Owner's statement only; the accepted-risk note depends on it |
| Neuronpedia's exact release version | No versioned release page was read |
| LangSmith's licence text | Not published; inferred from the Enterprise licence-key requirement |

