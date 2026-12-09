# The Internals page

The Internals page (`TrainWebsite/web/internals.html`; **07 Internals** in the
menu) shows what the model and the memory store are doing. Three tabs, loopback
only, no login.

## What the three tabs show

- **Graph knowledge.** The store's nodes, edges and contradictions as a graph.
  Click a node for its type, confidence, source record, assertions and
  neighbours. Filters for node type and for a date, and a Refresh button that
  takes a new copy of the store.
- **J-Space.** One prompt, one model load: the logit lens as a grid of layers
  by token position, one exact Jacobian row, and a steering panel that runs the
  prompt again with a direction at one layer and compares it with the run
  without the direction and with a random control.
- **Graph RAG.** One question, one retrieval: the records the search found, two
  hops of graph expansion from them, the evidence pack in the order the model
  gets it, and the exact prompt block with the timings.

## How to start each one

- **Graph knowledge** starts when the tab opens. Use the filters, or press
  Refresh snapshot to copy the store again.
- **A capture** (J-Space): pick a model, type a prompt, press Run capture. One
  model load per capture, about 5 seconds on the 154M export. It needs no
  training run.
- **A trace** (Graph RAG): type a question, press Run trace. About 150
  milliseconds.

Cancel stops a running capture and removes its folder; a capture that already
finished keeps its folder, because that folder is its record. Cancel on a trace
is for a slow one, since a trace usually finishes before the request arrives.
History lists the last 20 captures and traces; click one to fill the page again.
The list lives in the server process. Export saves a JSON file: `jspace-capture-<model>-<time>.json` or
`rag-trace-<question>-<time>.json`. A stopped capture has nothing to export.

The history list is lost when the server restarts; the JSON files on disk stay.
A trace opened from the list still opens and still exports after its own file
was pruned, because the list keeps a copy in memory, and that copy lasts until
the server restarts.

## The one-capture-at-a-time rule

A capture loads a copy of the model onto the card. It refuses with a 409 while a
training run is active and while another capture runs, and a training run
refuses with a 409 while a capture holds the model. Stop the run, or wait for it
to finish, then capture. A trace needs no model and no GPU, so it runs while a
training run goes.

## Where the data lives

The page writes only under `TrainWebsite/data/internals/`: the snapshot copy,
one folder per capture in `jobs/`, and one `rag-<id>.json` record per trace in
`traces/` (the newest ten). A trace's working folder is deleted after every
trace, so only the record stays. The live `store/` is only read and copied. A
trace runs on its own throwaway copy and deletes it: `persisted: false` means
nothing reached the live store.

## What the numbers mean

A lens cell (J-Space):

| Field | Meaning |
|---|---|
| `top-1` | the token the model would pick at this layer and position |
| `confidence` | the probability of that token, 0 to 1 |
| `KL to final` | how far this layer's guess is from the final layer's; smaller is closer |
| `entropy` | how spread out the guess is; higher is less sure |

The Jacobian row: `|grad|` is the length of the row read from the layer,
`autograd-exact-row` says it is a real gradient and not an estimate, and `shape`
is how many values it has (the hidden size).

Steering:

| Field | Meaning |
|---|---|
| `delta norm` | how far the steered run moved from the baseline |
| `control` | the same change made with a random direction |
| `excess` | the steered move minus the control's; near zero means the direction did nothing special |
| `restored` | the run without the patch matched the baseline again |

A trace pack:

| Field | Meaning |
|---|---|
| `hop 0/1/2` | 0 at a seed node, or on an edge whose two ends are both seed nodes; then one or two steps from it |
| `channel` | where the item came from: `lexical`, `vector` or `graph` |
| `confidence` | the stored confidence of that record or edge |
| `stopped_short` | why the pack is under its budget: `hit_limit`, `per_item_cap` or `no_more_items` |

## The limit on retrieval today

The store holds 49 vectors from the retired `hashing-1024` embedder. The active
one is `hashing-1024-v3`, so the vector channel reads nothing and every answer
is keyword (lexical) only. The Graph RAG tab says so under the seeds. The owner
has not decided whether to re-embed or to retire the old shard, so nothing on
this page changes it.

## If it looks wrong

- An empty graph means the store has no nodes yet. The bar at the top shows the
  store path and its size.
- A 409 on a capture names the training run that holds the card.
- Export says `capture not found`: the capture was stopped, so its folder was
  removed, or it is older than the last 20 captures and was pruned. There is no
  folder and no log left to read.
- Export says `this capture has no result to export`: the capture failed before
  it wrote `result.json`. Its folder and its log are still there.
- A trace with an empty pack and a warning: no record in the store matches the
  question.
- An empty history after a restart is expected: the files are still in
  `TrainWebsite/data/internals/`.
