# BubbaAI

BubbaAI is a language-model project with three parts:

- A **1.785B decoder** with a gated "sidecar" bus. The bus can attach extra
  modules to the model, such as a mixture of experts.
- A **memory store**. It keeps notes in SQLite, builds a graph of entities and
  links from them, and turns a question into a cited evidence pack.
- A **local web console** in `TrainWebsite/`. It trains the model, and it shows
  what the model and the memory store are doing.

The first public model is the **MoE** version:
`bubba-1_785b-256k-with-moe`. It has 1,887,222,817 parameters, 11 sidecars, and
a 262,144-token context setting. Its weights come from random start, then a
2,000-step training run. Read the honest limits in
[`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) before you use it.

Two sidecars are **experimental and off**: `liquid` and `recurrent`. The public
weights were trained with them off, so their parts hold no trained values. The
other 9 sidecars are active. You can switch the two off-by-default sidecars on,
but they will not add trained behaviour.

## 1. What you need

| Need | Detail |
|---|---|
| Operating system | Windows 10 or 11. Linux and macOS work the same way, with the differences listed in §4. |
| Python | 3.10 or newer. The repo is tested on 3.12 (`.python-version`). |
| GPU for training | An NVIDIA card with 8 GB or more free memory. The numbers in this repo come from a 12 GB card. |
| GPU for J-Space | The same. A capture loads the model, so it needs the same free memory. |
| Disk | About 6 GB for the Python packages, 3.6 GB for the MoE model, and about 0.3 GB for each training checkpoint. |
| RAM | 16 GB is enough. |

**What works without a GPU:** the memory store, the graph viewer, the Graph RAG
trace, the docs, and the test suite. These use the CPU only.

**What needs a GPU:** training, the Doctor check, and a J-Space capture. A
machine without a usable CUDA PyTorch cannot start a training run.

## 2. Install

### Windows

1. Install Python 3.12 from <https://www.python.org/downloads/windows/>. Tick
   **Add python.exe to PATH**.
2. Get the code and enter the folder:

   ```powershell
   git clone https://github.com/RNGBubba/BubbaAI.git
   cd BubbaAI
   ```

3. Make a virtual environment and install the library and the test tools:

   ```powershell
   py -3 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
   ```

4. Install the model and web stack. This step downloads PyTorch, so it takes a
   while:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r TrainWebsite\requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
   ```

5. Check the install:

   ```powershell
   .\.venv\Scripts\python.exe -m bubba --version
   ```

   It prints `bubba 0.1.0`.

You can skip steps 3 and 4 by running `Start-TrainWebsite.cmd`. That file makes
the `.venv`, installs the packages, and starts the console.

### Linux and macOS

Steps 2 and 3 are the same, with these changes:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pip install -r TrainWebsite/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
python -m bubba --version
```

- On Linux, keep the `--extra-index-url` line: the default PyTorch wheel has no
  CUDA.
- On macOS there is no CUDA. The memory store, the graph viewer and the Graph
  RAG trace still work. Training and J-Space do not.
- On macOS or Linux, use `.venv/bin/python` where this page says
  `.\.venv\Scripts\python.exe`.

## 3. First run: the memory store

The repo does not include a memory store. The first `observe` makes one under
`store/`.

```powershell
.\.venv\Scripts\python.exe -m bubba memory stats
```

The first run reports zero records. That is correct: the store is empty.

Store a note:

```powershell
.\.venv\Scripts\python.exe -m bubba memory observe "The Bubba 1.785B model was trained on TinyStories." --kind semantic --confidence 0.9
```

Run a consolidation pass. It builds the search indexes, the vault mirror and the
graph:

```powershell
.\.venv\Scripts\python.exe -m bubba memory pass --reason "first run"
```

Search:

```powershell
.\.venv\Scripts\python.exe -m bubba memory search "tiny stories" --limit 3
```

## 4. Start the training website

Windows:

```powershell
.\Start-TrainWebsite.cmd
```

Or start it by hand from the `TrainWebsite` folder:

```powershell
cd TrainWebsite
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8765
```

Linux or macOS:

```bash
cd TrainWebsite
../.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8765
```

Open <http://127.0.0.1:8765>. The server listens on `127.0.0.1` only, so other
machines cannot reach it. There is no login.

The pages are:

| Page | What it does |
|---|---|
| 01 Overview | Live loss, eval loss, throughput, GPU use and the console of the run that is active. |
| 02 New run | Pick a model, a dataset, a context length, a step count and a train mode, then start a run. |
| 03 Datasets | Search Hugging Face, preview a dataset, download a slice or the full split. |
| 04 Runs | Every run, its numbers and its checkpoints. |
| 05 Export | Merge a checkpoint into a full model, or convert the dense core to GGUF. |
| 06 Doctor | Measure which context lengths fit on your card. |
| 07 Internals | The three viewers: Graph knowledge, Graph RAG and J-Space. |

Training starts in its own console window. Closing the browser does not stop a
run.

## 5. Graph knowledge

Address: <http://127.0.0.1:8765/internals.html#graph>. The Internals page opens
on this tab by default.

Before you look, the page needs a snapshot:

1. Press **Refresh snapshot** in the Snapshot panel on the left. The page copies
   `store/memory.sqlite3` into `TrainWebsite/data/internals/`. It never opens
   your live store.
2. The page then reads only that copy.

What you see:

- A node-link drawing of the graph. Nodes are coloured by type.
- Edges carry a relation name and a validity window.
- An expired edge ends at its `valid_to` date. It is drawn faded and dashed.
- The **Filters** panel sets node types, an **as of** date, and whether expired
  edges show.
- **Contradictions** lists pairs of claims that disagree.
- Click a node to see its attributes, its source record, its assertions and its
  neighbours.

Where the data comes from: your own store. The graph lives in the `graph_node`,
`graph_alias`, `graph_edge`, `assertion` and `contradiction` tables. An
observation adds graph rows only when you give it entities and relations, or
when a consolidation pass adds them. If the drawing is empty, add an
observation with entities and run `bubba memory pass`.

## 6. Graph RAG

Address: <http://127.0.0.1:8765/internals.html#rag>.

Type a question and press **Run trace**. The page shows every step of the
retrieval path that the library really uses. It runs on a throwaway copy of the
store and writes nothing to it.

The numbers:

| Number | Meaning |
|---|---|
| **Seeds** | The records that the hybrid search returned, in fusion order. The first 12 become the graph seeds. |
| **Seed nodes** | The graph nodes the walk starts from. A node is a seed when its source record is one of those 12, or when the question names it. |
| **Walk** | Two hops from the seeds. At most 60 nodes and 100 edges. Each item shows the hop that found it. |
| **Pack items** | The evidence that fits the token budget, in pack order. Each row shows its channel, its confidence and whether the quote was cut. Up to 60 rows show at once. |
| **Tokens** | The size of the pack against the budget you picked: `cheap` 2,048; `standard` 8,192; `deep` 253,952. `deep` needs a reason of 12 characters or more. |
| **Timings** | Milliseconds for the copy, the search, the graph walk, the pack and the total. |
| **Prompt block** | Exactly the text the model would receive, never cut. |

How to read a trace: start with the seeds. If the record you expected is not
there, the search missed it, not the graph. Then read the walk: a hop is only
useful when its edge has a source record. Then read the pack: an item with no
channel or a low confidence did not fit well.

The trace needs about 150 milliseconds and no GPU. It runs while a training run
uses the card. If the vector channel is empty, the page says so: the store's
vectors may belong to an older embedder, and the trace then uses text search
only.

## 7. J-Space

Address: <http://127.0.0.1:8765/internals.html#jspace>.

A capture needs a model export in `exports/`. Without one the tab says why it
cannot run.

1. Pick the model in the **Model** list.
2. Type a prompt.
3. Leave **Layers** and **Positions** empty for the defaults: 8 evenly spaced
   layers and the last token.
4. Press **Run capture**.

A capture loads the model in a short separate process, so it takes a few
seconds. It holds the GPU while it runs. One capture runs at a time, and a
capture is refused while a training run is active. A training run is refused
while a capture is active.

The panels:

| Panel | What it shows |
|---|---|
| **Layer and token grid** | One row per captured layer, one column per captured token position. Each cell holds the top-1 token and the confidence for that layer and position. Click a cell to open its top-k tokens, confidence, entropy and distance to the final layer. |
| **Jacobian row** | One exact autograd row: how much each of the 8 largest hidden dimensions pushes the chosen target token at that layer. It is one row, not a full Jacobian matrix. |
| **Steering** | A second capture of the same prompt with a direction added at one layer. It shows the baseline, the steered result and a matched random control, with `changed` and `restored` for each. A second capture loads the model again. |

The capture runs in bf16 when the card has room, and in 4-bit with a warning
when it does not. A 4-bit lens is close, not exact. The page shows which one
ran.

## 8. The memory store

- It lives in `store/`. The main file is `store/memory.sqlite3`. Raw text is in
  `store/raw/`, vectors are in `store/vectors/`.
- **It is not in the repo.** Your store starts empty and stays yours.
- The first `bubba memory observe` creates it. You do not need a setup command.
- `bubba memory stats` shows the size and the counts.
- `bubba memory pass` builds the search indexes, the graph and the vault mirror.
- `bubba memory vault sync` writes the Obsidian mirror into `vault/`, if you
  want one.
- `python scripts/backup_memory.py --verify` copies the store before you change
  it.

The viewer never writes to the store. It reads a copy.

## 9. The MoE model

Download it from Hugging Face:
<https://huggingface.co/RNGBubba/bubba-1_785b-256k-with-moe>.

Size: **3.6 GB** for the folder. The weights file `model.safetensors` is 3.77 GB
(1,887,222,817 parameters in bf16).

Put the folder at `exports/bubba-1_785b-256k-with-moe` and keep that name. The
console and the scripts find the model by its folder name.

```powershell
.\.venv\Scripts\python.exe -m pip install "huggingface_hub[cli]"
hf download RNGBubba/bubba-1_785b-256k-with-moe --local-dir exports/bubba-1_785b-256k-with-moe
```

Load it with plain Transformers:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "exports/bubba-1_785b-256k-with-moe"
model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype="bfloat16")
tokenizer = AutoTokenizer.from_pretrained(path)
model.to("cuda")

inputs = tokenizer("The capital of France is", return_tensors="pt").to("cuda")
print(tokenizer.decode(model.generate(**inputs, max_new_tokens=8, do_sample=False)[0]))
```

`trust_remote_code=True` is needed: the folder carries its own model code
(`modeling_bubba.py`, `configuration_bubba.py`). Read that code before you trust
it.

The folder holds a `manifest.json` with the hash of the weights file. The
console refuses a folder whose weights do not match. Use
`TRAINWEBSITE_ALLOW_UNVERIFIED=1` only for a folder that has no manifest, such
as a model you made yourself.

The trained adapter from the public run sits in the same Hugging Face
repository. Its `adapter.json` records `disabled_sidecars: ["liquid",
"recurrent"]`, which is exactly how the run was made.

**About liquid and recurrent.** These two sidecars are experimental and off. The
public weights were trained with them off, so their parts hold no trained
values. They are still in the file, and their gates still exist, so a load does
not fail. Turning them on runs untrained code on your prompt; it does not add
skill. The 9 active sidecars are `moe`, `latent_moe`, `engram`, `hypernetwork`,
`looped_depth`, `cross_attention`, `concept`, `diffusion` and `jepa`.

## 10. Training

Open the console, go to **02 New run**, pick a model and a dataset, then choose a
train mode.

| Mode | What it trains | Notes |
|---|---|---|
| `fast` | The dense core and the MoE routing. Liquid and recurrent are skipped. | Default. This is the mode the public model used. |
| `full` | Everything, including liquid and recurrent. | Much slower, because those two sidecars loop over tokens in Python. |
| `core` | The dense core only. No bus, no MoE. | For controls and for a small card. |

Measured on a 12 GB card, one batch of forward and backward:

| Context | `fast` | Peak VRAM |
|---|---|---|
| 512 | 0.65 s | 4.27 GB |
| 1024 | 1.09 s | 4.46 GB |
| 2048 | 2.06 s | 4.85 GB |
| 4096 | 4.25 s | 5.63 GB |

`full` takes about 34 s for one 512-token batch, so about 50 times slower than
`fast`. At `grad_accum` 8, one weight update is 8 batches: about 16 s at 2048 in
`fast`, and about 4.5 minutes at 512 in `full`. A 2,000-step run at 2048 in
`fast` takes about 9 to 12 hours.

Only one run at a time. The GPU is single-tenant, so a second run, a Doctor
check or a J-Space capture is refused with HTTP 409 while a run is active. Stop
a run with the **Stop** button; it saves a checkpoint first.

Checkpoints hold the adapter, the optimizer state and a `state.json`. One
checkpoint is about 0.3 GB. **05 Export** merges a checkpoint into a full model.

## 11. Troubleshooting

| Problem | Fix |
|---|---|
| `setup.ps1` says PyTorch cannot see CUDA | Install the CUDA wheel: `pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu132`. Check the NVIDIA driver first. |
| `uvicorn` exits at once: port already in use | Another copy runs. Open <http://127.0.0.1:8765>, or start with `--port 8787`. |
| The Model list is empty | The export folder is missing or has the wrong name. It must be `exports/bubba-1_785b-256k-with-moe` with `config.json` and `model.safetensors` inside. |
| "refusing to load ... no recorded hash" | The folder has no `manifest.json`. Use `TRAINWEBSITE_ALLOW_UNVERIFIED=1` only for a model you made. |
| "weights do not match manifest.json" | The weights file changed or is incomplete. Download it again. |
| A run will not start: 409 | A run, a Doctor check or a capture is active. Wait, or stop it. |
| CUDA out of memory | Lower the context length, choose `core`, or close other GPU programs. Check **06 Doctor**. |
| The graph tab is empty | Your store has no graph rows. Add an observation with entities and run `bubba memory pass`, then press **Refresh snapshot**. |
| The Graph RAG pack is empty | The store has no record for that question. Add notes first. |
| The vector channel is empty | The stored vectors belong to an older embedder. Run `bubba memory pass` to re-embed, or read the note on the page. |
| J-Space says it cannot run | No model export in `exports/`, or a training run holds the GPU. |
| A capture is slow the first time | The process loads the whole model. Later captures do the same; there is no warm worker. |
| Tests fail with a store error | The tests guard the live store. Run them from the repo root with no `BUBBA_ALLOW_LIVE_STORE` set. |

## 12. Licence and credit

- The code is **Apache-2.0**. See [`LICENSE`](LICENSE).
- The model weights are the output of a training run on
  [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), which
  is licensed **CDLA-Sharing-1.0**. That licence covers the data. It puts no
  condition on a model trained on it.
- The graph view uses **Cytoscape.js** (MIT, The Cytoscape Consortium), vendored
  at `TrainWebsite/web/vendor/cytoscape.min.js`. The notice is in
  [`NOTICE`](NOTICE).
- Third-party Python packages keep their own licences. Exact versions are in
  `requirements.lock` and `TrainWebsite/requirements.txt`.

## Where to read more

| File | What it covers |
|---|---|
| [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) | The model, its limits and its training stage |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | The decoder, the bus and the memory layers |
| [`docs/MEMORY.md`](docs/MEMORY.md) | The six stores, the write path and the read path |
| [`docs/TRAINING.md`](docs/TRAINING.md) | A longer training runbook |
| [`docs/GATES.md`](docs/GATES.md) | What is proven and what is not |
| [`TrainWebsite/README.md`](TrainWebsite/README.md) | The console in detail |
| [`TrainWebsite/CONTRACT.md`](TrainWebsite/CONTRACT.md) | Every API route and file format |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | How to send a change |
