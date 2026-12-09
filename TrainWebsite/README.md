# Bubba TrainWebsite

A local-only training console for the two Bubba exports in `../exports`:

- `bubba-1_785b-256k-non-moe` (1,856,541,722 params)
- `bubba-1_785b-256k-with-moe` (1,887,222,817 params)

The with-MoE folder has 11 sidecars. **9 are active.** `liquid` and `recurrent`
are experimental and off by default, because the public run used `fast` mode,
which skips them. Their weights and gates stay in the file. Their parts hold no
trained values.

For the install steps, the model download and a tour of the viewers, read the
root [`README.md`](../README.md). This page covers the console itself.

It trains 4-bit QLoRA adapters on the RTX 3060 with plain PyTorch + Transformers +
bitsandbytes. There is no Unsloth, TRL or PEFT anywhere in the stack. The app never
writes into `../exports`; every artifact stays under `TrainWebsite/`.

> **Both 1.785B base exports are random initialization at seed 0.** The 154M
> development exports are an early checkpoint and are also not trained language
> models. None of them can answer new prompts; a 100-step or 1,000-step adapter
> run proves the pipeline, not language quality. See
> `../TRAINING_RECOMMENDATION.md` before drawing conclusions from loss or text.
>
> Also, **do not serve the base folder and call it your fine-tune.** The normal
> serving command loads only the base; test the merged export instead (see
> [Testing a trained checkpoint](#testing-a-trained-checkpoint)).

## Quick start

```powershell
# once, from <repo-root>
.\TrainWebsite\setup.ps1

# every session
.\TrainWebsite\start.ps1
```

Or double-click `Start-TrainWebsite.cmd` in `<repo-root>`. It checks the
`.venv`, installed packages and CUDA, starts the server and opens the browser.
If the site is already up it just opens it instead of starting a second copy.

Then open <http://127.0.0.1:8765>. The server binds loopback only.

1. **Overview** — live loss, eval, token accuracy, LR, grad norm, GPU telemetry and console; the best held-out eval and its step are shown next to the latest eval.
2. **New run** — pick a model, dataset, context, steps and graph mode. Each model card shows its cumulative training tokens, steps and runs; the open run shows the model total and this run's tokens alongside its held-out eval. The form estimates epochs from the dataset and warns before a memorization run. Untrained base exports are labelled.
3. **Datasets** — search Hugging Face, download a slice or the full dataset.
4. **Runs** — every run and its checkpoints.
5. **Export** — merged bf16 or GGUF; adapters are already saved with each checkpoint.
6. **Doctor** — measures which context lengths actually fit.

Training opens a second, visible Windows console so you can watch it outside the
browser. Closing the browser does not stop a run.

## Measured on this machine (Dec 8, 2026)

Doctor, `fast` graph, RTX 3060 12 GB, bf16, 4-bit base:

| context | s / fwd+bwd | tokens/s | peak VRAM |
| ------: | ----------: | --------: | --------: |
|     512 |               0.65 |     783.4 |   4.27 GB |
|    1024 |               1.09 |     943.5 |   4.46 GB |
|    2048 |               2.06 |     993.4 |   4.85 GB |
|    4096 |               4.25 |     962.7 |   5.63 GB |

These are single-batch forward+backward timings. With the default `grad_accum: 8`,
one optimizer step consumes eight of those batches (32,768 tokens at 4096), so
about 34 s per weight update while throughput stays near 960 tokens/s.

A real 5-step TinyStories run at 512 completed at 807 tokens/s with 4.1 GB
allocated by torch, GPU utilization around 90%, finite loss and three
checkpoints. 4096 is the default because it comfortably fits.

## Train modes: where the CPU bottleneck went

All model math, the loss and the backward pass run on `cuda:0` in every mode. The
old slowness was not CPU math: the liquid and recurrent sidecars loop over tokens
in Python, launching one tiny CUDA kernel at a time, so the CPU could not feed the
GPU fast enough. That serial launch overhead, not the matmuls, was the bottleneck.

`train_mode` controls which graph is executed:

- **`fast` (default)** — disables the liquid and recurrent sidecars and their
  gates. Dense core + MoE routing still train. This is the measured mode above.
- **`full`** — everything enabled. Earlier measurement was about 34 s per 512-token
  step, which is why it is not the default.
- **`core`** — dense core only; no MoE routing either.

The trainer records `train_mode` and `disabled_sidecars` in `adapter.json`, and the
merged exporter closes the same gates (`gate: "closed"`, zero gate state) so the
exported model matches what was trained.

## Datasets

Datasets stream from Hugging Face into `data/datasets/<id>/shards/*.parquet`.
Text, chat, question/instruction + answer, and article/document + summary
layouts are detected automatically; chat data is rendered with the model's
template. The Text field and Format controls override detection for a dataset
with an unusual schema, and Preview uses the same two controls as Download.
Blank or unusable rows are skipped instead of failing the job, and the count is
recorded in the manifest as `skipped_rows` (TinyStories train has 230 blank
rows). Shards hold 5,000 usable rows. Downloads are on demand, and **Download
all** fetches the full recommended set (~347 GB, including C4 at ~305 GB). Check
free disk before using it.

A 200-row TinyStories slice is a plumbing fixture, not a training set. At
`seq_len=4096`, batch 1 and gradient accumulation 8, **1,000 steps consume
32.77M token positions**. A 200-row file has about 39.7k tokens total and 32.9k
in its training split, so those 1,000 steps are roughly **995 epochs**: train
loss falls while held-out loss rises. The New Run form shows this estimate and
asks before starting a run above ~10 passes. The local TinyStories train
download is the full split (2,119,489 usable rows; 230 blank rows skipped), so it
is suitable for a meaningful run. The trainer still carves eval from the start
of the downloaded split; downloading a validation split does not automatically
feed that eval.

Transient streaming failures are retried up to twice from the last consumed
source row, so completed shards are kept. Running downloads have a Stop button;
cancelling removes the staged copy, and a re-download streams into a hidden
sibling and replaces the old dataset only after a complete manifest. A failed or
cancelled replacement therefore keeps the previous dataset intact.

## Exports

- **Merged bf16** — LoRA deltas folded into the base weights; loads as a normal
  Transformers checkpoint. Verified at 3.5 GB.
- **Adapters on disk** — every checkpoint already contains `adapter.safetensors` +
  `adapter.json`; the Export tab merges or converts those files.
- **GGUF** — verified: a valid `llama`-architecture file, 326 tensors, 3.33 GiB.

### Testing a trained checkpoint

An adapter checkpoint is not a complete model. Merge it first, then point the
serving CLI at the merged folder explicitly:

```powershell
# after Export -> Merged HF finishes
python -m bubba.serving --model TrainWebsite/exports/<run_id>/merged --port 8000
```

The **1.785B** base folders in `../exports` are random initialization; the 154M
development exports are an early checkpoint and are not trained models either.
Serving either directly will produce token salad and is not a test of your adapter.
The serving CLI now prints an untrained warning at startup and reports
`"untrained": true` in its startup JSON for these folders.

### Export verification

Every load checks the export before it runs any of its code. The console reads
`manifest.json` and compares the sha256 of `model.safetensors` with the recorded
hash.

- **A mismatch is always refused.** A changed or replaced weight file never
  loads, whatever the flags say.
- **A folder with no recorded hash is refused by default.** This is the case for
  the two 154M development exports, which were written before the manifest
  existed.
- `TRAINWEBSITE_ALLOW_UNVERIFIED=1` allows a folder that has **no** recorded
  hash. Use it only for an export you produced yourself. The trainer logs
  `UNVERIFIED export` when it does.

The two 154M development exports need that flag until they are re-exported with
a `manifest.json`. The two 1.785B folders carry a manifest and load without it.

For the 200-row smoke, the best held-out checkpoint was `step_000300` (eval 6.8635). `step_001000` kept driving training loss down to 1.56, but its eval was **7.4397**, 0.576 above the best. It was not the worst eval overall (step 50 was 8.115), but it is clearly not the checkpoint to serve. The dashboard now shows both the latest and best eval, so compare checkpoints instead of assuming the final step is best.

### GGUF limitation (important)

The GGUF is **core-only**. Stock llama.cpp cannot represent Bubba's liquid and
recurrent sidecars, the gated bus, or the MoE routing, so those parts are closed
and omitted. The exporter labels this in `export.json`; it is not a faithful
export of the full custom architecture. A faithful GGUF requires implementing a
new architecture in llama.cpp C++ (model loader, graph, sidecars, MoE), which is a
separate, much larger project. Do not present the current file as a full custom
architecture.

Quantized GGUF (`q4_k_m`, `q5_k_m`, `q8_0`) additionally requires a built
`llama-quantize` binary in `tools/llama.cpp`; without it the exporter writes a
BF16 file and records the requested quant as a fallback. BF16 conversion uses the
Python converter and needs no C++ build.

`setup.ps1` now refuses to finish if PyTorch cannot see CUDA, so a fresh install
cannot silently fall back to CPU.

## Disk layout

```
TrainWebsite/
  app/            FastAPI backend (API + static UI)
  web/            dashboard (vanilla JS/CSS)
  trainer/        model loading, LoRA, data, loop, doctor, export
  common/         code shared by app/ and trainer/ (the eval split rule)
  data/datasets/  downloaded parquet shards
  data/jobs/      dataset download job state
  runs/           config, metrics.jsonl, train.log, checkpoints
  exports/        merged / gguf outputs per run
  logs/           server logs (never inside the source tree)
  doctor.json     latest feasibility report
  CONTRACT.md     API and on-disk contract
```

`data/`, `runs/`, `exports/`, `logs/` and `doctor.json` are runtime state, not
source. `TrainWebsite/.gitignore` excludes them, and the data volume can live on
another disk: point the launcher at it instead of moving files by hand.

## API

`CONTRACT.md` is the binding reference. All mutations require the
`X-TrainWebsite: 1` header; cross-origin mutations are rejected. The UI is served
from `/`, the API under `/api`.

## Troubleshooting

- **Port 8765 already in use** — an older server is still running. Find its PID
  with `netstat -ano | grep :8765`, confirm it is this app, then stop that PID.
- **CUDA out of memory** — lower context or batch size, or choose `core`; check
  the Doctor tab for measured peaks.
- **A run looks stuck** — read `runs/<id>/train.log` and the separate console
  window. The Stop button writes a `STOP` file the trainer checks every step.
- Never point the app at a different `exports` directory; it is read-only by
  design.
