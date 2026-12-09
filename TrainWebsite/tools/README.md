# tools/llama.cpp

GGUF export needs a llama.cpp checkout here. It is optional until you press
**Export → GGUF**.

```powershell
git clone --depth 1 https://github.com/ggml-org/llama.cpp tools/llama.cpp
```

That is enough for `convert_hf_to_gguf.py`, which produces a BF16 GGUF.

## Quantisation (optional)

`llama-quantize.exe` comes from a llama.cpp build or a prebuilt Windows release.
Put it anywhere under `tools/llama.cpp` (for example
`tools/llama.cpp/build/bin/Release/llama-quantize.exe`) and the exporter picks it
up. Without it, the exporter keeps the BF16 GGUF and says so in the manifest.

Build from source (requires CMake + Visual Studio C++ tools; this machine does
not currently have CMake on PATH):

```powershell
cd tools/llama.cpp
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j
```

## What the GGUF contains

**Core only.** Bubba is not a llama.cpp architecture. The exporter remaps the
36 dense blocks to Llama tensor names and drops every `model.bus.*` tensor:

- engram, hypernetwork, looped_depth, cross_attention
- concept, diffusion, jepa
- liquid, recurrent
- MoE and LatentMoE, when present

The result loads in llama.cpp, Ollama and LM Studio, but it is not the full
model; the sidecar gates are part of the graph. The merged HF export under
`exports/<run>/merged` is the faithful one.

There is no Python-only way to make llama.cpp run the full Bubba graph. That
requires adding the architecture in C++ (converter + tensor map + graph +
runtime), which is a separate project, not a website button. The exporter
refuses to fake a GGUF.

Verified: the dense core has exactly 326 tensors in Llama layout
(36 layers × 9 + embedding + final norm).
