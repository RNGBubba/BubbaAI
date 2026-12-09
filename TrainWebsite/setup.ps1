# TrainWebsite setup (Windows, PowerShell)
# Idempotent: safe to run again. Never deletes data or touches exports/.
#
#   .\setup.ps1                 # deps + folders
#   .\setup.ps1 -LlamaCpp       # also clone llama.cpp for GGUF conversion
#   .\setup.ps1 -SkipInstall    # folders/checks only
[CmdletBinding()]
param(
    [switch]$LlamaCpp,
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$Project = Split-Path -Parent $Root
$Requirements = Join-Path $Root "requirements.txt"
$ToolsLlama = Join-Path $Root "tools\llama.cpp"

Write-Host ""
Write-Host "Bubba TrainWebsite setup" -ForegroundColor Cyan
Write-Host "  root:    $Root"
Write-Host "  project: $Project"
Write-Host ""

# --- Python ---------------------------------------------------------------
$Python = Join-Path $Project ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    $Python = "python"
    Write-Warning "No .venv found at $Project\.venv; using 'python' from PATH."
}

& $Python -c "import sys; print('python', sys.version.split()[0])"
if ($LASTEXITCODE -ne 0) {
    throw "Python is not runnable. Install Python 3.10+ or create the project .venv."
}

Write-Host "checking CUDA build of PyTorch..." -ForegroundColor DarkGray
& $Python -c @"
import sys
try:
    import torch
    print('torch', torch.__version__, '| cuda', torch.version.cuda, '| available', torch.cuda.is_available())
    if torch.cuda.is_available():
        print('gpu', torch.cuda.get_device_name(0))
        print('bf16', torch.cuda.is_bf16_supported())
except Exception as exc:
    print('torch check failed:', type(exc).__name__, exc)
    sys.exit(1)
"@

# --- Dependencies ---------------------------------------------------------
if (-not $SkipInstall) {
    if (Test-Path $Requirements) {
        Write-Host "installing requirements..." -ForegroundColor DarkGray
        & $Python -m pip install -r $Requirements
    } else {
        Write-Warning "requirements.txt not found; installing the trainer's known packages."
        & $Python -m pip install bitsandbytes accelerate fastapi uvicorn psutil gguf pyarrow `
            huggingface_hub datasets sentencepiece
    }
}

# --- GGUF converter dependency -------------------------------------------
# llama.cpp's Llama converter probes sentencepiece before falling back to the
# BPE vocabulary. requirements.txt may not list it, so ensure it idempotently.
& $Python -c "import sentencepiece" *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "installing sentencepiece for GGUF conversion..." -ForegroundColor DarkGray
    & $Python -m pip install sentencepiece
}

# --- CUDA gate ------------------------------------------------------------
# PyPI can resolve torch to a CPU-only wheel. This trainer must not start that
# way and then fail on the first 4-bit load, so fail here with the fix.
& $Python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 3)"
if ($LASTEXITCODE -ne 0) {
    throw @"
PyTorch cannot see CUDA. Install the CUDA wheel that matches this driver, e.g.
  $Python -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128
Then re-run .\setup.ps1 -SkipInstall and check the Doctor tab.
"@
}
Write-Host "CUDA PyTorch: ok" -ForegroundColor Green

# --- Folders --------------------------------------------------------------
foreach ($relative in @("runs", "data\datasets", "data\jobs", "exports", "tools", "web")) {
    $path = Join-Path $Root $relative
    if (-not (Test-Path $path)) {
        New-Item -ItemType Directory -Path $path | Out-Null
        Write-Host "created $relative"
    }
}

# --- Optional llama.cpp ---------------------------------------------------
if ($LlamaCpp) {
    $Converter = Join-Path $ToolsLlama "convert_hf_to_gguf.py"
    if (Test-Path $Converter) {
        Write-Host "llama.cpp already present: $ToolsLlama" -ForegroundColor Green
    } elseif (Get-Command git -ErrorAction SilentlyContinue) {
        Write-Host "cloning llama.cpp (shallow) into tools\llama.cpp..." -ForegroundColor DarkGray
        & git clone --depth 1 https://github.com/ggml-org/llama.cpp $ToolsLlama
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "git clone failed. Clone it manually into $ToolsLlama."
        }
    } else {
        Write-Warning "git is not installed. Clone https://github.com/ggml-org/llama.cpp into $ToolsLlama."
    }
} elseif (-not (Test-Path (Join-Path $ToolsLlama "convert_hf_to_gguf.py"))) {
    Write-Host "GGUF conversion is not installed yet. Re-run: .\setup.ps1 -LlamaCpp" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "Next steps" -ForegroundColor Cyan
Write-Host "  1. .\start.ps1"
Write-Host "  2. open http://127.0.0.1:8765"
Write-Host "  3. Doctor tab -> run the 4-bit/CUDA check before a long run"
Write-Host ""
Write-Host "Note: GGUF export is core-only (dense Llama layout)." -ForegroundColor Yellow
Write-Host "      The faithful Bubba graph needs a llama.cpp C++ port; see tools\README.md."
Write-Host ""
