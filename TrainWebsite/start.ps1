# Start the local TrainWebsite server.
#
#   .\start.ps1              # http://127.0.0.1:8765
#   .\start.ps1 -Port 8787
#
# Local-only: binds 127.0.0.1, never 0.0.0.0.
[CmdletBinding()]
param(
    [int]$Port = 8765
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$Project = Split-Path -Parent $Root
$Python = Join-Path $Project ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    $Python = "python"
}

$App = Join-Path $Root "app\main.py"
if (-not (Test-Path $App)) {
    throw "app\main.py is missing. The backend has not been built yet."
}

Set-Location $Root
Write-Host ""
Write-Host "TrainWebsite -> http://127.0.0.1:$Port" -ForegroundColor Cyan
Write-Host "Press Ctrl+C to stop. Training runs keep their own console window." -ForegroundColor DarkGray
Write-Host ""

& $Python -m uvicorn app.main:app --host 127.0.0.1 --port $Port
