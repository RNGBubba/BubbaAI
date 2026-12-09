@echo off
setlocal EnableExtensions
title Bubba TrainWebsite
cd /d "%~dp0"

set "ROOT=%~dp0"
set "APP=%ROOT%TrainWebsite"
set "PY=%ROOT%.venv\Scripts\python.exe"
set "URL=http://127.0.0.1:8765"

echo.
echo  Bubba TrainWebsite
echo  ==================
echo.

if not exist "%APP%\app\main.py" goto :no_app

rem If the site is already up, do not start a second copy.
call :health
if not errorlevel 1 goto :already_running

if exist "%PY%" goto :check_deps
echo [setup] No .venv found. Creating one...
where py >nul 2>nul
if not errorlevel 1 (
  py -3 -m venv "%ROOT%.venv"
) else (
  where python >nul 2>nul
  if errorlevel 1 goto :no_python
  python -m venv "%ROOT%.venv"
)
if errorlevel 1 goto :no_python

:check_deps
"%PY%" -c "import importlib.util, sys; mods = 'fastapi uvicorn torch transformers bitsandbytes accelerate pyarrow datasets psutil gguf safetensors sentencepiece'.split(); sys.exit(1 if any(importlib.util.find_spec(m) is None for m in mods) else 0)" >nul 2>nul
if errorlevel 1 (
  echo [setup] Installing required packages. The first run can take several minutes...
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%APP%\setup.ps1"
  if errorlevel 1 goto :setup_failed
  "%PY%" -c "import fastapi, uvicorn, torch, transformers, bitsandbytes, accelerate, pyarrow, datasets, psutil, gguf, safetensors, sentencepiece" >nul 2>nul
  if errorlevel 1 goto :setup_failed
)

"%PY%" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 3)" >nul 2>nul
if errorlevel 1 (
  echo [check] PyTorch cannot see CUDA. Showing the setup diagnosis...
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%APP%\setup.ps1" -SkipInstall
  if errorlevel 1 goto :cuda_failed
)

echo [ready] Starting at %URL%
echo         Close this window to stop the website.
echo         Training runs open their own console window.
echo.
call :open_when_ready

pushd "%APP%"
set "PYTHONUNBUFFERED=1"
"%PY%" -m uvicorn app.main:app --host 127.0.0.1 --port 8765
set "CODE=%ERRORLEVEL%"
popd

echo.
if not "%CODE%"=="0" (
  echo [error] Server exited with code %CODE%.
  echo         If it says the port is in use, close the other server and retry.
) else (
  echo Server stopped.
)
if /i "%TRAINWEBSITE_NO_PAUSE%"=="1" exit /b %CODE%
pause
exit /b %CODE%

:already_running
echo [ready] The website is already running at %URL%
call :open_now
if /i "%TRAINWEBSITE_NO_PAUSE%"=="1" exit /b 0
timeout /t 2 >nul
exit /b 0

:open_now
if /i "%TRAINWEBSITE_NO_BROWSER%"=="1" exit /b 0
start "" "%URL%"
exit /b 0

:open_when_ready
if /i "%TRAINWEBSITE_NO_BROWSER%"=="1" exit /b 0
start "" /min powershell.exe -NoProfile -WindowStyle Hidden -Command "for ($i=0; $i -lt 120; $i++) { try { $h = Invoke-RestMethod -Uri '%URL%/api/health' -TimeoutSec 1; if ($h.ok -eq $true) { Start-Process '%URL%'; break } } catch {}; Start-Sleep -Milliseconds 500 }"
exit /b 0

:health
powershell.exe -NoProfile -Command "try { $h = Invoke-RestMethod -Uri '%URL%/api/health' -TimeoutSec 2; if ($h.ok -eq $true) { exit 0 } } catch {}; exit 1" >nul 2>nul
exit /b %errorlevel%

:no_app
echo [error] TrainWebsite\app\main.py was not found.
echo         Put this .cmd in the BubbaAI folder next to TrainWebsite.
goto :fail

:no_python
echo [error] Python 3.10+ was not found.
echo         Install Python from https://www.python.org/downloads/windows/
echo         tick "Add python.exe to PATH", then run this file again.
goto :fail

:setup_failed
echo [error] Package setup failed. Read the messages above.
goto :fail

:cuda_failed
echo [error] CUDA PyTorch is not available.
echo         Install the CUDA wheel shown above, then run this file again.
goto :fail

:fail
echo.
if /i "%TRAINWEBSITE_NO_PAUSE%"=="1" exit /b 1
pause
exit /b 1
