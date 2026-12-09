@echo off
setlocal EnableExtensions
title Transcribe Key - installer

set "APP_DIR=%LOCALAPPDATA%\TranscribeKey"
set "VENV=%APP_DIR%\venv"
set "PY=%VENV%\Scripts\python.exe"
set "SOURCE=https://github.com/IntelligentRebel/transcribe-key-local/archive/refs/heads/master.zip"
if exist "%~dp0pyproject.toml" set "SOURCE=%~dp0."
set "MODEL=CohereLabs/cohere-transcribe-2.0"

echo.
echo === Transcribe Key installer ===
echo Install folder: %APP_DIR%
echo Source: %SOURCE%
echo.

if exist "%PY%" goto :venv_ready

where py >nul 2>&1
if errorlevel 1 (
    echo The Python launcher "py" was not found.
    echo Install Python 3.12 or 3.13 from https://www.python.org/downloads/ then run this file again.
    goto :fail
)

set "BASE_PY="
for %%V in (3.13 3.12 3.14 3.11) do (
    if not defined BASE_PY (
        py -%%V -c "import sys" >nul 2>&1 && set "BASE_PY=%%V"
    )
)
if not defined BASE_PY (
    echo Python 3.11 or newer is required. Install Python 3.13 from https://www.python.org/downloads/
    goto :fail
)

echo [1/5] Creating Python %BASE_PY% environment...
if not exist "%APP_DIR%" mkdir "%APP_DIR%"
py -%BASE_PY% -m venv "%VENV%"
if errorlevel 1 goto :fail

:venv_ready
"%PY%" -m pip install --quiet --upgrade pip
if errorlevel 1 goto :fail

set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
set "HAS_NVIDIA=0"
nvidia-smi -L >nul 2>&1
if not errorlevel 1 (
    set "TORCH_INDEX=https://download.pytorch.org/whl/cu132"
    set "HAS_NVIDIA=1"
)

echo [2/5] Installing PyTorch from %TORCH_INDEX% (about 3 GB with CUDA, be patient)...
"%PY%" -m pip install --upgrade torch --index-url %TORCH_INDEX%
if errorlevel 1 goto :fail

echo [3/5] Installing Transcribe Key...
"%PY%" -m pip install --upgrade "%SOURCE%"
if errorlevel 1 goto :fail
"%PY%" -m pip install --quiet --force-reinstall --no-deps "%SOURCE%"
if errorlevel 1 goto :fail

echo [4/5] Checking GPU support...
"%PY%" -c "import torch; ok = torch.cuda.is_available(); print('   GPU:', torch.cuda.get_device_name(0) if ok else 'none, Transcribe Key will run on CPU'); raise SystemExit(0 if ok else 3)"
if errorlevel 3 if "%HAS_NVIDIA%"=="1" (
    echo    An NVIDIA GPU is present but PyTorch cannot use it.
    echo    Update the NVIDIA driver to the latest version, then run this installer again.
)

echo [5/5] Downloading the Cohere Transcribe 2.0 model (about 4.3 GB, skipped if already downloaded)...
"%PY%" -c "from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq; AutoProcessor.from_pretrained('%MODEL%'); AutoModelForSpeechSeq2Seq.from_pretrained('%MODEL%', dtype='bfloat16'); print('   Model ready')"
if errorlevel 1 (
    echo    Model download failed. It will be retried when Transcribe Key starts.
)

set "EXE=%VENV%\Scripts\transcribe-key.exe"
set "ICON=%VENV%\Lib\site-packages\whisper_key\platform\windows\assets\whisperkey-icon.ico"
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$shell = New-Object -ComObject WScript.Shell;" ^
  "foreach ($dir in @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))) {" ^
  "  $link = $shell.CreateShortcut((Join-Path $dir 'Transcribe Key.lnk'));" ^
  "  $link.TargetPath = $env:EXE; $link.WorkingDirectory = $env:APP_DIR;" ^
  "  if (Test-Path $env:ICON) { $link.IconLocation = $env:ICON };" ^
  "  $link.Save() }"

echo.
echo Done. Start "Transcribe Key" from the desktop or the Start menu.
echo To update later, run this installer again. To uninstall, delete %APP_DIR% and the two shortcuts.
echo.
pause
exit /b 0

:fail
echo.
echo Installation failed. Scroll up for the error.
pause
exit /b 1
