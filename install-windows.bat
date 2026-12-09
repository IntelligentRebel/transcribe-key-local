@echo off
setlocal EnableExtensions
title Transcribe Key - installer

set "SOURCE=https://github.com/IntelligentRebel/transcribe-key-local/archive/refs/heads/master.zip"
if exist "%~dp0pyproject.toml" set "SOURCE=%~dp0."
set "MODEL=CohereLabs/cohere-transcribe-2.0"
set "SETTINGS_DIR=%APPDATA%\transcribekey"
set "LOCATION_FILE=%SETTINGS_DIR%\install-location.txt"
set "OLD_DEFAULT=%LOCALAPPDATA%\TranscribeKey"
set "NEEDED_GB=12"

echo.
echo === Transcribe Key installer ===
echo.

set "DEFAULT_DIR="
if exist "%LOCATION_FILE%" set /p DEFAULT_DIR=<"%LOCATION_FILE%"
if defined DEFAULT_DIR goto :ask_folder
set "BEST_DRIVE="
for /f "usebackq delims=" %%D in (`powershell -NoProfile -Command "(Get-CimInstance Win32_LogicalDisk -Filter 'DriveType=3' | Sort-Object FreeSpace -Descending | Select-Object -First 1).DeviceID"`) do set "BEST_DRIVE=%%D"
if defined BEST_DRIVE (set "DEFAULT_DIR=%BEST_DRIVE%\TranscribeKey") else (set "DEFAULT_DIR=%OLD_DEFAULT%")

:ask_folder
echo Everything goes in one folder: Python environment, PyTorch, models and temporary downloads.
echo Plan about %NEEDED_GB% GB free on that drive. Nothing large is written to C: unless you choose C:.
echo Press Enter to accept the suggestion (the drive with the most free space), or type another folder.
echo.
set "APP_DIR="
set /p "APP_DIR=Install folder [%DEFAULT_DIR%]: "
if not defined APP_DIR set "APP_DIR=%DEFAULT_DIR%"
set "APP_DIR=%APP_DIR:"=%"
if "%APP_DIR:~-1%"=="\" set "APP_DIR=%APP_DIR:~0,-1%"
if not "%APP_DIR:~1,1%"==":" (
    echo Please type a full path such as E:\TranscribeKey
    echo.
    goto :ask_folder
)
if not exist "%APP_DIR:~0,2%\" (
    echo Drive %APP_DIR:~0,2% does not exist.
    echo.
    goto :ask_folder
)

set "FREE_GB="
for /f "usebackq delims=" %%F in (`powershell -NoProfile -Command "[math]::Floor((Get-PSDrive -Name '%APP_DIR:~0,1%').Free / 1GB)"`) do set "FREE_GB=%%F"
if not defined FREE_GB goto :create_folder
if %FREE_GB% GEQ %NEEDED_GB% goto :create_folder
echo Only %FREE_GB% GB free on %APP_DIR:~0,2%, about %NEEDED_GB% GB are needed.
choice /c YN /m "Install there anyway"
if errorlevel 2 (
    echo.
    goto :ask_folder
)

:create_folder
if not exist "%APP_DIR%" mkdir "%APP_DIR%"
if not exist "%APP_DIR%" (
    echo Cannot create %APP_DIR%
    echo.
    goto :ask_folder
)
if not exist "%SETTINGS_DIR%" mkdir "%SETTINGS_DIR%"
> "%LOCATION_FILE%" echo %APP_DIR%

set "VENV=%APP_DIR%\venv"
set "PY=%VENV%\Scripts\python.exe"
set "HF_HOME=%APP_DIR%\models"
set "HF_HUB_CACHE=%APP_DIR%\models\hub"
set "TEMP=%APP_DIR%\tmp"
set "TMP=%APP_DIR%\tmp"
set "PIP_NO_CACHE_DIR=1"
if not exist "%HF_HOME%" mkdir "%HF_HOME%"
if not exist "%TEMP%" mkdir "%TEMP%"

echo.
echo Install folder: %APP_DIR%
echo Source: %SOURCE%
echo.

call :offer_old_cleanup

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

echo [5/5] Downloading the Cohere Transcribe 2.0 model into %HF_HOME% (about 4.3 GB, skipped if already there)...
"%PY%" -c "from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq; AutoProcessor.from_pretrained('%MODEL%'); AutoModelForSpeechSeq2Seq.from_pretrained('%MODEL%', dtype='bfloat16'); print('   Model ready')"
if errorlevel 1 (
    echo    Model download failed. It will be retried when Transcribe Key starts.
)

rd /s /q "%APP_DIR%\tmp" >nul 2>&1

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

:offer_old_cleanup
set "OLD_HUB=%USERPROFILE%\.cache\huggingface\hub"
set "OLD_MAIN=%OLD_HUB%\models--CohereLabs--cohere-transcribe-2.0"
set "OLD_NANO=%OLD_HUB%\models--CohereLabs--cohere-transcribe-2.0-nano"
set "HAS_OLD_DIR=0"
if /i not "%APP_DIR%"=="%OLD_DEFAULT%" if exist "%OLD_DEFAULT%" set "HAS_OLD_DIR=1"
set "HAS_OLD=%HAS_OLD_DIR%"
if exist "%OLD_MAIN%" set "HAS_OLD=1"
if exist "%OLD_NANO%" set "HAS_OLD=1"
if "%HAS_OLD%"=="0" exit /b 0
echo Files from an earlier Transcribe Key install were found on C:
if "%HAS_OLD_DIR%"=="1" echo    %OLD_DEFAULT%
if exist "%OLD_MAIN%" echo    %OLD_MAIN%
if exist "%OLD_NANO%" echo    %OLD_NANO%
echo Your other Hugging Face models are not touched.
choice /c YN /m "Delete these folders to free space on C:"
if errorlevel 2 exit /b 0
if "%HAS_OLD_DIR%"=="1" rd /s /q "%OLD_DEFAULT%"
if exist "%OLD_MAIN%" rd /s /q "%OLD_MAIN%"
if exist "%OLD_NANO%" rd /s /q "%OLD_NANO%"
echo    Deleted.
echo.
exit /b 0

:fail
echo.
echo Installation failed. Scroll up for the error.
pause
exit /b 1
