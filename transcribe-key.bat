@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Transcribe Key - installer

set "SOURCE=https://github.com/IntelligentRebel/transcribe-key-local/archive/refs/heads/master.zip"
set "LOCAL_SOURCE="
if exist "%~dp0pyproject.toml" set "LOCAL_SOURCE=%~dp0."
set "MODEL=CohereLabs/cohere-transcribe-2.0"
set "SETTINGS_DIR=%APPDATA%\transcribekey"
set "LOCATION_FILE=%SETTINGS_DIR%\install-location.txt"
set "OLD_DEFAULT="
if defined LOCALAPPDATA set "OLD_DEFAULT=%LOCALAPPDATA%\TranscribeKey"
set "NEEDED_GB=12"
set "ORIG_TEMP=%TEMP%"
set "ORIG_TMP=%TMP%"

echo.
echo === Transcribe Key installer ===
echo.

set "DEFAULT_DIR="
if exist "%LOCATION_FILE%" set /p DEFAULT_DIR=<"%LOCATION_FILE%"
if defined DEFAULT_DIR goto :ask_folder
set "BEST_DRIVE="
for /f "usebackq delims=" %%D in (`powershell -NoProfile -Command "(Get-CimInstance Win32_LogicalDisk -Filter 'DriveType=3' | Sort-Object FreeSpace -Descending | Select-Object -First 1).DeviceID"`) do set "BEST_DRIVE=%%D"
set "DEFAULT_DIR=C:\TranscribeKey"
if defined OLD_DEFAULT set "DEFAULT_DIR=%OLD_DEFAULT%"
if defined BEST_DRIVE set "DEFAULT_DIR=%BEST_DRIVE%\TranscribeKey"

:ask_folder
echo Everything goes in one folder: Python environment, PyTorch, models and temporary downloads.
echo Plan about %NEEDED_GB% GB free on that drive. Nothing large is written to C: unless you choose C:.
echo Press Enter to accept the suggestion (the drive with the most free space), or type another folder.
echo.
set "APP_DIR="
set /p "APP_DIR=Install folder [%DEFAULT_DIR%]: "
if not defined APP_DIR set "APP_DIR=%DEFAULT_DIR%"
set "APP_DIR=%APP_DIR:"=%"
set "CANON="
for /f "usebackq delims=" %%P in (`powershell -NoProfile -Command "$raw = $env:APP_DIR; if ($raw -notmatch '^[A-Za-z]:\\') { exit 1 }; $full = [IO.Path]::GetFullPath($raw).TrimEnd('\'); if ($full -match '^[A-Za-z]:\\[\w .\-\\]+$') { $full } else { exit 1 }"`) do set "CANON=%%P"
if not defined CANON goto :bad_folder
set "APP_DIR=%CANON%"
if not exist "%APP_DIR:~0,2%\" goto :bad_drive

set "FREE_GB="
for /f "usebackq delims=" %%F in (`powershell -NoProfile -Command "[math]::Floor((Get-PSDrive -Name $env:APP_DIR.Substring(0,1)).Free / 1GB)"`) do set "FREE_GB=%%F"
if not defined FREE_GB goto :create_folder
if %FREE_GB% GEQ %NEEDED_GB% goto :create_folder
echo Only %FREE_GB% GB free on %APP_DIR:~0,2%, about %NEEDED_GB% GB are needed.
choice /c YN /m "Install there anyway"
if errorlevel 2 goto :ask_again
if not errorlevel 1 goto :ask_again
goto :create_folder

:bad_folder
echo Please type a full folder path such as E:\TranscribeKey (letters, digits, spaces, dots, dashes and underscores only, not a drive root).
echo.
goto :ask_folder

:bad_drive
echo Drive %APP_DIR:~0,2% does not exist.
echo.
goto :ask_folder

:ask_again
echo.
goto :ask_folder

:create_folder
if not exist "%APP_DIR%" mkdir "%APP_DIR%"
if not exist "%APP_DIR%\" (
    echo Cannot create %APP_DIR%
    echo.
    goto :ask_folder
)
if not exist "%SETTINGS_DIR%" mkdir "%SETTINGS_DIR%"
> "%LOCATION_FILE%" echo %APP_DIR%

set "VENV=%APP_DIR%\venv"
set "PY=%VENV%\Scripts\python.exe"
set "WORK_TMP=%APP_DIR%\.install-tmp"
set "HF_HOME=%APP_DIR%\models"
set "HF_HUB_CACHE=%APP_DIR%\models\hub"
set "PIP_NO_CACHE_DIR=1"
set "USE_HUB_KERNELS=NO"
if not exist "%HF_HOME%" mkdir "%HF_HOME%"
if exist "%WORK_TMP%" rd /s /q "%WORK_TMP%"
mkdir "%WORK_TMP%"
set "TEMP=%WORK_TMP%"
set "TMP=%WORK_TMP%"

echo.
echo Install folder: %APP_DIR%
echo.

call :close_running_app
if errorlevel 1 goto :fail
if exist "%APP_DIR%\tmp\" if exist "%VENV%\Scripts\transcribe-key.exe" rd /s /q "%APP_DIR%\tmp"
call :offer_old_cleanup
call :offer_crash_dump_cleanup

set "PACKAGE=%LOCAL_SOURCE%"
if defined LOCAL_SOURCE goto :source_ready
set "PACKAGE=%WORK_TMP%\transcribe-key-local.zip"
echo Downloading Transcribe Key from %SOURCE%
powershell -NoProfile -Command "$ProgressPreference = 'SilentlyContinue'; Invoke-WebRequest -UseBasicParsing -Uri $env:SOURCE -OutFile $env:PACKAGE; '   SHA-256: ' + (Get-FileHash -Algorithm SHA256 $env:PACKAGE).Hash"
if errorlevel 1 goto :fail
:source_ready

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

echo [2/5] Installing PyTorch from %TORCH_INDEX% (about 3 GB with CUDA the first time, skipped on updates)...
"%PY%" -m pip install torch --index-url %TORCH_INDEX%
if errorlevel 1 goto :fail

echo [3/5] Installing Transcribe Key...
"%PY%" -m pip install --upgrade "%PACKAGE%"
if errorlevel 1 goto :fail
"%PY%" -m pip install --quiet --force-reinstall --no-deps "%PACKAGE%"
if errorlevel 1 goto :fail

echo [4/5] Checking GPU support...
"%PY%" -c "import torch; ok = torch.cuda.is_available(); print('   GPU:', torch.cuda.get_device_name(0) if ok else 'none found. Transcribe Key needs an NVIDIA GPU with CUDA, or transcription.device set to cpu in its settings'); raise SystemExit(0 if ok else 3)"
if errorlevel 3 if "%HAS_NVIDIA%"=="1" (
    echo    An NVIDIA GPU is present but PyTorch cannot use it.
    echo    Update the NVIDIA driver to the latest version, then run this installer again.
)

echo [5/5] Checking the Cohere Transcribe 2.0 model in %HF_HOME%...
"%PY%" -c "import sys; from whisper_key.model_registry import ModelRegistry; sys.exit(0 if ModelRegistry({'model': {'source': '%MODEL%'}}).is_model_cached('model') else 1)"
if errorlevel 1 goto :download_model
echo    Model already downloaded.
goto :model_checked

:download_model
echo    Downloading the model (about 4.3 GB)...
"%PY%" -c "from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq; AutoProcessor.from_pretrained('%MODEL%', trust_remote_code=False); AutoModelForSpeechSeq2Seq.from_pretrained('%MODEL%', dtype='bfloat16', use_safetensors=True, use_kernels=False, trust_remote_code=False); print('   Model ready')"
if errorlevel 1 echo    Model download failed. It will be retried when Transcribe Key starts.

:model_checked

set "TEMP=%ORIG_TEMP%"
set "TMP=%ORIG_TMP%"
rd /s /q "%WORK_TMP%" >nul 2>&1

set "EXE=%VENV%\Scripts\transcribe-key.exe"
set "ICON=%VENV%\Lib\site-packages\whisper_key\platform\windows\assets\whisperkey-icon.ico"
powershell -NoProfile -Command ^
  "$shell = New-Object -ComObject WScript.Shell;" ^
  "foreach ($dir in @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))) {" ^
  "  $link = $shell.CreateShortcut((Join-Path $dir 'Transcribe Key.lnk'));" ^
  "  $link.TargetPath = $env:EXE; $link.WorkingDirectory = $env:APP_DIR;" ^
  "  if (Test-Path $env:ICON) { $link.IconLocation = $env:ICON };" ^
  "  $link.Save() }"
if errorlevel 1 echo    Could not create the shortcuts. Start "%EXE%" directly.

echo.
echo Done. Start "Transcribe Key" from the desktop or the Start menu.
echo To update later, run this installer again. To uninstall, delete %APP_DIR% and the two shortcuts.
echo.
pause
exit /b 0

:close_running_app
tasklist /fi "imagename eq transcribe-key.exe" /nh 2>nul | find /i "transcribe-key.exe" >nul
if errorlevel 1 exit /b 0
echo Transcribe Key is running. It must be closed to be updated.
choice /c YN /m "Close it now"
if errorlevel 2 exit /b 1
if not errorlevel 1 exit /b 1
taskkill /t /f /im transcribe-key.exe >nul 2>&1
timeout /t 2 /nobreak >nul
tasklist /fi "imagename eq transcribe-key.exe" /nh 2>nul | find /i "transcribe-key.exe" >nul
if errorlevel 1 exit /b 0
echo Could not close Transcribe Key. Quit it from its tray icon, then run this installer again.
exit /b 1

:offer_old_cleanup
set "OLD_DIR_TARGET="
set "OLD_MAIN="
set "OLD_NANO="
if defined OLD_DEFAULT if exist "%OLD_DEFAULT%\" set "OLD_DIR_TARGET=%OLD_DEFAULT%"
if defined USERPROFILE if exist "%USERPROFILE%\.cache\huggingface\hub\models--CohereLabs--cohere-transcribe-2.0\" set "OLD_MAIN=%USERPROFILE%\.cache\huggingface\hub\models--CohereLabs--cohere-transcribe-2.0"
if defined USERPROFILE if exist "%USERPROFILE%\.cache\huggingface\hub\models--CohereLabs--cohere-transcribe-2.0-nano\" set "OLD_NANO=%USERPROFILE%\.cache\huggingface\hub\models--CohereLabs--cohere-transcribe-2.0-nano"
call :keep_if_separate OLD_DIR_TARGET
call :keep_if_separate OLD_MAIN
call :keep_if_separate OLD_NANO
if not defined OLD_DIR_TARGET if not defined OLD_MAIN if not defined OLD_NANO exit /b 0
echo Files from an earlier Transcribe Key install were found:
if defined OLD_DIR_TARGET echo    %OLD_DIR_TARGET%
if defined OLD_MAIN echo    %OLD_MAIN%
if defined OLD_NANO echo    %OLD_NANO%
echo Your other Hugging Face models are not touched.
choice /c YN /m "Delete these folders to free space"
if errorlevel 2 exit /b 0
if not errorlevel 1 exit /b 0
if defined OLD_DIR_TARGET rd /s /q "%OLD_DIR_TARGET%"
if defined OLD_MAIN rd /s /q "%OLD_MAIN%"
if defined OLD_NANO rd /s /q "%OLD_NANO%"
echo    Deleted.
echo.
exit /b 0

:offer_crash_dump_cleanup
if not defined LOCALAPPDATA exit /b 0
if not exist "%SETTINGS_DIR%\crash.log" exit /b 0
set "FIND_DUMPS=Select-String -LiteralPath (Join-Path $env:SETTINGS_DIR 'crash.log') -Pattern 'Windows crash dump (python[\w.()-]*\.dmp) ' | ForEach-Object { $_.Matches[0].Groups[1].Value } | Sort-Object -Unique | ForEach-Object { Join-Path $env:LOCALAPPDATA (Join-Path 'CrashDumps' $_) } | Where-Object { Test-Path -LiteralPath $_ } | Get-Item"
set "DUMP_SUMMARY="
for /f "usebackq delims=" %%S in (`powershell -NoProfile -Command "$dumps = @(Invoke-Expression $env:FIND_DUMPS); if ($dumps.Count) { '{0} file(s), {1:N1} GB' -f $dumps.Count, (($dumps | Measure-Object Length -Sum).Sum / 1GB) }"`) do set "DUMP_SUMMARY=%%S"
if not defined DUMP_SUMMARY exit /b 0
echo Windows kept memory dumps of earlier Transcribe Key crashes in %LOCALAPPDATA%\CrashDumps: %DUMP_SUMMARY%
echo They are already summarized in crash.log. Dumps of other programs are not touched.
choice /c YN /m "Delete these dumps to free space"
if errorlevel 2 exit /b 0
if not errorlevel 1 exit /b 0
powershell -NoProfile -Command "Invoke-Expression $env:FIND_DUMPS | Remove-Item -Force"
if not errorlevel 1 echo    Deleted.
echo.
exit /b 0

:keep_if_separate
if not defined %1 exit /b 0
set "CHECK_TARGET_NAME=%1"
set "OVERLAP=1"
for /f "usebackq delims=" %%R in (`powershell -NoProfile -Command "$t = [Environment]::GetEnvironmentVariable($env:CHECK_TARGET_NAME); $a = [IO.Path]::GetFullPath($env:APP_DIR).TrimEnd('\') + '\'; $o = [IO.Path]::GetFullPath($t).TrimEnd('\') + '\'; $c = [StringComparison]::OrdinalIgnoreCase; if ($a.StartsWith($o, $c) -or $o.StartsWith($a, $c)) { 1 } else { 0 }"`) do set "OVERLAP=%%R"
if not "%OVERLAP%"=="0" set "%1="
exit /b 0

:fail
set "TEMP=%ORIG_TEMP%"
set "TMP=%ORIG_TMP%"
echo.
echo Installation failed. Scroll up for the error.
pause
exit /b 1
