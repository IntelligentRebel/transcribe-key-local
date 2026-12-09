@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Remove Whisper Key

echo.
echo === Remove Whisper Key (the original app) ===
echo Transcribe Key and your system Python are not touched.
echo.

if not defined LOCALAPPDATA goto :no_profile
if not defined APPDATA goto :no_profile
if not defined USERPROFILE goto :no_profile

set "PYAPP_ROOT=%LOCALAPPDATA%\pyapp"
set "PYAPP_APP=%LOCALAPPDATA%\pyapp\data\whisper-key-local"
set "SETTINGS=%APPDATA%\whisperkey"
set "HUB=%USERPROFILE%\.cache\huggingface\hub"
set "LIST=%TEMP%\whisper-key-removal-%RANDOM%.txt"
set "PYAPP_TARGET="
if exist "%LIST%" del "%LIST%"

for %%P in (whisper-key.exe whisper-key-hideable.exe) do (
    tasklist /fi "imagename eq %%P" /nh 2>nul | find /i "%%P" >nul && taskkill /t /f /im %%P >nul 2>&1
)

if exist "%PYAPP_APP%\" (
    set "PYAPP_TARGET=%PYAPP_APP%"
    call :only_whisper_key_in_pyapp
)
if defined PYAPP_TARGET >> "%LIST%" echo %PYAPP_TARGET%

for /d %%M in ("%HUB%\models--Systran--faster-whisper-*" "%HUB%\models--Systran--faster-distil-whisper-*" "%HUB%\models--mobiuslabsgmbh--faster-whisper-*" "%HUB%\models--distil-whisper--distil-large-v3.5-ct2" "%HUB%\models--csukuangfj--sherpa-onnx-streaming-zipformer-en-20M-2023-02-17") do (
    >> "%LIST%" echo %%~fM
)

if exist "%APPDATA%\transcribekey\user_settings.yaml" (
    if exist "%SETTINGS%\" >> "%LIST%" echo %SETTINGS%
) else (
    if exist "%SETTINGS%\" echo Keeping %SETTINGS% : start Transcribe Key once so it imports these settings, then run this again.
)

for %%F in ("%USERPROFILE%\Downloads\whisper-key*.exe" "%USERPROFILE%\Desktop\whisper-key*.exe" "%USERPROFILE%\OneDrive\Desktop\whisper-key*.exe") do (
    if exist "%%~fF" >> "%LIST%" echo %%~fF
)

if not exist "%LIST%" (
    echo Nothing left to remove.
    goto :end
)

echo These will be deleted:
echo.
powershell -NoProfile -Command "$total = 0; foreach ($p in Get-Content -LiteralPath $env:LIST) { $size = (Get-ChildItem -LiteralPath $p -Recurse -Force -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum; if (-not $size) { $size = (Get-Item -LiteralPath $p -Force).Length }; $total += $size; '   {0,8:N2} GB  {1}' -f ($size / 1GB), $p }; ''; '   Total: {0:N2} GB' -f ($total / 1GB)"
echo.
echo The faster-whisper models are only used by Whisper-based tools. Keep them if another app of yours uses them.
choice /c YN /m "Delete everything listed above"
if errorlevel 2 goto :cancelled
if not errorlevel 1 goto :cancelled

for /f "usebackq delims=" %%T in ("%LIST%") do (
    if exist "%%T\" (rd /s /q "%%T") else (del /f /q "%%T")
)
echo.
echo Whisper Key removed.
goto :end

:only_whisper_key_in_pyapp
set "OTHER_PYAPP="
for /d %%D in ("%PYAPP_ROOT%\data\*") do if /i not "%%~nxD"=="whisper-key-local" set "OTHER_PYAPP=1"
if not defined OTHER_PYAPP set "PYAPP_TARGET=%PYAPP_ROOT%"
exit /b 0

:cancelled
echo Nothing was deleted.
goto :end

:no_profile
echo Your Windows profile folders could not be found. Nothing was deleted.

:end
if exist "%LIST%" del "%LIST%"
echo.
pause
exit /b 0
