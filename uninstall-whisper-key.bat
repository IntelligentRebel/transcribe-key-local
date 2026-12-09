@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Remove Whisper Key
set "SELF=%~f0"
powershell -NoProfile -Command "$parts = (Get-Content -LiteralPath $env:SELF -Raw) -split '(?m)^#\s*POWERSHELL-BELOW\s*$', 2; Invoke-Expression $parts[1]"
echo.
pause
exit /b 0

# POWERSHELL-BELOW
Write-Host ''
Write-Host '=== Remove Whisper Key (the original app) ==='
Write-Host 'Transcribe Key and your system Python are not touched.'
Write-Host ''

$localAppData = [Environment]::GetFolderPath('LocalApplicationData')
$roamingAppData = [Environment]::GetFolderPath('ApplicationData')
$userHome = [Environment]::GetFolderPath('UserProfile')
if (-not $localAppData -or -not $roamingAppData -or -not $userHome) {
    Write-Host 'Your Windows profile folders could not be found. Nothing was deleted.'
    return
}

foreach ($processName in 'whisper-key', 'whisper-key-hideable') {
    Get-Process -Name $processName -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Milliseconds 800

$targets = New-Object System.Collections.Generic.List[string]

$pyappData = Join-Path $localAppData 'pyapp\data'
$pyappApp = Join-Path $pyappData 'whisper-key-local'
if (Test-Path -LiteralPath $pyappApp -PathType Container) {
    $targets.Add($pyappApp)
    $pyappCache = Join-Path $localAppData 'pyapp\cache'
    try {
        $otherApps = @(Get-ChildItem -LiteralPath $pyappData -Force -ErrorAction Stop | Where-Object { $_.Name -ne 'whisper-key-local' })
        if ($otherApps.Count -eq 0 -and (Test-Path -LiteralPath $pyappCache -PathType Container)) {
            $targets.Add($pyappCache)
        }
    } catch { }
}

$hub = Join-Path $userHome '.cache\huggingface\hub'
if (Test-Path -LiteralPath $hub -PathType Container) {
    foreach ($pattern in 'models--Systran--faster-whisper-*', 'models--Systran--faster-distil-whisper-*', 'models--mobiuslabsgmbh--faster-whisper-*', 'models--distil-whisper--distil-large-v3.5-ct2') {
        Get-ChildItem -LiteralPath $hub -Directory -Force -Filter $pattern | ForEach-Object { $targets.Add($_.FullName) }
    }
}

$settings = Join-Path $roamingAppData 'whisperkey'
if (Test-Path -LiteralPath $settings -PathType Container) {
    if (Test-Path -LiteralPath (Join-Path $roamingAppData 'transcribekey\user_settings.yaml') -PathType Leaf) {
        $targets.Add($settings)
    } else {
        Write-Host "Keeping $settings : start Transcribe Key once so it imports these settings, then run this again."
        Write-Host ''
    }
}

$exeFolders = @((Join-Path $userHome 'Downloads'), [Environment]::GetFolderPath('Desktop'))
try { $exeFolders += (New-Object -ComObject Shell.Application).Namespace('shell:Downloads').Self.Path } catch { }
foreach ($folder in ($exeFolders | Where-Object { $_ } | Select-Object -Unique)) {
    if (Test-Path -LiteralPath $folder -PathType Container) {
        Get-ChildItem -LiteralPath $folder -File -Force -Filter 'whisper-key*.exe' |
            Where-Object { $_.Name -match '^whisper-key(-hideable)?( \(\d+\))?\.exe$' } |
            ForEach-Object { $targets.Add($_.FullName) }
    }
}

$targets = @($targets | Select-Object -Unique)
if ($targets.Count -eq 0) {
    Write-Host 'Nothing left to remove.'
    return
}

function Get-TargetSize([string] $path) {
    if (Test-Path -LiteralPath $path -PathType Leaf) { return (Get-Item -LiteralPath $path -Force).Length }
    $sum = (Get-ChildItem -LiteralPath $path -Recurse -Force -File -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
    if ($sum) { return $sum } else { return 0 }
}

Write-Host 'These will be deleted:'
Write-Host ''
$total = 0
foreach ($target in $targets) {
    $size = Get-TargetSize $target
    $total += $size
    Write-Host ('   {0,8:N2} GB  {1}' -f ($size / 1GB), $target)
}
Write-Host ''
Write-Host ('   Total: {0:N2} GB' -f ($total / 1GB))
Write-Host ''
Write-Host 'The faster-whisper models are only used by Whisper-based tools. Keep them if another app of yours uses them.'
$answer = Read-Host 'Delete everything listed above? (Y/N)'
if ($answer -notmatch '^\s*[YyOo]') {
    Write-Host 'Nothing was deleted.'
    return
}

$failed = 0
foreach ($target in $targets) {
    try {
        if (Test-Path -LiteralPath $target -PathType Leaf) {
            [IO.File]::Delete($target)
        } else {
            [IO.Directory]::Delete($target, $true)
        }
    } catch {
        $failed += 1
        Write-Host "   Could not delete $target : $($_.Exception.Message)"
    }
}
Write-Host ''
if ($failed -eq 0) { Write-Host 'Whisper Key removed.' } else { Write-Host 'Done, with the errors above.' }
