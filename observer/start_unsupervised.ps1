$ErrorActionPreference = "Stop"
$ObserverDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PyExe = Join-Path $ObserverDir ".venv\Scripts\python.exe"
if (-not (Test-Path $PyExe)) {
    $PyExe = "python"
}

Write-Host "=== AutoScope 2-Week Unsupervised Pre-Flight Check ===" -ForegroundColor Cyan

# Read-only Windows AC sleep / hibernate / USB selective suspend check
try {
    $sleepOut = powercfg /q SCHEME_CURRENT SUB_SLEEP STANDBYIDLE 2>$null
    $acSleep = ($sleepOut | Select-String "Current AC Power Setting Index:\s*0x([0-9a-fA-F]+)")
    if ($acSleep) {
        $val = [Convert]::ToInt32($acSleep.Matches[0].Groups[1].Value, 16)
        if ($val -ne 0) {
            Write-Warning "Windows AC Sleep timeout is $val seconds (recommended: 0 / Never for a 2-week run)."
        } else {
            Write-Host "Windows AC Sleep timeout: Never (0s) [OK]" -ForegroundColor Green
        }
    }
    $hibOut = powercfg /q SCHEME_CURRENT SUB_SLEEP HIBERNATEIDLE 2>$null
    $acHib = ($hibOut | Select-String "Current AC Power Setting Index:\s*0x([0-9a-fA-F]+)")
    if ($acHib) {
        $valH = [Convert]::ToInt32($acHib.Matches[0].Groups[1].Value, 16)
        if ($valH -ne 0) {
            Write-Warning "Windows AC Hibernate timeout is $valH seconds (recommended: 0 / Never)."
        } else {
            Write-Host "Windows AC Hibernate timeout: Never (0s) [OK]" -ForegroundColor Green
        }
    }
    $usbOut = powercfg /q SCHEME_CURRENT 2a737441-1930-4402-8d77-b2bebba308a3 48e6b7a6-50f5-4782-a5d4-53bb8f07e226 2>$null
    $acUsb = ($usbOut | Select-String "Current AC Power Setting Index:\s*0x([0-9a-fA-F]+)")
    if ($acUsb) {
        $valU = [Convert]::ToInt32($acUsb.Matches[0].Groups[1].Value, 16)
        if ($valU -ne 0) {
            Write-Warning "USB Selective Suspend on AC is ENABLED ($valU) — recommend Disabling in Power Options so U2D2/camera USB ports stay awake!"
        } else {
            Write-Host "USB Selective Suspend on AC: Disabled [OK]" -ForegroundColor Green
        }
    }
} catch {
    Write-Warning "Could not query powercfg settings: $_"
}

Write-Host "Launching AutoScope Watchdog Supervisor (logging to data\watchdog.log)..." -ForegroundColor Cyan
Set-Location $ObserverDir
& $PyExe (Join-Path $ObserverDir "watchdog.py") @args
