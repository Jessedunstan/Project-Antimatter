<#
.SYNOPSIS
    Idempotent Windows Task Scheduler setup for Antimatter's Zero-Cloud-Token Background Worker.
.DESCRIPTION
    Supports -DryRun (default-safe inspection), -Register, and -Unregister for the
    `AntimatterBackgroundWorker` logon task launching `.venv\Scripts\python.exe -m antimatter.cli worker start`.
#>

[CmdletBinding()]
param(
    [switch]$DryRun,
    [switch]$Register,
    [switch]$Unregister,
    [string]$TaskName = "AntimatterBackgroundWorker"
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$Arguments = "-m antimatter.cli worker start --poll-interval 5.0"

if (-not (Test-Path $PythonExe)) {
    throw "Virtualenv python not found at '$PythonExe'. Create/sync .venv before registering."
}

$Existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue

if ($Unregister) {
    if ($DryRun) {
        Write-Host "[DRY-RUN] Would unregister scheduled task '$TaskName' (exists=$($null -ne $Existing))."
        exit 0
    }
    if ($null -ne $Existing) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Host "Unregistered scheduled task '$TaskName'."
    } else {
        Write-Host "Scheduled task '$TaskName' does not exist (no-op)."
    }
    exit 0
}

if ($Register) {
    if ($DryRun) {
        Write-Host "[DRY-RUN] Would register logon scheduled task '$TaskName':"
        Write-Host "  Execute : $PythonExe"
        Write-Host "  Args    : $Arguments"
        Write-Host "  WorkDir : $RepoRoot"
        exit 0
    }

    $Action = New-ScheduledTaskAction -Execute $PythonExe -Argument $Arguments -WorkingDirectory $RepoRoot
    $Trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
    $Settings = New-ScheduledTaskSettingsSet `
        -AllowStartIfOnBatteries `
        -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit ([TimeSpan]::Zero) `
        -MultipleInstances IgnoreNew

    Register-ScheduledTask `
        -TaskName $TaskName `
        -Action $Action `
        -Trigger $Trigger `
        -Settings $Settings `
        -Description "Project Antimatter Zero-Cloud-Token Background Worker Daemon" `
        -Force | Out-Null

    Write-Host "Registered scheduled task '$TaskName' -> $PythonExe $Arguments"
    exit 0
}

Write-Host "Antimatter Worker Startup Status:"
Write-Host "  TaskName   : $TaskName"
Write-Host "  Installed  : $($null -ne $Existing)"
Write-Host "  PythonExe  : $PythonExe"
Write-Host "  Arguments  : $Arguments"
Write-Host "Use -DryRun, -Register, or -Unregister."
