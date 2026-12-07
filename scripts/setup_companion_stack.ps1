<#
.SYNOPSIS
    Audit and optionally install/configure Antimatter's local companion stack
    (Ollama env, llama.cpp, VSCodium + Roo Code, and optional WSL2/Docker/OpenHands).
.DESCRIPTION
    Defaults to -AuditOnly behavior (read-only checks) unless explicit action switches
    (-InstallVSCodium, -ConfigureRooCode) are supplied.
#>

[CmdletBinding()]
param(
    [switch]$AuditOnly,
    [switch]$InstallVSCodium,
    [switch]$ConfigureRooCode,
    [switch]$CheckDockerOpenHands
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RooModesSource = Join-Path $RepoRoot "docs\companion_stack\roo_modes.json"
$RooConfigDir = Join-Path $env:APPDATA "VSCodium\User\globalStorage\rooveterinaryinc.roo-cline\settings"

Write-Host "=== Antimatter Companion Stack Audit ==="
$Tools = @("ollama", "llama-server", "codium", "docker", "wsl", "nvidia-smi")
foreach ($t in $Tools) {
    $cmd = Get-Command $t -ErrorAction SilentlyContinue
    if (-not $cmd -and $t -eq "llama-server") {
        $pkgBin = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\ggml.llamacpp*" -Recurse -Filter "llama-server.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($pkgBin) {
            Write-Host ("  [OK]   {0,-14} -> {1}" -f $t, $pkgBin.FullName)
            continue
        }
    }
    if ($cmd) {
        Write-Host ("  [OK]   {0,-14} -> {1}" -f $t, $cmd.Source)
    } else {
        Write-Host ("  [MISS] {0,-14} -> not on PATH" -f $t)
    }
}

$fa = [Environment]::GetEnvironmentVariable("OLLAMA_FLASH_ATTENTION", "User")
$kv = [Environment]::GetEnvironmentVariable("OLLAMA_KV_CACHE_TYPE", "User")
Write-Host ("  OLLAMA_FLASH_ATTENTION = {0}" -f ($(if ($fa) { $fa } else { "<unset>" })))
Write-Host ("  OLLAMA_KV_CACHE_TYPE   = {0}" -f ($(if ($kv) { $kv } else { "<unset>" })))

if ($CheckDockerOpenHands) {
    Write-Host "=== WSL2 / Docker / OpenHands Check ==="
    $dockerCmd = Get-Command docker -ErrorAction SilentlyContinue
    if ($dockerCmd) {
        docker info --format "Server={{.ServerVersion}} OS={{.OperatingSystem}}" 2>&1
    } else {
        Write-Host "  Docker is not installed. See docs\companion_stack\SETUP_GUIDE.md section 4."
    }
}

if ($AuditOnly -or (-not $InstallVSCodium -and -not $ConfigureRooCode)) {
    Write-Host "Audit complete (read-only mode)."
    exit 0
}

if ($InstallVSCodium) {
    Write-Host "Installing VSCodium via winget..."
    winget install --id VSCodium.VSCodium --silent --accept-package-agreements --accept-source-agreements
    $codiumBin = Get-Command codium -ErrorAction SilentlyContinue
    if ($codiumBin) {
        & $codiumBin.Source --install-extension rooveterinaryinc.roo-cline --force
    } else {
        Write-Host "VSCodium installed; open a new shell to install extension rooveterinaryinc.roo-cline."
    }
}

if ($ConfigureRooCode) {
    if (-not (Test-Path $RooModesSource)) {
        throw "Roo modes template missing: $RooModesSource"
    }
    New-Item -ItemType Directory -Force -Path $RooConfigDir | Out-Null
    Copy-Item -Path $RooModesSource -Destination (Join-Path $RooConfigDir "custom_modes.json") -Force
    Write-Host "Copied Roo Code mode configuration to $RooConfigDir\custom_modes.json"
}
