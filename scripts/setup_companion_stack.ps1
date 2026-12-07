<#
.SYNOPSIS
    Audit and optionally install/configure Antimatter's local companion stack
    (Ollama env, llama.cpp, Blender, VSCodium + Roo Code + Antimatter MCP, and optional Docker/OpenHands).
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
$RooMcpSource = Join-Path $RepoRoot ".roo\mcp.json"
$RooConfigDir = Join-Path $env:APPDATA "VSCodium\User\globalStorage\rooveterinaryinc.roo-cline\settings"

Write-Host "=== Antimatter Companion Stack Audit ==="
$Tools = @("ollama", "llama-server", "codium", "blender", "docker", "wsl", "nvidia-smi")
foreach ($t in $Tools) {
    $cmd = Get-Command $t -ErrorAction SilentlyContinue
    if (-not $cmd -and $t -eq "llama-server") {
        $pkgBin = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\ggml.llamacpp*" -Recurse -Filter "llama-server.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($pkgBin) {
            Write-Host ("  [OK]   {0,-14} -> {1}" -f $t, $pkgBin.FullName)
            continue
        }
    }
    if (-not $cmd -and $t -eq "codium") {
        $codiumBin = Get-ChildItem "$env:LOCALAPPDATA\Programs\VSCodium\bin\codium.cmd","$env:ProgramFiles\VSCodium\bin\codium.cmd" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($codiumBin) {
            Write-Host ("  [OK]   {0,-14} -> {1}" -f $t, $codiumBin.FullName)
            continue
        }
    }
    if (-not $cmd -and $t -eq "blender") {
        $blenderBin = Get-ChildItem "$env:ProgramFiles\Blender Foundation\Blender*\blender.exe" -ErrorAction SilentlyContinue | Select-Object -Last 1
        if ($blenderBin) {
            Write-Host ("  [OK]   {0,-14} -> {1}" -f $t, $blenderBin.FullName)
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
        Write-Host "  Docker is not installed (deferred per hybrid 8GB VRAM + 32GB RAM consensus). See docs\companion_stack\SETUP_GUIDE.md section 1 & 4."
    }
}

if ($AuditOnly -or (-not $InstallVSCodium -and -not $ConfigureRooCode)) {
    Write-Host "Audit complete (read-only mode)."
    exit 0
}

if ($InstallVSCodium) {
    Write-Host "Installing VSCodium via winget..."
    winget install --id VSCodium.VSCodium --silent --accept-package-agreements --accept-source-agreements
    $codiumBin = Get-Command codium.cmd -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
    if (-not $codiumBin) {
        $codiumBin = Get-ChildItem "$env:LOCALAPPDATA\Programs\VSCodium\bin\codium.cmd","$env:ProgramFiles\VSCodium\bin\codium.cmd" -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
    }
    if ($codiumBin) {
        & $codiumBin --install-extension rooveterinaryinc.roo-cline --force
    } else {
        Write-Host "VSCodium installed; open a new shell to install extension rooveterinaryinc.roo-cline."
    }
}

if ($ConfigureRooCode) {
    if (-not (Test-Path $RooModesSource)) {
        throw "Roo modes template missing: $RooModesSource"
    }
    if (-not (Test-Path $RooMcpSource)) {
        throw "Roo MCP template missing: $RooMcpSource"
    }
    New-Item -ItemType Directory -Force -Path $RooConfigDir | Out-Null
    Copy-Item -Path $RooModesSource -Destination (Join-Path $RooConfigDir "custom_modes.json") -Force
    Copy-Item -Path $RooMcpSource -Destination (Join-Path $RooConfigDir "mcp_settings.json") -Force
    Write-Host "Configured Roo Code custom_modes.json and mcp_settings.json in $RooConfigDir"
}
