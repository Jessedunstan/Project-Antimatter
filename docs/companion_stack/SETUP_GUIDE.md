# Project Antimatter — Companion Stack Integration Guide

This guide documents how to run the free, 100% local companion stack alongside **Antimatter** on an **8 GB VRAM GPU (RTX 3060 Ti) + 32 GB RAM** Windows 11 workstation.

---

## 1. Local Inference Layer: Ollama (Code Mode) + `llama.cpp` (Architect Hybrid Mode)

### Ollama (Fast 100% GPU Tier)
- Persistent user environment variables configured:
  - `OLLAMA_FLASH_ATTENTION=1`
  - `OLLAMA_KV_CACHE_TYPE=q8_0`
- Primary Code/Tool model: `qwen2.5-coder:7b` (`http://127.0.0.1:11434/v1`)
- Triage / Autocomplete model: `llama3.2:1b`

### `llama-server` (`ggml.llamacpp` Hybrid GPU + RAM Tier)
Use `llama-server` for large MoE / dense planning models (e.g., `Qwen3-Coder-30B-A3B-Q4_K_M.gguf` or `Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf`) so layers split deterministically between 8 GB VRAM and 32 GB system RAM:

```powershell
# Example: 14B dense or 30B-A3B MoE hybrid offload with Flash Attention & q8_0 KV cache
llama-server `
  -m "C:\models\Qwen3-Coder-30B-A3B-Q4_K_M.gguf" `
  --host 127.0.0.1 --port 8080 `
  -ngl 22 -c 16384 -fa on --cache-type-k q8_0 --cache-type-v q8_0
```

Configure Antimatter to target `llama-server`:
```env
ANTIMATTER_LLM_BACKEND=llama_cpp
ANTIMATTER_LLAMA_CPP_BASE_URL=http://127.0.0.1:8080/v1
ANTIMATTER_ARCHITECT_MODEL=qwen3-coder-30b-a3b
```

---

## 2. Foreground Local IDE: VSCodium + Roo Code

1. Run the helper script to audit or install VSCodium and configure Roo Code:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\setup_companion_stack.ps1 -AuditOnly
   powershell -ExecutionPolicy Bypass -File scripts\setup_companion_stack.ps1 -InstallVSCodium -ConfigureRooCode
   ```
2. Mode Routing (`docs/companion_stack/roo_modes.json`):
   - **Code Mode** -> Ollama (`http://127.0.0.1:11434/v1`, `qwen2.5-coder:7b`)
   - **Architect Mode** -> `llama-server` (`http://127.0.0.1:8080/v1`, hybrid 14B/30B-A3B)
   - **MCP Server** -> Antimatter local API/CLI

---

## 3. Native Windows Zero-Cloud-Token Background Worker

Enqueue Layer A (0-token scripts/tests) and Layer B (0-cloud-token local LLM/VLM) jobs:
```powershell
.\.venv\Scripts\python.exe -m antimatter.cli worker enqueue "Nightly Pytest" --kind deterministic_cmd --command "pytest -q" --priority 10
.\.venv\Scripts\python.exe -m antimatter.cli worker status
.\.venv\Scripts\python.exe -m antimatter.cli worker run-once
.\.venv\Scripts\python.exe -m antimatter.cli worker report --output workspace\.antimatter\daily_summary.md
```

Register automatic Windows logon startup (preview first with `-DryRun`):
```powershell
powershell -ExecutionPolicy Bypass -File scripts\register_worker_startup.ps1 -Register -DryRun
powershell -ExecutionPolicy Bypass -File scripts\register_worker_startup.ps1 -Register
```

---

## 4. Optional Sandboxed Parallel Agents: WSL2 + Docker + OpenHands

When container-isolated parallel autonomous coding/browser runs are desired:
1. Enable WSL2 and install Docker Desktop (WSL2 backend):
   ```powershell
   wsl --install
   winget install --id Docker.DockerDesktop --accept-package-agreements --accept-source-agreements
   ```
2. Launch OpenHands pointed at your local Ollama / `llama-server` OpenAI-compatible endpoint (`http://host.docker.internal:11434/v1` or `:8080/v1`) inside Docker.
3. Check readiness anytime via:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\setup_companion_stack.ps1 -AuditOnly -CheckDockerOpenHands
   ```
