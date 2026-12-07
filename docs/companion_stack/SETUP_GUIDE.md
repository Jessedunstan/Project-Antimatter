# Project Antimatter — Companion Stack & 3D Studio Integration Guide

This guide documents the **3-Specialist Consensus Architecture** for **Windows 11 + NVIDIA RTX 3060 Ti (8 GB VRAM) + Ryzen 7 7700X3D + 32 GB RAM**.

---

## 1. Hybrid Sovereign Boundary (Consensus Decision)

1. **Native Windows 11 Core (Always On — No Docker Required):**
   - **Local Inference:** Ollama (`qwen2.5-coder:7b` for fast Code mode; `llama3.2:1b` for triage) + `llama.cpp` (`llama-server` hybrid GPU+RAM offload for 14B/30B-A3B Architect mode).
   - **Background Worker & Desktop Control Center:** [`antimatter/worker/`](../../antimatter/worker/__init__.py) (`SqliteJobQueue` + `GpuGuard` + Windows Task Scheduler logon daemon) + Tauri v2 System Tray & Control Center (`Worker`, `3D Studio`, `Canvas`, `Terminal`).
   - **Foreground IDE & 3D Editor:** **VSCodium + Roo Code** (code editing + MCP tools) and **Blender** (interactive editing of AFK-generated `.blend` assets + headless `bpy` generation).
2. **Optional WSL2 + Docker + OpenHands (On-Demand, CPU-Only):**
   - **Deferred until needed:** Enabling WSL2 (`vmmemWSL`) claims up to 50% of 32 GB system RAM, starving CPU-offloaded `llama-server` layers and disrupting `GpuGuard` VRAM arbitration on 8 GB VRAM.
   - **When to enable:** Only when running **untrusted third-party repositories or autonomous browser/Playwright agents** AFK. Keep Docker Desktop startup disabled when idle, set `%USERPROFILE%\.wslconfig` (`memory=8GB`, `autoMemoryReclaim=gradual`), and point containers at host inference (`http://host.docker.internal:11434/v1` or `:8080/v1`).

---

## 2. Local Inference Layer: Ollama + `llama.cpp` (`llama-server`)

### Ollama (100% GPU Tier)
- Persistent user env vars: `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`
- Endpoint: `http://127.0.0.1:11434/v1` (`qwen2.5-coder:7b`)

### `llama-server` (Hybrid 8 GB VRAM + 32 GB RAM Tier)
```powershell
llama-server `
  -m "C:\models\Qwen3-Coder-30B-A3B-Q4_K_M.gguf" `
  --host 127.0.0.1 --port 8080 `
  -ngl 22 -c 16384 -fa on --cache-type-k q8_0 --cache-type-v q8_0
```

---

## 3. Foreground IDE: VSCodium + Roo Code + Antimatter MCP

1. Install & configure:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\setup_companion_stack.ps1 -InstallVSCodium -ConfigureRooCode
   ```
2. Mode Routing (`docs/companion_stack/roo_modes.json`):
   - **Antimatter Code** -> `http://127.0.0.1:11434/v1` (`qwen2.5-coder:7b`)
   - **Antimatter Architect** -> `http://127.0.0.1:8080/v1` (hybrid `llama-server`)
3. MCP Wiring (`.roo/mcp.json` & global `mcp_settings.json`):
   - Launches `python -m antimatter.cli mcp-serve` over stdio JSON-RPC 2.0 so Roo Code natively calls `search_code`, `find_symbol`, `enqueue_job`, `enqueue_3d_asset_job`, `worker_status`, and `list_3d_assets`.

---

## 4. AFK 3D Asset & Character Pipeline (8 GB VRAM Safe)

- **Editor & Headless Backend:** **Blender** (`blender.exe -b --factory-startup -P script.py`) generates native `.blend` (openable directly in Blender for manual sculpting/editing), game-ready `.glb`, `.obj`, and studio `preview.png`.
- **Track A (Primary, 0 Neural VRAM):** Procedural `bpy` + **MPFB2** (MakeHuman Plugin for Blender 2 for rigged anatomical humanoids) + SDF compositional assembly, audited visually via `GpuGuard`-gated local VLM.
- **Track B (Optional Neural Image-to-3D Props):** **Hunyuan3D-2mini** (0.6B, ~5–6 GB VRAM) or **TripoSR** (~6 GB VRAM) run inside an isolated subprocess *only after* evicting Ollama VRAM (`keep_alive: 0`), followed by Blender remeshing/UV/material baking into `.blend`/`.glb`.
- *(TRELLIS native 16–24 GB and full Hunyuan3D texture paint 12–16 GB exceed 8 GB Windows VRAM and are intentionally excluded from single-card defaults.)*

---

## 5. Background Worker Startup

```powershell
powershell -ExecutionPolicy Bypass -File scripts\register_worker_startup.ps1 -Register -DryRun
powershell -ExecutionPolicy Bypass -File scripts\register_worker_startup.ps1 -Register
```
