"""Pydantic data contracts and state enums for Antimatter's Background Worker."""

from __future__ import annotations

from enum import Enum
import time
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class JobKind(str, Enum):
    """Supported zero-cloud-token background job categories."""
    DETERMINISTIC_CMD = "deterministic_cmd"  # Layer A: 0 tokens (pytest, dotnet, Godot, scripts)
    LOCAL_LLM_TASK = "local_llm_task"        # Layer B: 0 cloud tokens (Ollama / llama.cpp task)
    VLM_AUDIT = "vlm_audit"                  # Layer B: 0 cloud tokens (local VLM frame audit)
    ASSET_3D_GEN = "asset_3d_gen"            # Layer B: 0 cloud tokens (headless Blender bpy / 3D pipeline)


class JobStatus(str, Enum):
    """Lifecycle states of a queued background job."""
    PENDING = "pending"
    RUNNING = "running"
    PAUSED_GPU = "paused_gpu"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class WorkerState(str, Enum):
    """Overall runtime state of the background worker daemon."""
    IDLE = "idle"
    RUNNING = "running"
    PAUSED_MANUAL = "paused_manual"
    PAUSED_GPU = "paused_gpu"
    ERROR = "error"


class GpuTelemetry(BaseModel):
    """Snapshot of local GPU load, VRAM consumption, and heavy 3D processes."""
    available: bool = False
    utilization_pct: float = 0.0
    vram_used_mb: int = 0
    vram_total_mb: int = 0
    busy_processes: List[str] = Field(default_factory=list)


class BackgroundJob(BaseModel):
    """Persistent unit of background work managed by SqliteJobQueue."""
    id: str
    name: str
    kind: JobKind
    payload: Dict[str, Any] = Field(default_factory=dict)
    status: JobStatus = JobStatus.PENDING
    priority: int = 100
    created_at: float = Field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    output_log: str = ""
    error_message: Optional[str] = None
    tokens_saved_estimate: int = 0
