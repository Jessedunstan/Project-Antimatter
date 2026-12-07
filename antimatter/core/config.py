"""Configuration management for Project Antimatter.

Detects local hardware capabilities, loads environmental settings,
and enforces sovereign offline execution boundaries.

The HardwareProfile -> ProfileSpec table (PROFILE_TABLE) is the single source of
truth for models, context window, output cap and VRAM budget. Any value can still
be overridden explicitly via ANTIMATTER_* environment variables / .env.
"""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class HardwareProfile(str, Enum):
    """Target hardware profiles for model sizing."""
    EDGE = "edge"               # 8GB - 12GB VRAM or 16GB RAM
    PRO = "pro"                 # 16GB - 24GB VRAM or 32GB RAM
    WORKSTATION = "workstation" # 48GB+ VRAM / Unified Mac
    CPU_ONLY = "cpu_only"       # No GPU acceleration


@dataclass(frozen=True)
class ProfileSpec:
    """Everything a hardware profile decides."""
    planner_model: str
    autocomplete_model: str
    num_ctx: int             # constant per session: changing it makes Ollama reload the model
    max_new_tokens: int      # output cap per turn (num_predict / max_tokens)
    max_vram_mb: int         # physical VRAM budget the arbiter/hub plan against
    vram_headroom_mb: int    # reserved for desktop/driver
    planner_vram_mb: int     # estimated resident size of the planner model (weights)
    autocomplete_vram_mb: int
    min_vram_gb: int         # lower bound used for hardware auto-detection


# 7B edge numbers follow Project Chimera check_ai_stack.ps1: ~56 KB KV/token, ~2 GB free after
# weights on 8 GB -> num_ctx 16384 is the safe start. PRO/WORKSTATION/CPU_ONLY rows are
# sizing estimates that have NOT been measured on this machine.
PROFILE_TABLE: Dict[HardwareProfile, ProfileSpec] = {
    HardwareProfile.EDGE: ProfileSpec(
        planner_model="qwen2.5-coder:7b", autocomplete_model="llama3.2:1b",
        num_ctx=16384, max_new_tokens=4096, max_vram_mb=8192, vram_headroom_mb=1024,
        planner_vram_mb=5000, autocomplete_vram_mb=1800, min_vram_gb=6,
    ),
    HardwareProfile.PRO: ProfileSpec(
        planner_model="qwen2.5-coder:14b", autocomplete_model="llama3.2:3b",
        num_ctx=32768, max_new_tokens=8192, max_vram_mb=24576, vram_headroom_mb=2048,
        planner_vram_mb=9500, autocomplete_vram_mb=2500, min_vram_gb=16,
    ),
    HardwareProfile.WORKSTATION: ProfileSpec(
        planner_model="qwen2.5-coder:14b", autocomplete_model="llama3.2:3b",
        num_ctx=65536, max_new_tokens=8192, max_vram_mb=49152, vram_headroom_mb=4096,
        planner_vram_mb=9500, autocomplete_vram_mb=2500, min_vram_gb=40,
    ),
    HardwareProfile.CPU_ONLY: ProfileSpec(
        planner_model="llama3.2:1b", autocomplete_model="llama3.2:1b",
        num_ctx=4096, max_new_tokens=1024, max_vram_mb=0, vram_headroom_mb=0,
        planner_vram_mb=0, autocomplete_vram_mb=0, min_vram_gb=0,
    ),
}


def profile_for_vram_gb(vram_gb: float) -> HardwareProfile:
    """Pick the largest profile whose VRAM floor fits the detected card."""
    if vram_gb <= 0:
        return HardwareProfile.CPU_ONLY
    best = HardwareProfile.EDGE
    for prof in (HardwareProfile.EDGE, HardwareProfile.PRO, HardwareProfile.WORKSTATION):
        if vram_gb >= PROFILE_TABLE[prof].min_vram_gb:
            best = prof
    return best


def detect_vram_mb() -> Optional[int]:
    """Total VRAM of GPU 0 via nvidia-smi, or None when unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if out.returncode != 0:
            return None
        return int(out.stdout.strip().splitlines()[0].strip())
    except Exception:
        return None


class LLMBackendType(str, Enum):
    """Supported local LLM serving backends."""
    OLLAMA = "ollama"
    LLAMA_CPP = "llama_cpp"
    VLLM = "vllm"
    MOCK = "mock"               # Offline deterministic test stub


class AntimatterSettings(BaseSettings):
    """Global configuration settings for Antimatter runtime."""

    model_config = SettingsConfigDict(
        env_prefix="ANTIMATTER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # Runtime Identity
    app_name: str = "Antimatter Sovereign Engine"
    version: str = "0.1.0"
    log_level: str = "INFO"

    # Hardware Profile (drives the fields marked "profile-derived" below)
    profile: HardwareProfile = HardwareProfile.EDGE

    # LLM Inference Backends
    llm_backend: LLMBackendType = LLMBackendType.OLLAMA
    ollama_base_url: str = "http://127.0.0.1:11434"
    vllm_base_url: str = "http://127.0.0.1:8000/v1"
    llama_cpp_base_url: str = "http://127.0.0.1:8080/v1"
    llama_cpp_model_path: Optional[Path] = None

    # Model Assignments (profile-derived unless set explicitly)
    planner_model: Optional[str] = None
    architect_model: Optional[str] = None
    autocomplete_model: Optional[str] = None
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # Inference limits (profile-derived unless set explicitly)
    num_ctx: Optional[int] = None
    max_new_tokens: Optional[int] = None
    max_vram_mb: Optional[int] = None
    vram_headroom_mb: Optional[int] = None
    planner_vram_mb: Optional[int] = None
    autocomplete_vram_mb: Optional[int] = None
    keep_alive: str = "30m"
    compactor_fraction: float = 0.75          # ContextCompactor budget = num_ctx * fraction
    retrieval_fraction: float = 0.25          # pruned retrieval context budget = num_ctx * fraction
    structured_tool_calls: bool = False       # constrain tool-call turns with a JSON-schema `format`

    # MCP servers: {"name": ["command", "arg", ...]} (JSON in .env)
    mcp_servers: Dict[str, List[str]] = Field(default_factory=dict)

    # Execution & Sandbox
    workspace_dir: Path = Field(default_factory=lambda: Path("./workspace").resolve())
    max_exec_timeout_sec: int = 120
    stream_chunk_timeout_sec: float = 30.0

    # Audio Engine
    audio_enabled: bool = False
    whisper_model: str = "base.en"
    piper_voice: str = "en_US-lessac-medium"

    # Telemetry (JSONL, one record per model turn; None disables)
    telemetry_path: Optional[Path] = Path("./telemetry/turns.jsonl")

    # Code Intelligence & Context
    code_index_path: Optional[Path] = None
    embedding_dimension: int = 384

    @model_validator(mode="after")
    def _apply_profile_table(self) -> "AntimatterSettings":
        spec = PROFILE_TABLE[self.profile]
        for name in (
            "planner_model", "autocomplete_model", "num_ctx", "max_new_tokens",
            "max_vram_mb", "vram_headroom_mb", "planner_vram_mb", "autocomplete_vram_mb",
        ):
            if getattr(self, name) is None:
                object.__setattr__(self, name, getattr(spec, name))
        return self

    @property
    def compactor_budget_tokens(self) -> int:
        return int(self.num_ctx * self.compactor_fraction)

    @property
    def retrieval_budget_tokens(self) -> int:
        return int(self.num_ctx * self.retrieval_fraction)

    def ensure_directories(self) -> None:
        """Create required local directories if not present."""
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        if self.code_index_path:
            self.code_index_path.parent.mkdir(parents=True, exist_ok=True)

    def hardware_mismatch_warning(self, detected_vram_mb: Optional[int]) -> Optional[str]:
        """Return a warning when the configured profile disagrees with detected VRAM."""
        if detected_vram_mb is None:
            return None
        want = profile_for_vram_gb(detected_vram_mb / 1024)
        if want != self.profile:
            return (
                f"ANTIMATTER_PROFILE={self.profile.value} but detected {detected_vram_mb} MB VRAM "
                f"implies '{want.value}'."
            )
        return None


_settings_instance: Optional[AntimatterSettings] = None


def get_settings() -> AntimatterSettings:
    """Retrieve or initialize singleton configuration settings."""
    global _settings_instance
    if _settings_instance is None:
        _settings_instance = AntimatterSettings()
        _settings_instance.ensure_directories()
        if _settings_instance.llm_backend != LLMBackendType.MOCK:
            warning = _settings_instance.hardware_mismatch_warning(detect_vram_mb())
            if warning:
                logger.warning(warning)
    return _settings_instance
