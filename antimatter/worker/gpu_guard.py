"""GPU-aware workload guard for pausing local LLM/VLM background jobs during 3D/gaming load."""

from __future__ import annotations

import logging
import subprocess
from typing import Callable, List, Optional, Tuple

from antimatter.worker.models import GpuTelemetry

logger = logging.getLogger(__name__)


class GpuGuard:
    """Monitors local GPU VRAM/utilization and heavy 3D/game processes via nvidia-smi."""

    def __init__(
        self,
        vram_busy_threshold_mb: int = 3500,
        util_busy_threshold_pct: float = 65.0,
        busy_process_names: Tuple[str, ...] = ("blender", "godot", "unreal"),
        probe_fn: Optional[Callable[[], GpuTelemetry]] = None,
    ):
        self.vram_busy_threshold_mb = vram_busy_threshold_mb
        self.util_busy_threshold_pct = util_busy_threshold_pct
        self.busy_process_names = tuple(name.lower() for name in busy_process_names)
        self._probe_fn = probe_fn

    def get_telemetry(self) -> GpuTelemetry:
        """Collect current GPU metrics and detect active 3D/game processes."""
        if self._probe_fn is not None:
            return self._probe_fn()

        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return GpuTelemetry(available=False)

            first_line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) < 3:
                return GpuTelemetry(available=False)

            util_pct = float(parts[0])
            vram_used = int(float(parts[1]))
            vram_total = int(float(parts[2]))

            busy_procs: List[str] = []
            app_proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=process_name",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if app_proc.returncode == 0 and app_proc.stdout.strip():
                for app_line in app_proc.stdout.strip().splitlines():
                    pname = app_line.strip()
                    lower_name = pname.lower()
                    if any(target in lower_name for target in self.busy_process_names):
                        busy_procs.append(pname)

            return GpuTelemetry(
                available=True,
                utilization_pct=util_pct,
                vram_used_mb=vram_used,
                vram_total_mb=vram_total,
                busy_processes=busy_procs,
            )
        except Exception as exc:
            logger.debug("GpuGuard probe unavailable: %s", exc)
            return GpuTelemetry(available=False)

    def should_pause_llm_jobs(self) -> Tuple[bool, str]:
        """Return (should_pause, reason) for Layer B local LLM/VLM jobs."""
        telemetry = self.get_telemetry()
        if not telemetry.available:
            return False, "GPU telemetry unavailable"

        if telemetry.busy_processes:
            return True, f"Heavy 3D/game workload active: {', '.join(telemetry.busy_processes)}"

        if telemetry.vram_used_mb >= self.vram_busy_threshold_mb:
            return (
                True,
                f"VRAM usage {telemetry.vram_used_mb} MB >= threshold {self.vram_busy_threshold_mb} MB",
            )

        if telemetry.utilization_pct >= self.util_busy_threshold_pct:
            return (
                True,
                f"GPU utilization {telemetry.utilization_pct:.1f}% >= threshold {self.util_busy_threshold_pct:.1f}%",
            )

        return False, "GPU headroom available"
