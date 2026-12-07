"""Zero-cloud-token BackgroundWorker runner, notifications, and wake-up summary generator."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Dict, Optional

from antimatter.agent.loop import AgentReActLoop
from antimatter.brain.client import LocalLLMClient
from antimatter.brain.types import ChatMessage, ChatRole
from antimatter.core.config import AntimatterSettings, get_settings
from antimatter.tools.terminal import TerminalSandbox
from antimatter.worker.blender_3d import run_3d_asset_job
from antimatter.worker.gpu_guard import GpuGuard
from antimatter.worker.models import BackgroundJob, JobKind, JobStatus, WorkerState
from antimatter.worker.queue import SqliteJobQueue

logger = logging.getLogger(__name__)


def send_windows_toast(title: str, message: str, enabled: bool = True) -> bool:
    """Emit a native Windows toast/balloon notification without blocking worker execution."""
    if not enabled or sys.platform != "win32":
        return False

    safe_title = title.replace("'", "''")[:120]
    safe_msg = message.replace("'", "''")[:240]
    ps_script = (
        "Add-Type -AssemblyName System.Windows.Forms; "
        "$n = New-Object System.Windows.Forms.NotifyIcon; "
        "$n.Icon = [System.Drawing.SystemIcons]::Information; "
        "$n.Visible = $true; "
        f"$n.ShowBalloonTip(4000, '{safe_title}', '{safe_msg}', [System.Windows.Forms.ToolTipIcon]::Info); "
        "Start-Sleep -Milliseconds 300; "
        "$n.Dispose()"
    )
    try:
        subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", ps_script],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except Exception as exc:
        logger.debug("Toast notification skipped: %s", exc)
        return False


class BackgroundWorker:
    """Executes queued Layer A (0-token) and Layer B (0-cloud-token) jobs with GPU awareness."""

    def __init__(
        self,
        queue: SqliteJobQueue,
        workspace_dir: Optional[Path] = None,
        gpu_guard: Optional[GpuGuard] = None,
        llm_client: Optional[LocalLLMClient] = None,
        notifier: Optional[Callable[[str, str], Any]] = None,
        settings: Optional[AntimatterSettings] = None,
        enable_toast: bool = False,
    ):
        self.settings = settings or get_settings()
        self.queue = queue
        self.workspace_dir = (workspace_dir or self.settings.workspace_dir).resolve()
        self.gpu_guard = gpu_guard or GpuGuard()
        self.llm_client = llm_client or LocalLLMClient(self.settings)
        self.enable_toast = enable_toast
        self.notifier = notifier or (
            lambda title, msg: send_windows_toast(title, msg, enabled=self.enable_toast)
        )
        self.state: WorkerState = WorkerState.IDLE
        self.pause_reason: Optional[str] = None
        self.current_job_id: Optional[str] = None
        self._manual_paused: bool = False
        self._stop_event: asyncio.Event = asyncio.Event()
        self._terminal = TerminalSandbox(
            working_dir=self.workspace_dir,
            max_timeout_sec=self.settings.max_exec_timeout_sec,
        )

    def pause(self, reason: str = "Paused manually by user") -> None:
        """Pause background job claiming."""
        self._manual_paused = True
        self.pause_reason = reason
        self.state = WorkerState.PAUSED_MANUAL

    def resume(self) -> None:
        """Resume background job claiming."""
        self._manual_paused = False
        self.pause_reason = None
        if self.state == WorkerState.PAUSED_MANUAL:
            self.state = WorkerState.IDLE

    def stop(self) -> None:
        """Signal the background polling loop to exit."""
        self._stop_event.set()

    def get_status(self) -> Dict[str, Any]:
        """Return live worker status, GPU telemetry, and queue summary."""
        telemetry = self.gpu_guard.get_telemetry()
        stats = self.queue.get_stats()
        gpu_pause, gpu_reason = self.gpu_guard.should_pause_llm_jobs()

        effective_state = self.state
        effective_reason = self.pause_reason
        if self._manual_paused:
            effective_state = WorkerState.PAUSED_MANUAL
        elif self.current_job_id is not None:
            effective_state = WorkerState.RUNNING
        elif gpu_pause and stats.get("pending_llm_jobs", 0) > 0:
            effective_state = WorkerState.PAUSED_GPU
            effective_reason = gpu_reason

        return {
            "state": effective_state.value,
            "pause_reason": effective_reason,
            "current_job_id": self.current_job_id,
            "manual_paused": self._manual_paused,
            "gpu_paused": gpu_pause,
            "gpu_pause_reason": gpu_reason,
            "gpu": telemetry.model_dump(),
            "queue": stats,
        }

    async def run_once(self) -> Optional[BackgroundJob]:
        """Claim and execute at most one eligible job from the queue."""
        if self._manual_paused:
            self.state = WorkerState.PAUSED_MANUAL
            return None

        should_pause_llm, pause_reason = self.gpu_guard.should_pause_llm_jobs()
        job = self.queue.claim_next(allow_llm=not should_pause_llm)

        if job is None:
            stats = self.queue.get_stats()
            if should_pause_llm and stats.get("pending_llm_jobs", 0) > 0:
                self.state = WorkerState.PAUSED_GPU
                self.pause_reason = pause_reason
            else:
                self.state = WorkerState.IDLE
                self.pause_reason = None
            return None

        self.current_job_id = job.id
        self.state = WorkerState.RUNNING
        self.pause_reason = None

        try:
            if job.kind == JobKind.DETERMINISTIC_CMD:
                updated = await self._execute_deterministic(job)
            elif job.kind == JobKind.LOCAL_LLM_TASK:
                updated = await self._execute_local_llm(job)
            elif job.kind == JobKind.VLM_AUDIT:
                updated = await self._execute_vlm_audit(job)
            elif job.kind == JobKind.ASSET_3D_GEN:
                updated = await self._execute_asset_3d_gen(job)
            else:
                updated = self.queue.fail_job(job.id, f"Unsupported job kind: {job.kind}")
        except Exception as exc:
            logger.exception("Background job %s failed", job.id)
            updated = self.queue.fail_job(job.id, str(exc), output_log=job.output_log)
            self.state = WorkerState.ERROR
            self.notifier("Antimatter Worker Failed", f"{job.name}: {exc}")
        finally:
            self.current_job_id = None
            stats_after = self.queue.get_stats()
            gpu_pause_after, gpu_reason_after = self.gpu_guard.should_pause_llm_jobs()
            if self._manual_paused:
                self.state = WorkerState.PAUSED_MANUAL
            elif gpu_pause_after and stats_after.get("pending_llm_jobs", 0) > 0:
                self.state = WorkerState.PAUSED_GPU
                self.pause_reason = gpu_reason_after
            elif self.state != WorkerState.ERROR:
                self.state = WorkerState.IDLE
                self.pause_reason = None

        if updated and updated.status == JobStatus.COMPLETED:
            self.notifier("Antimatter Job Completed", f"{updated.name} finished (0 cloud tokens)")
        elif updated and updated.status == JobStatus.FAILED:
            self.notifier("Antimatter Job Failed", f"{updated.name}: {updated.error_message}")

        return updated

    async def _execute_deterministic(self, job: BackgroundJob) -> BackgroundJob:
        command = str(job.payload.get("command", "")).strip()
        if not command:
            return self.queue.fail_job(job.id, "Missing 'command' in payload")  # type: ignore[return-value]

        cwd_override = job.payload.get("cwd")
        timeout_sec = job.payload.get("timeout_sec")
        sandbox = (
            TerminalSandbox(working_dir=Path(cwd_override).resolve(), max_timeout_sec=self.settings.max_exec_timeout_sec)
            if cwd_override
            else self._terminal
        )
        res = await sandbox.execute(command, timeout_sec=timeout_sec)

        combined_log = "\n".join(
            part
            for part in (
                res.stdout.strip(),
                f"[STDERR]\n{res.stderr.strip()}" if res.stderr.strip() else "",
                f"[EXIT CODE: {res.exit_code} | DURATION: {res.duration_ms:.1f}ms]",
            )
            if part
        )

        if res.exit_code == 0 and not res.timed_out:
            return self.queue.complete_job(job.id, output_log=combined_log)  # type: ignore[return-value]

        err_msg = "Command timed out" if res.timed_out else f"Command exited with code {res.exit_code}"
        return self.queue.fail_job(job.id, err_msg, output_log=combined_log)  # type: ignore[return-value]

    async def _execute_local_llm(self, job: BackgroundJob) -> BackgroundJob:
        prompt = str(job.payload.get("prompt", "")).strip()
        if not prompt:
            return self.queue.fail_job(job.id, "Missing 'prompt' in payload")  # type: ignore[return-value]

        model = job.payload.get("model") or self.settings.planner_model
        use_agent = bool(job.payload.get("use_agent", False))

        if use_agent:
            ws = Path(job.payload.get("workspace_dir") or self.workspace_dir).resolve()
            max_steps = int(job.payload.get("max_steps", 8))
            loop = AgentReActLoop(
                llm_client=self.llm_client,
                workspace_dir=ws,
                max_steps=max_steps,
                model=model,
            )
            try:
                traj = await loop.run(prompt)
            finally:
                loop.close()
            if traj.status.value == "error":
                return self.queue.fail_job(
                    job.id,
                    traj.error_message or "Agent execution failed",
                    output_log=traj.final_response or "",
                )  # type: ignore[return-value]
            return self.queue.complete_job(
                job.id, output_log=traj.final_response or "Agent task completed."
            )  # type: ignore[return-value]

        system_prompt = str(
            job.payload.get("system_prompt")
            or "You are Antimatter's offline background research and engineering assistant."
        )
        reply = await self.llm_client.chat(
            messages=[
                ChatMessage(role=ChatRole.SYSTEM, content=system_prompt),
                ChatMessage(role=ChatRole.USER, content=prompt),
            ],
            model=model,
        )
        return self.queue.complete_job(job.id, output_log=reply.content)  # type: ignore[return-value]

    async def _execute_vlm_audit(self, job: BackgroundJob) -> BackgroundJob:
        prompt = str(job.payload.get("prompt") or "Audit visual capture for rendering defects.")
        image_path = job.payload.get("image_path")
        model = job.payload.get("model") or "moondream:latest"

        user_content = f"{prompt}\nImage Path: {image_path}" if image_path else prompt
        reply = await self.llm_client.chat(
            messages=[
                ChatMessage(
                    role=ChatRole.SYSTEM,
                    content="You are an offline local VLM visual QA inspector.",
                ),
                ChatMessage(role=ChatRole.USER, content=user_content),
            ],
            model=model,
        )
        return self.queue.complete_job(job.id, output_log=reply.content)  # type: ignore[return-value]

    async def _execute_asset_3d_gen(self, job: BackgroundJob) -> BackgroundJob:
        result = await run_3d_asset_job(
            job_id=job.id,
            name=job.name,
            payload=job.payload,
            workspace_dir=self.workspace_dir,
            timeout_sec=self.settings.max_exec_timeout_sec,
        )
        manifest = result["manifest"]
        log_summary = (
            f"Generated 3D Asset '{manifest.get('asset_id')}' via {manifest.get('generator')}\n"
            f"Files: {', '.join(manifest.get('files', []))}\n"
            f"Geometry: {manifest.get('vertices', 0)} verts / {manifest.get('faces', 0)} faces\n"
            f"{result.get('log', '')}"
        )
        return self.queue.complete_job(job.id, output_log=log_summary)  # type: ignore[return-value]

    async def start_loop(self, poll_interval_sec: float = 2.0) -> None:
        """Continuously poll queue and execute eligible jobs until stop() is called."""
        self._stop_event.clear()
        while not self._stop_event.is_set():
            ran = await self.run_once()
            if ran is None:
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=poll_interval_sec)
                except asyncio.TimeoutError:
                    continue

    def generate_daily_summary(
        self,
        output_path: Optional[Path] = None,
        since_hours: float = 24.0,
    ) -> str:
        """Produce a clean Markdown wake-up report covering recent jobs and cloud tokens saved."""
        cutoff = time.time() - (since_hours * 3600.0)
        jobs = [j for j in self.queue.list_jobs(limit=200) if j.created_at >= cutoff]
        stats = self.queue.get_stats()
        telemetry = self.gpu_guard.get_telemetry()

        completed = [j for j in jobs if j.status == JobStatus.COMPLETED]
        failed = [j for j in jobs if j.status == JobStatus.FAILED]
        pending = [j for j in jobs if j.status in (JobStatus.PENDING, JobStatus.PAUSED_GPU)]
        tokens_saved = sum(j.tokens_saved_estimate for j in completed)

        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        lines = [
            f"# Antimatter Zero-Cloud-Token Wake-Up Summary ({timestamp})",
            "",
            f"- **Window:** Last {since_hours:.0f} hours",
            f"- **Completed Jobs:** {len(completed)}",
            f"- **Failed Jobs:** {len(failed)}",
            f"- **Pending Jobs:** {len(pending)}",
            f"- **Estimated Cloud Tokens Saved:** {tokens_saved:,} (All-Time Completed: {stats['tokens_saved_estimate']:,})",
            (
                f"- **GPU Telemetry:** {telemetry.vram_used_mb} / {telemetry.vram_total_mb} MB VRAM "
                f"({telemetry.utilization_pct:.1f}% util)"
                if telemetry.available
                else "- **GPU Telemetry:** unavailable"
            ),
            "",
            "## Job History",
            "",
            "| ID | Name | Kind | Status | Duration (s) | Tokens Saved |",
            "| :--- | :--- | :--- | :---: | :---: | :---: |",
        ]

        for j in jobs:
            dur = (
                f"{(j.finished_at - j.started_at):.2f}"
                if j.started_at is not None and j.finished_at is not None
                else "-"
            )
            lines.append(
                f"| `{j.id}` | {j.name} | `{j.kind.value}` | **{j.status.value.upper()}** | {dur} | {j.tokens_saved_estimate:,} |"
            )

        if failed:
            lines.extend(["", "## Failures", ""])
            for fj in failed:
                lines.append(f"- **`{fj.name}` (`{fj.id}`)**: {fj.error_message or 'Unknown error'}")

        report = "\n".join(lines) + "\n"
        if output_path is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(report, encoding="utf-8")

        return report
