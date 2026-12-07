"""FastAPI REST & Streaming Server for Project Antimatter.

Exposes sovereign local APIs for Desktop Shell (Tauri v2), Web GUI, and CLI.
"""

from __future__ import annotations
import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from pydantic import BaseModel

from antimatter.agent.loop import AgentReActLoop
from antimatter.agent.supervisor import SubagentSupervisor
from antimatter.agent.subagent import SubagentSpec, WorkspaceMode
from antimatter.agent.swarm import SwarmOrchestrator
from antimatter.artifacts.manager import ArtifactManager
from antimatter.artifacts.renderer import ArtifactRenderer
from antimatter.artifacts.types import ArtifactType
from antimatter.context.service import CodeIntelligenceService
from antimatter.core.config import get_settings
from antimatter.brain.client import LocalLLMClient
from antimatter.brain.types import ChatMessage, ChatRole
from antimatter.tools.fs_manager import FileSystemManager
from antimatter.tools.terminal import TerminalSandbox
from antimatter.brain.arbiter import VRAMArbiter, ModelTier
from antimatter.brain.model_hub import DualModelHub, TaskKind
from antimatter.agent.skills.mcp_bridge import start_mcp_servers, stop_mcp_servers
from antimatter.tools import build_default_tool_registry
from antimatter.agent.event_bus import AgentEventBus, AgentMessage
from antimatter.agent.relay import SpecialistRelayEngine, SpecialistDomain, RelayBaton
from antimatter.agent.specialists.steering import SteeringSpecialist
from antimatter.agent.specialists.vision import VisionFrameInspector
from antimatter.agent.specialists.media import ComfyUIMediaEngine
from antimatter.agent.specialists.critic import CodeCriticSpecialist
from antimatter.agent.specialists.fuzzer import GameQAFuzzer
from antimatter.worker import BackgroundWorker, JobKind, JobStatus, SqliteJobQueue
from antimatter.worker.blender_3d import (
    find_blender_executable,
    launch_blender_with_file,
    list_generated_3d_assets,
)


class RelayConsultRequest(BaseModel):
    caller_id: str = "surface_ui"
    domain: str
    prompt: str
    context_data: Dict[str, Any] = {}


class SpeculativePatchRequest(BaseModel):
    prompt: str
    syntax_check: bool = True


class FuzzRunRequest(BaseModel):
    session_id: str = "surface-fuzz"
    num_ticks: int = 15


class WorkerEnqueueRequest(BaseModel):
    name: str
    kind: JobKind = JobKind.DETERMINISTIC_CMD
    payload: Dict[str, Any] = {}
    priority: int = 100
    tokens_saved_estimate: Optional[int] = None


class WorkerPauseRequest(BaseModel):
    reason: str = "Paused manually via UI/API"


class WorkerReportRequest(BaseModel):
    since_hours: float = 24.0
    write_to_workspace: bool = False


class AssetOpenRequest(BaseModel):
    asset_id: str


class ChatRequest(BaseModel):
    task: str
    workspace_dir: Optional[str] = None
    max_steps: int = 15


class SwarmRunRequest(BaseModel):
    goal: str
    target_file: str
    test_file: Optional[str] = None
    test_command: Optional[str] = None
    max_retries: int = 2


class IndexRequest(BaseModel):
    workspace_dir: Optional[str] = None
    force: bool = False


class AutocompleteRequest(BaseModel):
    prefix: str
    suffix: str = ""
    file_path: Optional[str] = None
    max_tokens: int = 64


class FileWriteRequest(BaseModel):
    path: str
    content: str
    checkpoint_id: Optional[str] = None


class TerminalRunRequest(BaseModel):
    command: str
    timeout_sec: Optional[int] = None


class SpawnSubagentRequest(BaseModel):
    name: str
    role: str
    prompt: str
    workspace_mode: str = "inherit"


def create_app() -> FastAPI:
    """Build and configure Antimatter FastAPI application."""
    settings = get_settings()
    workspace_root = settings.workspace_dir.resolve()

    fs_manager = FileSystemManager(workspace_root)
    terminal_sandbox = TerminalSandbox(workspace_root, max_timeout_sec=settings.max_exec_timeout_sec)
    artifact_manager = ArtifactManager(workspace_root / ".antimatter" / "artifacts")
    supervisor = SubagentSupervisor(workspace_root)
    llm_client = LocalLLMClient(settings)
    model_hub = DualModelHub(settings)
    job_queue = SqliteJobQueue(workspace_root / ".antimatter" / "jobs.db")
    background_worker = BackgroundWorker(
        queue=job_queue,
        workspace_dir=workspace_root,
        llm_client=llm_client,
        settings=settings,
    )
    mcp_clients: list = []

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        mcp_clients.extend(await start_mcp_servers(settings.mcp_servers))
        try:
            yield
        finally:
            background_worker.stop()
            job_queue.close()
            await stop_mcp_servers(mcp_clients)
            mcp_clients.clear()

    # Multi-Agent Relay & VRAM Arbiter Mesh
    vram_arbiter = VRAMArbiter(
        total_vram_mb=settings.max_vram_mb, vram_headroom_mb=settings.vram_headroom_mb
    )
    event_bus = AgentEventBus()
    relay_engine = SpecialistRelayEngine(arbiter=vram_arbiter, event_bus=event_bus, llm_client=llm_client)

    steering_sp = SteeringSpecialist(event_bus=event_bus)
    vision_sp = VisionFrameInspector()
    media_sp = ComfyUIMediaEngine(output_dir=workspace_root / "artifacts" / "media")
    critic_sp = CodeCriticSpecialist()
    fuzzer = GameQAFuzzer(steering=steering_sp, vision=vision_sp, critic=critic_sp, event_bus=event_bus)

    relay_engine.register_specialist(SpecialistDomain.STEERING, steering_sp.handle_relay_baton)
    relay_engine.register_specialist(SpecialistDomain.VISION, vision_sp.handle_relay_baton)
    relay_engine.register_specialist(SpecialistDomain.MEDIA, media_sp.handle_relay_baton)
    relay_engine.register_specialist(SpecialistDomain.CRITIC_TESTER, critic_sp.handle_relay_baton)
    relay_engine.register_specialist(SpecialistDomain.DEEP_REASONING, critic_sp.handle_relay_baton)

    app = FastAPI(
        title="Antimatter Sovereign Engine API",
        version=settings.version,
        lifespan=lifespan,
        description="Local offline API for Code Intelligence, Inference, and Autonomous Agent Runtime",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------------
    # 1. SYSTEM & HEALTH
    # ------------------------------------------------------------------------
    @app.get("/health")
    async def health_check():
        llm_health = await llm_client.check_health()
        return {
            "status": "ok",
            "app_name": settings.app_name,
            "version": settings.version,
            "profile": settings.profile.value,
            "backend": settings.llm_backend.value,
            "offline": True,
            "llm": llm_health,
        }

    # ------------------------------------------------------------------------
    # 2. CODE INTELLIGENCE & AST
    # ------------------------------------------------------------------------
    @app.post("/index")
    async def index_workspace(req: IndexRequest):
        ws = Path(req.workspace_dir or settings.workspace_dir).resolve()
        service = CodeIntelligenceService(workspace_dir=ws)
        stats = service.index_workspace(force=req.force)
        return {"status": "indexed", "stats": stats}

    @app.get("/search")
    async def search_code(q: str = Query(..., description="Semantic search query"), limit: int = 5):
        service = CodeIntelligenceService()
        results = service.semantic_search(query=q, limit=limit)
        return {
            "query": q,
            "count": len(results),
            "results": [
                {
                    "file_path": r.chunk.file_path,
                    "name": r.chunk.name,
                    "start_line": r.chunk.start_line,
                    "end_line": r.chunk.end_line,
                    "content": r.chunk.content,
                    "score": r.score,
                    "distance": r.distance,
                }
                for r in results
            ],
        }

    @app.get("/symbols")
    async def get_symbols(file_path: str = Query(..., description="File path relative to workspace")):
        service = CodeIntelligenceService()
        hierarchy = service.get_symbol_hierarchy(file_path)
        return {"file_path": file_path, "symbols": [s.model_dump() for s in hierarchy]}

    @app.get("/diagnostics")
    async def get_diagnostics(file_path: str = Query(..., description="File path")):
        service = CodeIntelligenceService()
        diags = await service.get_diagnostics(file_path)
        return {"file_path": file_path, "diagnostics": [d.model_dump() for d in diags]}

    # ------------------------------------------------------------------------
    # 3. CURSOR-STYLE INLINE AUTOCOMPLETE (FIM)
    # ------------------------------------------------------------------------
    @app.post("/autocomplete")
    async def inline_autocomplete(req: AutocompleteRequest):
        """Perform Fill-In-the-Middle (FIM) tab completion using local model."""
        autocomplete_model = model_hub.route_model(TaskKind.AUTOCOMPLETE)
        prompt = (
            f"<｜fim begin｜>{req.prefix}<｜fim hole｜>{req.suffix}<｜fim end｜>"
            if "qwen" in autocomplete_model.lower()
            else f"<PRE> {req.prefix} <SUF>{req.suffix} <MID>"
        )

        messages = [
            ChatMessage(
                role=ChatRole.USER,
                content=f"Complete the code at the cursor position without extra conversation:\n{prompt}",
            )
        ]

        text_parts = []
        async for chunk in llm_client.stream_chat(
            messages=messages,
            model=autocomplete_model,
            temperature=0.1,
        ):
            if chunk.delta_text:
                text_parts.append(chunk.delta_text)

        completion = "".join(text_parts).strip("\n\r`")
        return {"completion": completion}

    @app.post("/patch/speculative")
    async def speculative_patch(req: SpeculativePatchRequest):
        """Draft a Python patch with the fast model and AST-validate it before it is trusted."""
        candidate = await model_hub.generate_speculative_patch(req.prompt, syntax_check=req.syntax_check)
        return candidate.model_dump()

    @app.get("/mcp/tools")
    async def list_mcp_tools():
        return {
            "servers": [c.server_name for c in mcp_clients],
            "tools": [f"{c.server_name}_{t.get('name')}" for c in mcp_clients for t in c._discovered_tools],
        }

    # ------------------------------------------------------------------------
    # 4. WORKSPACE & FILE OPERATIONS
    # ------------------------------------------------------------------------
    @app.get("/files")
    def list_files(subpath: str = ""):
        return {"entries": fs_manager.list_dir(subpath)}

    @app.get("/file/read")
    def read_file(path: str, start_line: Optional[int] = None, end_line: Optional[int] = None):
        content = fs_manager.read_file(path, start_line=start_line, end_line=end_line)
        return {"path": path, "content": content}

    @app.post("/file/write")
    def write_file(req: FileWriteRequest):
        bytes_written = fs_manager.write_atomic(req.path, req.content, checkpoint_id=req.checkpoint_id)
        return {"status": "ok", "path": req.path, "bytes_written": bytes_written}

    # ------------------------------------------------------------------------
    # 5. SANDBOXED TERMINAL RUNNER
    # ------------------------------------------------------------------------
    @app.post("/terminal/execute")
    async def execute_terminal(req: TerminalRunRequest):
        result = await terminal_sandbox.execute(req.command, timeout_sec=req.timeout_sec)
        return result.model_dump()

    # ------------------------------------------------------------------------
    # 6. AUTONOMOUS AGENT REACT LOOP
    # ------------------------------------------------------------------------
    @app.post("/agent/run")
    async def run_agent(req: ChatRequest):
        ws = Path(req.workspace_dir or settings.workspace_dir).resolve()
        registry = build_default_tool_registry(ws)
        for client in mcp_clients:
            client.register_tools_into_registry(registry)
        agent = AgentReActLoop(
            workspace_dir=ws, max_steps=req.max_steps, tool_registry=registry, model_hub=model_hub
        )
        trajectory = await agent.run(task=req.task)
        return trajectory.model_dump()

    @app.post("/swarm/run")
    async def run_swarm(req: SwarmRunRequest):
        ws = workspace_root
        orchestrator = SwarmOrchestrator(
            workspace_dir=ws,
            llm_client=llm_client,
            max_retries=req.max_retries,
        )
        trajectory = await orchestrator.run(
            goal=req.goal,
            target_file=req.target_file,
            test_file=req.test_file,
            test_command=req.test_command,
        )
        return trajectory.model_dump()

    # ------------------------------------------------------------------------
    # 7. SUBAGENT SUPERVISOR & TELEMETRY
    # ------------------------------------------------------------------------
    @app.get("/subagents")
    async def list_subagents():
        return {"subagents": [s.model_dump() for s in supervisor.list_subagents()]}

    @app.post("/subagents/spawn")
    async def spawn_subagent(req: SpawnSubagentRequest):
        mode = WorkspaceMode.BRANCH if req.workspace_mode == "branch" else WorkspaceMode.INHERIT
        spec = SubagentSpec(
            name=req.name,
            role=req.role,
            prompt=req.prompt,
            workspace_mode=mode,
        )
        worker = supervisor.spawn(spec)
        return {"status": "spawned", "id": worker.id, "workspace_mode": mode.value}

    @app.post("/subagents/kill")
    async def kill_subagent(subagent_id: str = Query(...)):
        success, msg = supervisor.kill_subagent(subagent_id)
        return {"status": "killed" if success else "failed", "message": msg}

    # ------------------------------------------------------------------------
    # 8. ARTIFACTS & CANVAS
    # ------------------------------------------------------------------------
    @app.get("/artifacts")
    def list_artifacts():
        return {"artifacts": [a.model_dump() for a in artifact_manager.list_artifacts()]}

    @app.get("/artifacts/{artifact_id}")
    def get_artifact(artifact_id: str):
        art = artifact_manager.get_artifact(artifact_id)
        if not art:
            raise HTTPException(status_code=404, detail="Artifact not found")
        return art.model_dump()

    @app.get("/artifacts/{artifact_id}/html", response_class=HTMLResponse)
    def view_artifact_html(artifact_id: str):
        art = artifact_manager.get_artifact(artifact_id)
        if not art:
            raise HTTPException(status_code=404, detail="Artifact not found")
        return HTMLResponse(content=ArtifactRenderer.render_to_html(art))

    # ------------------------------------------------------------------------
    # 9. DESIGN LAB & 3D STAGING TELEMETRY
    # ------------------------------------------------------------------------
    @app.get("/staging/scenarios")
    def list_staging_scenarios():
        """Scans docs/dashboard/design_lab/testing/ and reports active proving grounds."""
        testing_dir = Path("docs/dashboard/design_lab/testing")
        scenarios = []
        if testing_dir.exists():
            for folder in sorted(testing_dir.iterdir()):
                if folder.is_dir():
                    proofs = [f.name for f in folder.glob("*.png")] + [f.name for f in folder.glob("*.obj")]
                    scenarios.append({
                        "id": folder.name,
                        "path": str(folder),
                        "has_readme": (folder / "README.md").exists(),
                        "proof_count": len(proofs),
                        "proof_files": proofs,
                    })
        return {"status": "ok", "scenarios": scenarios}

    # ------------------------------------------------------------------------
    # 10. MULTI-AGENT RELAY & VRAM ARBITER TELEMETRY
    # ------------------------------------------------------------------------
    @app.get("/relay/status")
    def get_relay_status():
        return {
            "vram": vram_arbiter.get_status(),
            "specialists": [d.value for d in SpecialistDomain],
        }

    @app.post("/relay/consult")
    async def consult_specialist(req: RelayConsultRequest):
        try:
            domain = SpecialistDomain(req.domain.lower())
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid domain '{req.domain}'")

        baton = RelayBaton(
            baton_id=f"api-relay-{int(time.time()*1000)}",
            caller_id=req.caller_id,
            domain=domain,
            prompt=req.prompt,
            context_data=req.context_data,
        )
        res = await relay_engine.consult(baton)
        return res.model_dump()

    @app.post("/fuzz/run")
    async def run_fuzzing(req: FuzzRunRequest):
        report = await fuzzer.run_fuzzing_session(session_id=req.session_id, num_ticks=req.num_ticks)
        return report.model_dump()

    # ------------------------------------------------------------------------
    # 11. ZERO-CLOUD-TOKEN BACKGROUND WORKER QUEUE & DAEMON
    # ------------------------------------------------------------------------
    @app.get("/worker/status")
    def get_worker_status():
        return background_worker.get_status()

    @app.get("/worker/jobs")
    def list_worker_jobs(status: Optional[str] = None, limit: int = 50):
        try:
            job_status = JobStatus(status) if status else None
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid job status '{status}'")
        jobs = job_queue.list_jobs(status=job_status, limit=limit)
        return {"jobs": [j.model_dump() for j in jobs]}

    @app.post("/worker/jobs")
    def enqueue_worker_job(req: WorkerEnqueueRequest):
        job = job_queue.enqueue(
            name=req.name,
            kind=req.kind,
            payload=req.payload,
            priority=req.priority,
            tokens_saved_estimate=req.tokens_saved_estimate,
        )
        return job.model_dump()

    @app.post("/worker/jobs/{job_id}/cancel")
    def cancel_worker_job(job_id: str):
        job = job_queue.cancel_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        return job.model_dump()

    @app.post("/worker/pause")
    def pause_worker(req: Optional[WorkerPauseRequest] = None):
        reason = req.reason if req else "Paused manually via UI/API"
        background_worker.pause(reason=reason)
        return background_worker.get_status()

    @app.post("/worker/resume")
    def resume_worker():
        background_worker.resume()
        return background_worker.get_status()

    @app.post("/worker/run-once")
    async def run_worker_once():
        job = await background_worker.run_once()
        return {
            "executed": job is not None,
            "job": job.model_dump() if job else None,
            "status": background_worker.get_status(),
        }

    @app.post("/worker/report")
    def create_worker_report(req: Optional[WorkerReportRequest] = None):
        since_hours = req.since_hours if req else 24.0
        write_to_ws = req.write_to_workspace if req else False
        out_path = (workspace_root / ".antimatter" / "daily_summary.md") if write_to_ws else None
        markdown = background_worker.generate_daily_summary(output_path=out_path, since_hours=since_hours)
        return {
            "markdown": markdown,
            "written_to": str(out_path) if out_path else None,
        }

    # ------------------------------------------------------------------------
    # 12. 3D ASSET STUDIO (BLENDER BPY & ASSET BUNDLES)
    # ------------------------------------------------------------------------
    @app.get("/assets3d")
    def list_assets_3d():
        blender_exe = find_blender_executable()
        assets = list_generated_3d_assets(workspace_root)
        return {
            "blender_available": blender_exe is not None,
            "blender_path": str(blender_exe) if blender_exe else None,
            "assets": assets,
        }

    @app.get("/assets3d/{asset_id}/file/{filename}")
    def get_asset_3d_file(asset_id: str, filename: str):
        assets_root = (workspace_root / "assets_3d").resolve()
        target = (assets_root / asset_id / filename).resolve()
        try:
            target.relative_to(assets_root)
        except ValueError:
            raise HTTPException(status_code=403, detail="Invalid asset file path")
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail=f"Asset file '{filename}' not found")
        return FileResponse(target)

    @app.post("/assets3d/open")
    def open_asset_in_blender(req: AssetOpenRequest):
        assets_root = (workspace_root / "assets_3d").resolve()
        blend_file = (assets_root / req.asset_id / "model.blend").resolve()
        try:
            blend_file.relative_to(assets_root)
        except ValueError:
            raise HTTPException(status_code=403, detail="Invalid asset ID")
        if not blend_file.exists():
            raise HTTPException(status_code=404, detail=f"model.blend not found for '{req.asset_id}'")
        launched = launch_blender_with_file(blend_file)
        if not launched:
            raise HTTPException(status_code=503, detail="Blender executable unavailable")
        return {"status": "launched", "asset_id": req.asset_id, "path": str(blend_file)}

    return app


app = create_app()
