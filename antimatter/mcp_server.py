"""Real Stdio MCP Server (JSON-RPC 2.0) for Project Antimatter.

Exposes compact, 7B-friendly tools for Code Intelligence, Zero-Cloud-Token Background
Worker management, and AFK 3D Asset Generation so VSCodium + Roo Code (or Antigravity /
OpenHands) can invoke Antimatter directly over newline-delimited JSON-RPC 2.0 stdio.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Optional

from antimatter.context.service import CodeIntelligenceService
from antimatter.core.config import get_settings
from antimatter.worker.models import JobKind
from antimatter.worker.queue import SqliteJobQueue
from antimatter.worker.runner import BackgroundWorker

MCP_PROTOCOL_VERSION = "2024-11-05"

logger = logging.getLogger(__name__)


def _redirect_logging_to_stderr() -> None:
    """Ensure all Python logging goes to stderr so stdout carries only JSON-RPC frames."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    stderr_handler = logging.StreamHandler(sys.stderr)
    stderr_handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    root.addHandler(stderr_handler)


class AntimatterMCPServer:
    """Stdio JSON-RPC 2.0 Model Context Protocol server for Antimatter."""

    def __init__(self, workspace_dir: Optional[Path] = None, db_path: Optional[Path] = None):
        settings = get_settings()
        self.workspace_dir = (workspace_dir or settings.workspace_dir).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        resolved_db = db_path if db_path is not None else (self.workspace_dir / ".antimatter" / "jobs.db")
        self.queue = SqliteJobQueue(resolved_db)
        self.worker = BackgroundWorker(
            queue=self.queue,
            workspace_dir=self.workspace_dir,
            settings=settings,
        )
        self._code_intel: Optional[CodeIntelligenceService] = None
        self._tools: Dict[str, Dict[str, Any]] = self._build_tool_catalog()

    def _get_code_intel(self) -> CodeIntelligenceService:
        if self._code_intel is None:
            self._code_intel = CodeIntelligenceService(
                workspace_dir=self.workspace_dir,
                db_path=self.workspace_dir / ".antimatter" / "code_index.db",
            )
        return self._code_intel

    def _build_tool_catalog(self) -> Dict[str, Dict[str, Any]]:
        return {
            "search_code": {
                "description": "Semantically search the workspace codebase via local sqlite-vec embeddings.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Natural language or symbol query"},
                        "limit": {"type": "integer", "default": 5},
                        "file_filter": {"type": "string"},
                    },
                    "required": ["query"],
                },
                "handler": self._tool_search_code,
            },
            "find_symbol": {
                "description": "Find AST symbol definitions matching name across the workspace.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "kind": {"type": "string"},
                        "file_path": {"type": "string"},
                        "limit": {"type": "integer", "default": 20},
                    },
                    "required": ["name"],
                },
                "handler": self._tool_find_symbol,
            },
            "get_symbol_outline": {
                "description": "Return nested class/function/method AST outline for a file.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative or workspace file path"},
                    },
                    "required": ["path"],
                },
                "handler": self._tool_get_symbol_outline,
            },
            "index_workspace": {
                "description": "Incrementally index workspace files with Tree-sitter + sqlite-vec.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "force": {"type": "boolean", "default": False},
                    },
                },
                "handler": self._tool_index_workspace,
            },
            "enqueue_job": {
                "description": "Enqueue a zero-cloud-token background worker job (Layer A script or Layer B local LLM).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "kind": {
                            "type": "string",
                            "enum": ["deterministic_cmd", "local_llm_task", "vlm_audit"],
                            "default": "deterministic_cmd",
                        },
                        "command": {"type": "string", "description": "Shell command for deterministic_cmd"},
                        "prompt": {"type": "string", "description": "Prompt for local_llm_task / vlm_audit"},
                        "priority": {"type": "integer", "default": 100},
                    },
                    "required": ["name"],
                },
                "handler": self._tool_enqueue_job,
            },
            "enqueue_3d_asset_job": {
                "description": "Queue an AFK 3D asset/character generation job outputting .blend, .glb, .obj, and preview.png.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "prompt": {"type": "string", "description": "3D asset or character description"},
                        "mode": {
                            "type": "string",
                            "enum": ["bpy_procedural", "mpfb2_character", "neural_image_to_3d", "sdf_fallback"],
                            "default": "bpy_procedural",
                        },
                        "priority": {"type": "integer", "default": 100},
                    },
                    "required": ["name", "prompt"],
                },
                "handler": self._tool_enqueue_3d_asset_job,
            },
            "worker_status": {
                "description": "Return live background worker state, GPU telemetry, and recent queued jobs.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "limit": {"type": "integer", "default": 10},
                    },
                },
                "handler": self._tool_worker_status,
            },
            "get_job_result": {
                "description": "Fetch full status, output logs, and errors for a background worker job ID.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "job_id": {"type": "string"},
                    },
                    "required": ["job_id"],
                },
                "handler": self._tool_get_job_result,
            },
            "cancel_job": {
                "description": "Cancel a pending or running background worker job.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "job_id": {"type": "string"},
                    },
                    "required": ["job_id"],
                },
                "handler": self._tool_cancel_job,
            },
            "list_3d_assets": {
                "description": "List generated 3D asset bundles in workspace/assets_3d and staging 3D scenarios.",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                },
                "handler": self._tool_list_3d_assets,
            },
        }

    # ---------------------------------------------------------------------
    # Tool Handlers
    # ---------------------------------------------------------------------

    def _tool_search_code(
        self, query: str, limit: int = 5, file_filter: Optional[str] = None
    ) -> Dict[str, Any]:
        results = self._get_code_intel().semantic_search(
            query=query, limit=int(limit), file_filter=file_filter
        )
        return {
            "matches": [
                {
                    "file_path": r.chunk.file_path,
                    "name": r.chunk.name,
                    "start_line": r.chunk.start_line,
                    "end_line": r.chunk.end_line,
                    "score": round(r.score, 4),
                    "content": r.chunk.content,
                }
                for r in results
            ]
        }

    def _tool_find_symbol(
        self,
        name: str,
        kind: Optional[str] = None,
        file_path: Optional[str] = None,
        limit: int = 20,
    ) -> Dict[str, Any]:
        symbols = self._get_code_intel().find_symbols(
            name_query=name, kind=kind, file_path=file_path, limit=int(limit)
        )
        return {
            "symbols": [
                {
                    "name": s.name,
                    "kind": s.kind.value,
                    "file_path": s.file_path,
                    "start_line": s.start_line,
                    "end_line": s.end_line,
                    "signature": s.signature,
                }
                for s in symbols
            ]
        }

    def _tool_get_symbol_outline(self, path: str) -> Dict[str, Any]:
        hierarchy = self._get_code_intel().get_symbol_hierarchy(path)

        def _dump(sym: Any) -> Dict[str, Any]:
            return {
                "name": sym.name,
                "kind": sym.kind.value,
                "start_line": sym.start_line,
                "end_line": sym.end_line,
                "children": [_dump(c) for c in sym.children],
            }

        return {"path": path, "symbols": [_dump(h) for h in hierarchy]}

    def _tool_index_workspace(self, force: bool = False) -> Dict[str, Any]:
        return self._get_code_intel().index_workspace(force=bool(force))

    def _tool_enqueue_job(
        self,
        name: str,
        kind: str = "deterministic_cmd",
        command: str = "",
        prompt: str = "",
        priority: int = 100,
    ) -> Dict[str, Any]:
        payload = {"command": command} if kind == JobKind.DETERMINISTIC_CMD.value else {"prompt": prompt}
        job = self.queue.enqueue(
            name=name,
            kind=kind,
            payload=payload,
            priority=int(priority),
        )
        return job.model_dump()

    def _tool_enqueue_3d_asset_job(
        self,
        name: str,
        prompt: str,
        mode: str = "bpy_procedural",
        priority: int = 100,
    ) -> Dict[str, Any]:
        job = self.queue.enqueue(
            name=name,
            kind=JobKind.ASSET_3D_GEN,
            payload={"prompt": prompt, "mode": mode},
            priority=int(priority),
            tokens_saved_estimate=8000,
        )
        return job.model_dump()

    def _tool_worker_status(self, limit: int = 10) -> Dict[str, Any]:
        status = self.worker.get_status()
        status["recent_jobs"] = [j.model_dump() for j in self.queue.list_jobs(limit=int(limit))]
        return status

    def _tool_get_job_result(self, job_id: str) -> Dict[str, Any]:
        job = self.queue.get_job(job_id)
        if not job:
            raise ValueError(f"Job '{job_id}' not found")
        return job.model_dump()

    def _tool_cancel_job(self, job_id: str) -> Dict[str, Any]:
        job = self.queue.cancel_job(job_id)
        if not job:
            raise ValueError(f"Job '{job_id}' not found")
        return job.model_dump()

    def _tool_list_3d_assets(self) -> Dict[str, Any]:
        generated: List[Dict[str, Any]] = []
        assets_dir = self.workspace_dir / "assets_3d"
        if assets_dir.exists():
            for folder in sorted(assets_dir.iterdir(), reverse=True):
                if not folder.is_dir():
                    continue
                manifest_path = folder / "manifest.json"
                if manifest_path.exists():
                    try:
                        data = json.loads(manifest_path.read_text(encoding="utf-8"))
                        data.setdefault("asset_id", folder.name)
                        generated.append(data)
                        continue
                    except Exception:
                        pass
                files = sorted(f.name for f in folder.iterdir() if f.is_file())
                generated.append({"asset_id": folder.name, "files": files})

        staging_dir = self.workspace_dir / "docs" / "dashboard" / "design_lab" / "testing"
        if not staging_dir.exists():
            staging_dir = Path("docs/dashboard/design_lab/testing")
        scenarios: List[Dict[str, Any]] = []
        if staging_dir.exists():
            for folder in sorted(staging_dir.iterdir()):
                if folder.is_dir():
                    files = sorted(
                        f.name for f in folder.iterdir() if f.is_file() and f.suffix.lower() in (".png", ".obj", ".glb")
                    )
                    scenarios.append({"id": folder.name, "files": files})

        return {"generated_assets": generated, "staging_scenarios": scenarios}

    # ---------------------------------------------------------------------
    # JSON-RPC 2.0 Dispatcher
    # ---------------------------------------------------------------------

    async def handle_request(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process one incoming JSON-RPC 2.0 request or notification."""
        msg_id = message.get("id")
        method = message.get("method", "")
        params = message.get("params") or {}

        if method == "notifications/initialized" or msg_id is None:
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "antimatter-mcp", "version": "0.1.0"},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

        if method == "tools/list":
            tools_payload = [
                {
                    "name": name,
                    "description": spec["description"],
                    "inputSchema": spec["inputSchema"],
                }
                for name, spec in self._tools.items()
            ]
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": tools_payload}}

        if method == "tools/call":
            tool_name = params.get("name", "")
            arguments = params.get("arguments") or {}
            spec = self._tools.get(tool_name)
            if not spec:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32601, "message": f"Unknown tool: '{tool_name}'"},
                }

            handler: Callable[..., Any] = spec["handler"]
            try:
                res = handler(**arguments)
                if asyncio.iscoroutine(res):
                    res = await res
                text_payload = json.dumps(res, indent=2, default=str)
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": text_payload}],
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: '{method}'"},
        }

    async def run_stdio(self) -> None:
        """Serve newline-delimited JSON-RPC 2.0 MCP frames over stdin/stdout."""
        _redirect_logging_to_stderr()
        loop = asyncio.get_running_loop()

        try:
            while True:
                raw_line = await loop.run_in_executor(None, sys.stdin.buffer.readline)
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue

                try:
                    req = json.loads(line)
                except json.JSONDecodeError as exc:
                    err_frame = {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": f"Parse error: {exc}"},
                    }
                    sys.stdout.buffer.write((json.dumps(err_frame) + "\n").encode("utf-8"))
                    sys.stdout.buffer.flush()
                    continue

                resp = await self.handle_request(req)
                if resp is not None:
                    sys.stdout.buffer.write((json.dumps(resp) + "\n").encode("utf-8"))
                    sys.stdout.buffer.flush()
        finally:
            self.close()

    def close(self) -> None:
        """Release SQLite and vector handles cleanly."""
        self.queue.close()
        if self._code_intel is not None:
            try:
                self._code_intel.vector_store.close()
            except Exception:
                pass
