"""Tests for Project Antimatter's stdio JSON-RPC 2.0 MCP Server (`antimatter/mcp_server.py`)."""

import asyncio
import json
from pathlib import Path
import sys
import pytest

from antimatter.mcp_server import AntimatterMCPServer, MCP_PROTOCOL_VERSION


@pytest.mark.asyncio
async def test_mcp_server_initialize_list_and_worker_tools(tmp_path: Path):
    sample_py = tmp_path / "physics.py"
    sample_py.write_text(
        "class VoxelSolver:\n"
        "    def step(self, dt: float) -> float:\n"
        "        return dt * 0.5\n",
        encoding="utf-8",
    )

    server = AntimatterMCPServer(workspace_dir=tmp_path, db_path=tmp_path / "jobs.db")
    try:
        # 1. Initialize handshake
        init_resp = await server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init_resp is not None
        assert init_resp["result"]["protocolVersion"] == MCP_PROTOCOL_VERSION
        assert init_resp["result"]["serverInfo"]["name"] == "antimatter-mcp"

        # 2. Initialized notification returns None
        notif_resp = await server.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"})
        assert notif_resp is None

        # 3. tools/list contains compact 7B tool catalog
        list_resp = await server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert list_resp is not None
        tool_names = {t["name"] for t in list_resp["result"]["tools"]}
        assert {
            "search_code",
            "find_symbol",
            "get_symbol_outline",
            "index_workspace",
            "enqueue_job",
            "enqueue_3d_asset_job",
            "worker_status",
            "get_job_result",
            "cancel_job",
            "list_3d_assets",
        }.issubset(tool_names)

        # 4. Call get_symbol_outline
        outline_resp = await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "get_symbol_outline", "arguments": {"path": "physics.py"}},
            }
        )
        assert outline_resp is not None
        assert outline_resp["result"]["isError"] is False
        outline_data = json.loads(outline_resp["result"]["content"][0]["text"])
        assert outline_data["symbols"][0]["name"] == "VoxelSolver"

        # 5. Enqueue regular job + 3D asset job + check worker_status + get_job_result
        enq_resp = await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "enqueue_job",
                    "arguments": {
                        "name": "Run Unit Checks",
                        "kind": "deterministic_cmd",
                        "command": "python -V",
                        "priority": 10,
                    },
                },
            }
        )
        assert enq_resp is not None
        job_data = json.loads(enq_resp["result"]["content"][0]["text"])
        assert job_data["status"] == "pending"

        enq_3d = await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "enqueue_3d_asset_job",
                    "arguments": {"name": "Stylized Crate", "prompt": "Wooden sci-fi supply crate"},
                },
            }
        )
        assert enq_3d is not None
        job3d_data = json.loads(enq_3d["result"]["content"][0]["text"])
        assert job3d_data["kind"] == "asset_3d_gen"

        res_resp = await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "get_job_result", "arguments": {"job_id": job_data["id"]}},
            }
        )
        assert res_resp is not None
        assert json.loads(res_resp["result"]["content"][0]["text"])["name"] == "Run Unit Checks"

        assets_resp = await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": "list_3d_assets", "arguments": {}},
            }
        )
        assert assets_resp is not None
        assets_data = json.loads(assets_resp["result"]["content"][0]["text"])
        assert "generated_assets" in assets_data and "staging_scenarios" in assets_data
    finally:
        server.close()


@pytest.mark.asyncio
async def test_mcp_server_stdio_subprocess_handshake(tmp_path: Path):
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "antimatter.cli",
        "mcp-serve",
        "--workspace",
        str(tmp_path),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        req1 = json.dumps({"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": {}}) + "\n"
        req2 = json.dumps({"jsonrpc": "2.0", "id": 11, "method": "tools/list"}) + "\n"
        proc.stdin.write((req1 + req2).encode("utf-8"))
        await proc.stdin.drain()
        proc.stdin.close()

        line1 = await asyncio.wait_for(proc.stdout.readline(), timeout=10.0)
        line2 = await asyncio.wait_for(proc.stdout.readline(), timeout=10.0)
        resp1 = json.loads(line1.decode("utf-8"))
        resp2 = json.loads(line2.decode("utf-8"))
        assert resp1["id"] == 10
        assert resp1["result"]["serverInfo"]["name"] == "antimatter-mcp"
        assert resp2["id"] == 11
        assert len(resp2["result"]["tools"]) >= 10
    finally:
        if proc.returncode is None:
            proc.terminate()
            await proc.wait()
