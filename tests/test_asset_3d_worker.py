"""Tests for Antimatter AFK 3D Asset Pipeline (JobKind.ASSET_3D_GEN + Headless Blender bpy + /assets3d API)."""

from pathlib import Path
from fastapi.testclient import TestClient
import pytest

from antimatter.api.app import create_app
from antimatter.brain.client import LocalLLMClient
from antimatter.core.config import AntimatterSettings, LLMBackendType
from antimatter.worker import BackgroundWorker, GpuGuard, GpuTelemetry, JobKind, JobStatus, SqliteJobQueue
from antimatter.worker.blender_3d import find_blender_executable


@pytest.mark.asyncio
async def test_asset_3d_worker_generates_bundle(tmp_path: Path):
    queue = SqliteJobQueue(":memory:")
    guard = GpuGuard(probe_fn=lambda: GpuTelemetry(available=True, utilization_pct=5.0, vram_used_mb=500, vram_total_mb=8192))
    settings = AntimatterSettings(llm_backend=LLMBackendType.MOCK, workspace_dir=tmp_path)
    worker = BackgroundWorker(
        queue=queue,
        workspace_dir=tmp_path,
        gpu_guard=guard,
        llm_client=LocalLLMClient(settings),
        settings=settings,
        notifier=lambda _t, _m: False,
    )

    try:
        blender_exe = find_blender_executable()
        mode = "bpy_procedural" if blender_exe else "sdf_fallback"
        job = queue.enqueue(
            name="Stylized Crate",
            kind=JobKind.ASSET_3D_GEN,
            payload={"prompt": "Sci-fi cargo crate", "mode": mode},
            priority=10,
        )

        executed = await worker.run_once()
        assert executed is not None
        assert executed.id == job.id
        assert executed.status == JobStatus.COMPLETED, executed.error_message

        assets_dir = tmp_path / "assets_3d"
        bundles = [d for d in assets_dir.iterdir() if d.is_dir()]
        assert len(bundles) == 1
        bundle = bundles[0]

        assert (bundle / "manifest.json").exists()
        assert (bundle / "model.obj").exists()
        assert (bundle / "model.obj").stat().st_size > 20

        if blender_exe:
            assert (bundle / "model.blend").exists()
            assert (bundle / "model.blend").stat().st_size > 100
            assert (bundle / "model.glb").exists()
            assert (bundle / "model.glb").stat().st_size > 100
            assert (bundle / "preview.png").exists()
            assert (bundle / "preview.png").stat().st_size > 100
    finally:
        queue.close()


def test_assets3d_api_listing_and_path_traversal_guard(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ANTIMATTER_WORKSPACE_DIR", str(tmp_path))
    monkeypatch.setenv("ANTIMATTER_LLM_BACKEND", "mock")
    import antimatter.core.config as cfg_mod
    cfg_mod._settings_instance = None

    bundle_dir = tmp_path / "assets_3d" / "job_demo_crate"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "manifest.json").write_text(
        '{"asset_id": "job_demo_crate", "prompt": "Demo Crate", "mode": "bpy_procedural", "generator": "blender", "vertices": 24, "faces": 12, "files": ["model.obj"]}',
        encoding="utf-8",
    )
    (bundle_dir / "model.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")

    app = create_app()
    with TestClient(app) as client:
        res = client.get("/assets3d")
        assert res.status_code == 200
        data = res.json()
        assert len(data["assets"]) == 1
        assert data["assets"][0]["asset_id"] == "job_demo_crate"

        file_res = client.get("/assets3d/job_demo_crate/file/model.obj")
        assert file_res.status_code == 200
        assert "v 0 0 0" in file_res.text

        # Path traversal attempt must fail with 403/404 (not 200)
        trav = client.get("/assets3d/..%2F..%2F/file/pyproject.toml")
        assert trav.status_code in (403, 404)

    cfg_mod._settings_instance = None
