"""Tests for Antimatter's Zero-Cloud-Token Background Worker (SQLite Queue, GPU Guard, Runner, API)."""

from pathlib import Path
from fastapi.testclient import TestClient
import pytest

from antimatter.api.app import create_app
from antimatter.brain.client import LocalLLMClient
from antimatter.core.config import AntimatterSettings, LLMBackendType
from antimatter.worker import (
    BackgroundWorker,
    GpuGuard,
    GpuTelemetry,
    JobKind,
    JobStatus,
    SqliteJobQueue,
    WorkerState,
)


def test_sqlite_job_queue_priority_lifecycle_and_persistence(tmp_path: Path):
    db_path = tmp_path / "jobs.db"
    queue = SqliteJobQueue(db_path)

    low_prio = queue.enqueue("Low Priority Task", JobKind.DETERMINISTIC_CMD, {"command": "echo low"}, priority=200)
    high_prio = queue.enqueue("High Priority Task", JobKind.DETERMINISTIC_CMD, {"command": "echo high"}, priority=10)
    cancelled = queue.enqueue("Cancel Me", JobKind.LOCAL_LLM_TASK, {"prompt": "noop"}, priority=50)

    c_res = queue.cancel_job(cancelled.id)
    assert c_res is not None
    assert c_res.status == JobStatus.CANCELLED

    # Lower priority number claims first
    claimed1 = queue.claim_next()
    assert claimed1 is not None
    assert claimed1.id == high_prio.id
    assert claimed1.status == JobStatus.RUNNING

    queue.complete_job(claimed1.id, output_log="done high")

    # Fail and verify persistence across reopen
    claimed2 = queue.claim_next()
    assert claimed2 is not None
    assert claimed2.id == low_prio.id
    queue.fail_job(claimed2.id, error_message="exit 2", output_log="err output")
    queue.close()

    reopened = SqliteJobQueue(db_path)
    try:
        j1 = reopened.get_job(high_prio.id)
        j2 = reopened.get_job(low_prio.id)
        j3 = reopened.get_job(cancelled.id)
        assert j1 is not None and j1.status == JobStatus.COMPLETED and j1.output_log == "done high"
        assert j2 is not None and j2.status == JobStatus.FAILED and j2.error_message == "exit 2"
        assert j3 is not None and j3.status == JobStatus.CANCELLED
        stats = reopened.get_stats()
        assert stats["counts"]["completed"] == 1
        assert stats["counts"]["failed"] == 1
        assert stats["counts"]["cancelled"] == 1
    finally:
        reopened.close()


@pytest.mark.asyncio
async def test_worker_runs_layer_a_and_layer_b_with_gpu_auto_pause(tmp_path: Path):
    queue = SqliteJobQueue(":memory:")
    gpu_busy = True

    def probe() -> GpuTelemetry:
        if gpu_busy:
            return GpuTelemetry(
                available=True,
                utilization_pct=88.0,
                vram_used_mb=6200,
                vram_total_mb=8192,
                busy_processes=["blender.exe"],
            )
        return GpuTelemetry(available=True, utilization_pct=5.0, vram_used_mb=800, vram_total_mb=8192)

    guard = GpuGuard(probe_fn=probe)
    mock_settings = AntimatterSettings(llm_backend=LLMBackendType.MOCK, workspace_dir=tmp_path)
    worker = BackgroundWorker(
        queue=queue,
        workspace_dir=tmp_path,
        gpu_guard=guard,
        llm_client=LocalLLMClient(mock_settings),
        settings=mock_settings,
        notifier=lambda _t, _m: False,
    )

    llm_job = queue.enqueue(
        "Summarize Physics Doc",
        JobKind.LOCAL_LLM_TASK,
        {"prompt": "Summarize SDF collision math."},
        priority=10,
    )
    cmd_job = queue.enqueue(
        "Run Zero-Token Python Check",
        JobKind.DETERMINISTIC_CMD,
        {"command": 'python -c "print(\'layer_a_ok\')"'},
        priority=50,
    )

    # 1. With GPU busy (blender.exe), Layer A deterministic job STILL runs while Layer B stays PENDING
    ran1 = await worker.run_once()
    assert ran1 is not None
    assert ran1.id == cmd_job.id
    assert ran1.status == JobStatus.COMPLETED
    assert "layer_a_ok" in ran1.output_log

    # 2. Next run with GPU still busy must NOT claim Layer B LLM job -> worker enters PAUSED_GPU
    ran2 = await worker.run_once()
    assert ran2 is None
    assert worker.state == WorkerState.PAUSED_GPU
    pending_llm = queue.get_job(llm_job.id)
    assert pending_llm is not None and pending_llm.status == JobStatus.PENDING

    # 3. Free GPU -> Layer B local LLM job executes with 0 cloud tokens
    gpu_busy = False
    ran3 = await worker.run_once()
    assert ran3 is not None
    assert ran3.id == llm_job.id
    assert ran3.status == JobStatus.COMPLETED
    assert "Antimatter Mock Engine" in ran3.output_log
    assert worker.state == WorkerState.IDLE

    # 4. Daily Markdown summary report generation
    report_path = tmp_path / "daily_summary.md"
    summary_md = worker.generate_daily_summary(output_path=report_path, since_hours=24.0)
    assert report_path.exists()
    assert "Completed Jobs:** 2" in summary_md
    assert "Run Zero-Token Python Check" in summary_md
    assert "Summarize Physics Doc" in summary_md
    queue.close()


def test_worker_api_endpoints_end_to_end(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ANTIMATTER_WORKSPACE_DIR", str(tmp_path))
    monkeypatch.setenv("ANTIMATTER_LLM_BACKEND", "mock")
    # Reset singleton settings so test picks up isolated tmp workspace
    import antimatter.core.config as cfg_mod
    cfg_mod._settings_instance = None

    app = create_app()
    with TestClient(app) as client:
        enq = client.post(
            "/worker/jobs",
            json={
                "name": "API Deterministic Job",
                "kind": "deterministic_cmd",
                "payload": {"command": 'python -c "print(12345)"'},
                "priority": 10,
            },
        )
        assert enq.status_code == 200
        job_id = enq.json()["id"]

        st1 = client.get("/worker/status")
        assert st1.status_code == 200
        assert st1.json()["queue"]["counts"]["pending"] >= 1

        # Pause prevents run-once from executing
        p_res = client.post("/worker/pause", json={"reason": "test pause"})
        assert p_res.status_code == 200
        assert p_res.json()["state"] == "paused_manual"

        run_paused = client.post("/worker/run-once")
        assert run_paused.status_code == 200
        assert run_paused.json()["executed"] is False

        # Resume and run-once executes the deterministic job
        r_res = client.post("/worker/resume")
        assert r_res.status_code == 200
        run_active = client.post("/worker/run-once")
        assert run_active.status_code == 200
        assert run_active.json()["executed"] is True
        assert run_active.json()["job"]["id"] == job_id
        assert run_active.json()["job"]["status"] == "completed"

        jobs_res = client.get("/worker/jobs")
        assert jobs_res.status_code == 200
        assert any(j["id"] == job_id and "12345" in j["output_log"] for j in jobs_res.json()["jobs"])

        rep_res = client.post("/worker/report", json={"since_hours": 24.0, "write_to_workspace": True})
        assert rep_res.status_code == 200
        assert "API Deterministic Job" in rep_res.json()["markdown"]
        assert (tmp_path / ".antimatter" / "daily_summary.md").exists()

    cfg_mod._settings_instance = None
