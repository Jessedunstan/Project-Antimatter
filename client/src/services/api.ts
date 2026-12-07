import {
  ArtifactMeta,
  Asset3DBundle,
  BackgroundJob,
  CommandResult,
  JobKind,
  StagingScenario,
  SystemHealth,
  SubagentTelemetry,
  AgentTrajectory,
  SwarmTrajectory,
  WorkerStatus,
} from "../types";

const BASE_URL = "http://127.0.0.1:8000";

export const api = {
  async getHealth(): Promise<SystemHealth> {
    const res = await fetch(`${BASE_URL}/health`);
    if (!res.ok) throw new Error(`Health check failed: ${res.statusText}`);
    return res.json();
  },

  async runTerminal(command: string): Promise<CommandResult> {
    const res = await fetch(`${BASE_URL}/terminal/execute`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ command }),
    });
    if (!res.ok) throw new Error("Terminal execution failed");
    return res.json();
  },

  async runAgent(task: string, maxSteps = 15): Promise<AgentTrajectory> {
    const res = await fetch(`${BASE_URL}/agent/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ task, max_steps: maxSteps }),
    });
    if (!res.ok) throw new Error("Agent run failed");
    return res.json();
  },

  async runSwarm(params: {
    goal: string;
    target_file: string;
    test_file?: string;
    test_command?: string;
  }): Promise<SwarmTrajectory> {
    const res = await fetch(`${BASE_URL}/swarm/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    });
    if (!res.ok) throw new Error("Swarm run failed");
    return res.json();
  },

  async listSubagents(): Promise<SubagentTelemetry[]> {
    const res = await fetch(`${BASE_URL}/subagents`);
    if (!res.ok) return [];
    const data = await res.json();
    return data.subagents;
  },

  async listArtifacts(): Promise<ArtifactMeta[]> {
    const res = await fetch(`${BASE_URL}/artifacts`);
    if (!res.ok) return [];
    const data = await res.json();
    return data.artifacts;
  },

  getArtifactHtmlUrl(id: string): string {
    return `${BASE_URL}/artifacts/${id}/html`;
  },

  async getWorkerStatus(): Promise<WorkerStatus> {
    const res = await fetch(`${BASE_URL}/worker/status`);
    if (!res.ok) throw new Error("Failed to fetch worker status");
    return res.json();
  },

  async listWorkerJobs(status?: string, limit = 50): Promise<BackgroundJob[]> {
    const query = new URLSearchParams({ limit: String(limit) });
    if (status) query.set("status", status);
    const res = await fetch(`${BASE_URL}/worker/jobs?${query.toString()}`);
    if (!res.ok) throw new Error("Failed to list worker jobs");
    const data = await res.json();
    return data.jobs;
  },

  async enqueueWorkerJob(params: {
    name: string;
    kind: JobKind;
    payload: Record<string, any>;
    priority?: number;
  }): Promise<BackgroundJob> {
    const res = await fetch(`${BASE_URL}/worker/jobs`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    });
    if (!res.ok) throw new Error("Failed to enqueue job");
    return res.json();
  },

  async cancelWorkerJob(jobId: string): Promise<BackgroundJob> {
    const res = await fetch(`${BASE_URL}/worker/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: "POST",
    });
    if (!res.ok) throw new Error("Failed to cancel job");
    return res.json();
  },

  async pauseWorker(reason = "Paused via UI"): Promise<WorkerStatus> {
    const res = await fetch(`${BASE_URL}/worker/pause`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reason }),
    });
    if (!res.ok) throw new Error("Failed to pause worker");
    return res.json();
  },

  async resumeWorker(): Promise<WorkerStatus> {
    const res = await fetch(`${BASE_URL}/worker/resume`, { method: "POST" });
    if (!res.ok) throw new Error("Failed to resume worker");
    return res.json();
  },

  async runWorkerOnce(): Promise<{ executed: boolean; job: BackgroundJob | null; status: WorkerStatus }> {
    const res = await fetch(`${BASE_URL}/worker/run-once`, { method: "POST" });
    if (!res.ok) throw new Error("Failed to trigger worker run-once");
    return res.json();
  },

  async generateWorkerReport(sinceHours = 24, writeToWorkspace = true): Promise<{ markdown: string; written_to?: string | null }> {
    const res = await fetch(`${BASE_URL}/worker/report`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ since_hours: sinceHours, write_to_workspace: writeToWorkspace }),
    });
    if (!res.ok) throw new Error("Failed to generate worker report");
    return res.json();
  },

  async list3DAssets(): Promise<{ blender_available: boolean; blender_path: string | null; assets: Asset3DBundle[] }> {
    const res = await fetch(`${BASE_URL}/assets3d`);
    if (!res.ok) throw new Error("Failed to list 3D assets");
    return res.json();
  },

  get3DAssetFileUrl(assetId: string, filename: string): string {
    return `${BASE_URL}/assets3d/${encodeURIComponent(assetId)}/file/${encodeURIComponent(filename)}`;
  },

  async open3DAssetInBlender(assetId: string): Promise<void> {
    const res = await fetch(`${BASE_URL}/assets3d/open`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ asset_id: assetId }),
    });
    if (!res.ok) {
      const detail = await res.text();
      throw new Error(detail || "Failed to open asset in Blender");
    }
  },

  async listStagingScenarios(): Promise<StagingScenario[]> {
    const res = await fetch(`${BASE_URL}/staging/scenarios`);
    if (!res.ok) return [];
    const data = await res.json();
    return data.scenarios || [];
  },
};
