import {
  ArtifactMeta,
  BackgroundJob,
  CommandResult,
  Diagnostic,
  JobKind,
  SystemHealth,
  SubagentTelemetry,
  WorkspaceEntry,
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

  async listFiles(subpath = ""): Promise<WorkspaceEntry[]> {
    const res = await fetch(`${BASE_URL}/files?subpath=${encodeURIComponent(subpath)}`);
    if (!res.ok) throw new Error("Failed to list files");
    const data = await res.json();
    return data.entries;
  },

  async readFile(path: string): Promise<string> {
    const res = await fetch(`${BASE_URL}/file/read?path=${encodeURIComponent(path)}`);
    if (!res.ok) throw new Error(`Failed to read file: ${path}`);
    const data = await res.json();
    return data.content;
  },

  async getDiagnostics(path: string): Promise<Diagnostic[]> {
    try {
      const res = await fetch(`${BASE_URL}/context/diagnostics?path=${encodeURIComponent(path)}`);
      if (!res.ok) return [];
      const data = await res.json();
      return data.diagnostics || [];
    } catch {
      return [];
    }
  },

  async writeFile(path: string, content: string): Promise<number> {
    const res = await fetch(`${BASE_URL}/file/write`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path, content }),
    });
    if (!res.ok) throw new Error("Failed to write file");
    const data = await res.json();
    return data.bytes_written;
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

  async getAutocomplete(prefix: string, suffix: string, filePath?: string): Promise<string> {
    try {
      const res = await fetch(`${BASE_URL}/autocomplete`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prefix, suffix, file_path: filePath }),
      });
      if (!res.ok) return "";
      const data = await res.json();
      return data.completion || "";
    } catch {
      return "";
    }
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
};
