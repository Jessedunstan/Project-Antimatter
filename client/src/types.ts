export type FileType = "file" | "directory";

export interface WorkspaceEntry {
  name: string;
  type: FileType;
  rel_path: string;
}

export interface Diagnostic {
  file_path: string;
  message: string;
  severity: number; // 1: Error, 2: Warning
  start_line: number;
  start_char: number;
  end_line: number;
  end_char: number;
}

export interface SubagentTelemetry {
  id: string;
  name: string;
  role: string;
  status: string;
  workspace_mode: string;
  has_error?: boolean;
}

export interface ArtifactMeta {
  id: string;
  title: string;
  summary: string;
  artifact_type: "markdown" | "html" | "mermaid" | "diff" | "svg";
  version: number;
  user_facing: boolean;
}

export interface CommandResult {
  exit_code: number;
  stdout: string;
  stderr: string;
  duration_ms: number;
  timed_out: boolean;
}

export interface ToolCallPayload {
  id: string;
  name: string;
  arguments: Record<string, any>;
}

export interface AgentStep {
  step_number: number;
  thought?: string;
  tool_calls: ToolCallPayload[];
  tool_results: Record<string, any>;
  timestamp: number;
}

export interface AgentTrajectory {
  task: string;
  status: "idle" | "thinking" | "executing_tool" | "completed" | "error";
  steps: AgentStep[];
  final_response?: string;
  error_message?: string;
}

export interface SwarmStep {
  stage: "scout" | "architect" | "coder" | "verifier" | "synthesis";
  status: "pending" | "running" | "passed" | "failed";
  summary: string;
  duration_sec: number;
  evidence?: Record<string, any>;
}

export interface SwarmTrajectory {
  task_id: string;
  user_goal: string;
  overall_status: "pending" | "running" | "passed" | "failed";
  stages: SwarmStep[];
  total_duration_sec: number;
  checkpoint_id?: string;
  final_report: string;
  retries_count: number;
}

export interface SystemHealth {
  status: string;
  app_name: string;
  version: string;
  profile: string;
  backend: string;
  offline: boolean;
  llm: {
    status: string;
    backend: string;
    models?: string[];
  };
}

export type WorkerState = "idle" | "running" | "paused_manual" | "paused_gpu" | "error";
export type JobKind = "deterministic_cmd" | "local_llm_task" | "vlm_audit" | "asset_3d_gen";
export type JobStatus = "pending" | "running" | "paused_gpu" | "completed" | "failed" | "cancelled";

export interface Asset3DBundle {
  asset_id: string;
  prompt: string;
  mode: string;
  generator: string;
  vertices?: number;
  faces?: number;
  files: string[];
  output_dir?: string;
}

export interface StagingScenario {
  id: string;
  path: string;
  has_readme: boolean;
  proof_count: number;
  proof_files: string[];
}

export interface GpuTelemetry {
  available: boolean;
  utilization_pct: number;
  vram_used_mb: number;
  vram_total_mb: number;
  busy_processes: string[];
}

export interface BackgroundJob {
  id: string;
  name: string;
  kind: JobKind;
  payload: Record<string, any>;
  status: JobStatus;
  priority: number;
  created_at: number;
  started_at?: number | null;
  finished_at?: number | null;
  output_log: string;
  error_message?: string | null;
  tokens_saved_estimate: number;
}

export interface WorkerStatus {
  state: WorkerState;
  pause_reason?: string | null;
  current_job_id?: string | null;
  manual_paused: boolean;
  gpu_paused: boolean;
  gpu_pause_reason: string;
  gpu: GpuTelemetry;
  queue: {
    counts: Record<string, number>;
    total_jobs: number;
    pending_llm_jobs: number;
    tokens_saved_estimate: number;
  };
}
