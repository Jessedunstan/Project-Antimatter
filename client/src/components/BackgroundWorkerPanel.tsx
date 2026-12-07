import React, { useEffect, useState } from "react";
import {
  Activity,
  Cpu,
  FileText,
  Pause,
  Play,
  Plus,
  RefreshCw,
  Trash2,
  Zap,
} from "lucide-react";
import { api } from "../services/api";
import { BackgroundJob, JobKind, WorkerState, WorkerStatus } from "../types";

const STATE_BADGES: Record<
  WorkerState,
  { label: string; dot: string; pill: string }
> = {
  idle: {
    label: "IDLE / READY",
    dot: "bg-emerald-400",
    pill: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  },
  running: {
    label: "RUNNING JOB",
    dot: "bg-blue-400 animate-pulse",
    pill: "bg-blue-500/15 text-blue-300 border-blue-500/30",
  },
  paused_gpu: {
    label: "PAUSED (GPU BUSY)",
    dot: "bg-amber-400",
    pill: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  },
  paused_manual: {
    label: "PAUSED (MANUAL)",
    dot: "bg-amber-400",
    pill: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  },
  error: {
    label: "ERROR",
    dot: "bg-red-500",
    pill: "bg-red-500/15 text-red-300 border-red-500/30",
  },
};

async function syncTauriTray(status: WorkerStatus): Promise<void> {
  try {
    const { invoke } = await import("@tauri-apps/api/core");
    const tooltip = `${status.state.toUpperCase()} | Pending: ${
      status.queue.counts.pending ?? 0
    } | Saved: ${status.queue.tokens_saved_estimate} tokens`;
    await invoke("set_tray_status", { state: status.state, tooltip });
  } catch {
    // Running inside standard browser (not Tauri desktop shell)
  }
}

export const BackgroundWorkerPanel: React.FC = () => {
  const [status, setStatus] = useState<WorkerStatus | null>(null);
  const [jobs, setJobs] = useState<BackgroundJob[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [summaryMd, setSummaryMd] = useState<string>("");
  const [loading, setLoading] = useState(false);
  const [busyAction, setBusyAction] = useState(false);

  // Enqueue form state
  const [jobName, setJobName] = useState("");
  const [jobKind, setJobKind] = useState<JobKind>("deterministic_cmd");
  const [jobInput, setJobInput] = useState("");
  const [jobPriority, setJobPriority] = useState(50);

  const refresh = async () => {
    setLoading(true);
    try {
      const [st, jb] = await Promise.all([
        api.getWorkerStatus(),
        api.listWorkerJobs(undefined, 50),
      ]);
      setStatus(st);
      setJobs(jb);
      void syncTauriTray(st);
    } catch (e) {
      console.warn("Worker refresh failed", e);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, 3000);
    return () => clearInterval(timer);
  }, []);

  const handleEnqueue = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!jobName.trim() || !jobInput.trim()) return;
    setBusyAction(true);
    try {
      const payload =
        jobKind === "deterministic_cmd"
          ? { command: jobInput.trim() }
          : { prompt: jobInput.trim() };
      await api.enqueueWorkerJob({
        name: jobName.trim(),
        kind: jobKind,
        payload,
        priority: jobPriority,
      });
      setJobName("");
      setJobInput("");
      await refresh();
    } finally {
      setBusyAction(false);
    }
  };

  const handleTogglePause = async () => {
    if (!status) return;
    setBusyAction(true);
    try {
      if (status.manual_paused) {
        await api.resumeWorker();
      } else {
        await api.pauseWorker("Paused via Dashboard");
      }
      await refresh();
    } finally {
      setBusyAction(false);
    }
  };

  const handleRunOnce = async () => {
    setBusyAction(true);
    try {
      await api.runWorkerOnce();
      await refresh();
    } finally {
      setBusyAction(false);
    }
  };

  const handleReport = async () => {
    setBusyAction(true);
    try {
      const rep = await api.generateWorkerReport(24, true);
      setSummaryMd(rep.markdown);
    } finally {
      setBusyAction(false);
    }
  };

  const badge = STATE_BADGES[status?.state ?? "idle"];
  const vramPct =
    status && status.gpu.available && status.gpu.vram_total_mb > 0
      ? Math.min(
          100,
          Math.round((status.gpu.vram_used_mb / status.gpu.vram_total_mb) * 100)
        )
      : 0;
  const selectedJob = jobs.find((j) => j.id === selectedJobId) || jobs[0] || null;

  return (
    <div className="flex-1 flex flex-col bg-[#121316] text-slate-200 overflow-y-auto p-5 space-y-5">
      {/* Header & Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#262932] pb-4">
        <div className="space-y-1">
          <div className="flex items-center space-x-2.5">
            <Activity size={18} className="text-blue-400" />
            <h2 className="text-base font-bold text-white tracking-wide">
              Zero-Cloud-Token Background Worker
            </h2>
            <span
              className={`inline-flex items-center space-x-1.5 px-2.5 py-0.5 text-[11px] font-semibold rounded-full border ${badge.pill}`}
            >
              <span className={`w-2 h-2 rounded-full ${badge.dot}`} />
              <span>{badge.label}</span>
            </span>
          </div>
          {status?.pause_reason && (
            <p className="text-xs text-amber-300/90">
              Pause Reason: {status.pause_reason}
            </p>
          )}
        </div>

        <div className="flex items-center space-x-2 text-xs">
          <button
            onClick={handleTogglePause}
            disabled={busyAction || !status}
            className="flex items-center space-x-1.5 px-3 py-1.5 rounded bg-[#1e212a] hover:bg-[#282c38] border border-[#323644] text-white"
          >
            {status?.manual_paused ? (
              <>
                <Play size={13} className="text-emerald-400" />
                <span>Resume</span>
              </>
            ) : (
              <>
                <Pause size={13} className="text-amber-400" />
                <span>Pause</span>
              </>
            )}
          </button>

          <button
            onClick={handleRunOnce}
            disabled={busyAction}
            className="flex items-center space-x-1.5 px-3 py-1.5 rounded bg-blue-600 hover:bg-blue-500 text-white font-medium"
          >
            <Zap size={13} />
            <span>Run Next Job</span>
          </button>

          <button
            onClick={handleReport}
            disabled={busyAction}
            className="flex items-center space-x-1.5 px-3 py-1.5 rounded bg-[#1e212a] hover:bg-[#282c38] border border-[#323644] text-white"
          >
            <FileText size={13} className="text-purple-400" />
            <span>Wake-Up Report</span>
          </button>

          <button
            onClick={refresh}
            className="p-1.5 rounded bg-[#1e212a] hover:bg-[#282c38] border border-[#323644] text-slate-300"
            title="Refresh Queue"
          >
            <RefreshCw size={14} className={loading ? "animate-spin" : ""} />
          </button>
        </div>
      </div>

      {/* Telemetry Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
        <div className="bg-[#181a20] border border-[#272a34] rounded-lg p-3.5 space-y-2">
          <div className="flex items-center justify-between text-slate-400 uppercase text-[10px] font-bold">
            <span className="flex items-center">
              <Cpu size={12} className="mr-1.5 text-purple-400" /> GPU Guard
            </span>
            <span>
              {status?.gpu.available
                ? `${status.gpu.utilization_pct.toFixed(0)}% Util`
                : "No GPU"}
            </span>
          </div>
          <div className="text-sm font-semibold text-white">
            {status?.gpu.available
              ? `${status.gpu.vram_used_mb} / ${status.gpu.vram_total_mb} MB VRAM`
              : "Telemetry Unavailable"}
          </div>
          <div className="w-full h-1.5 bg-[#252833] rounded overflow-hidden">
            <div
              className={`h-full transition-all ${
                status?.gpu_paused ? "bg-amber-400" : "bg-emerald-400"
              }`}
              style={{ width: `${vramPct}%` }}
            />
          </div>
          <div className="text-[11px] text-slate-400 truncate">
            {status?.gpu.busy_processes?.length
              ? `Busy 3D: ${status.gpu.busy_processes.join(", ")}`
              : status?.gpu_pause_reason || "Headroom clear for local LLM"}
          </div>
        </div>

        <div className="bg-[#181a20] border border-[#272a34] rounded-lg p-3.5 space-y-1.5">
          <div className="text-slate-400 uppercase text-[10px] font-bold">
            Queue Breakdown
          </div>
          <div className="grid grid-cols-3 gap-2 pt-1">
            <div>
              <div className="text-lg font-bold text-amber-300">
                {status?.queue.counts.pending ?? 0}
              </div>
              <div className="text-[10px] text-slate-400">Pending</div>
            </div>
            <div>
              <div className="text-lg font-bold text-emerald-400">
                {status?.queue.counts.completed ?? 0}
              </div>
              <div className="text-[10px] text-slate-400">Completed</div>
            </div>
            <div>
              <div className="text-lg font-bold text-red-400">
                {status?.queue.counts.failed ?? 0}
              </div>
              <div className="text-[10px] text-slate-400">Failed</div>
            </div>
          </div>
        </div>

        <div className="bg-[#181a20] border border-[#272a34] rounded-lg p-3.5 space-y-1.5">
          <div className="text-slate-400 uppercase text-[10px] font-bold">
            Cloud Tokens Saved
          </div>
          <div className="text-2xl font-bold text-emerald-400">
            {(status?.queue.tokens_saved_estimate ?? 0).toLocaleString()}
          </div>
          <div className="text-[11px] text-slate-400">
            100% local deterministic + Ollama/llama.cpp execution
          </div>
        </div>
      </div>

      {/* Enqueue Form */}
      <form
        onSubmit={handleEnqueue}
        className="bg-[#181a20] border border-[#272a34] rounded-lg p-4 space-y-3 text-xs"
      >
        <div className="text-[11px] font-bold uppercase tracking-wider text-slate-400 flex items-center">
          <Plus size={13} className="mr-1.5 text-blue-400" /> Enqueue Zero-Cloud-Token Job
        </div>
        <div className="grid grid-cols-1 md:grid-cols-12 gap-2.5">
          <input
            type="text"
            placeholder="Job Name (e.g. Run Physics Suite)"
            value={jobName}
            onChange={(e) => setJobName(e.target.value)}
            className="md:col-span-3 bg-[#111318] border border-[#2d313d] rounded px-2.5 py-1.5 text-white focus:outline-none focus:border-blue-500"
          />
          <select
            value={jobKind}
            onChange={(e) => setJobKind(e.target.value as JobKind)}
            className="md:col-span-3 bg-[#111318] border border-[#2d313d] rounded px-2.5 py-1.5 text-white focus:outline-none focus:border-blue-500"
          >
            <option value="deterministic_cmd">Layer A: Deterministic Cmd (0 tokens)</option>
            <option value="local_llm_task">Layer B: Local LLM Task</option>
            <option value="vlm_audit">Layer B: Local VLM Audit</option>
          </select>
          <input
            type="text"
            placeholder={
              jobKind === "deterministic_cmd"
                ? "Command (e.g. pytest -q)"
                : "Prompt for local Ollama/llama.cpp"
            }
            value={jobInput}
            onChange={(e) => setJobInput(e.target.value)}
            className="md:col-span-4 bg-[#111318] border border-[#2d313d] rounded px-2.5 py-1.5 text-white focus:outline-none focus:border-blue-500"
          />
          <input
            type="number"
            min={1}
            max={999}
            value={jobPriority}
            onChange={(e) => setJobPriority(Number(e.target.value) || 100)}
            className="md:col-span-1 bg-[#111318] border border-[#2d313d] rounded px-2 py-1.5 text-white text-center"
            title="Priority (lower runs first)"
          />
          <button
            type="submit"
            disabled={busyAction}
            className="md:col-span-1 bg-emerald-600 hover:bg-emerald-500 text-white font-semibold rounded px-3 py-1.5"
          >
            Add
          </button>
        </div>
      </form>

      {/* Queue List + Selected Output */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 text-xs flex-1 min-h-[220px]">
        <div className="bg-[#181a20] border border-[#272a34] rounded-lg p-3 overflow-y-auto max-h-80">
          <div className="text-[11px] font-bold uppercase tracking-wider text-slate-400 mb-2">
            Queued & Recent Jobs ({jobs.length})
          </div>
          <div className="space-y-1.5">
            {jobs.map((job) => (
              <div
                key={job.id}
                onClick={() => setSelectedJobId(job.id)}
                className={`p-2.5 rounded border cursor-pointer flex items-center justify-between ${
                  selectedJob?.id === job.id
                    ? "bg-blue-600/15 border-blue-500/40"
                    : "bg-[#13151b] border-[#252833] hover:border-[#373c4d]"
                }`}
              >
                <div className="min-w-0 pr-2">
                  <div className="font-semibold text-white truncate">{job.name}</div>
                  <div className="text-[10px] text-slate-400">
                    {job.kind} | prio {job.priority} | saved {job.tokens_saved_estimate} tokens
                  </div>
                </div>
                <div className="flex items-center space-x-2 shrink-0">
                  <span className="px-2 py-0.5 rounded bg-[#232734] text-[10px] font-mono uppercase">
                    {job.status}
                  </span>
                  {job.status === "pending" && (
                    <button
                      onClick={(ev) => {
                        ev.stopPropagation();
                        void api.cancelWorkerJob(job.id).then(refresh);
                      }}
                      className="text-slate-400 hover:text-red-400 p-1"
                      title="Cancel Job"
                    >
                      <Trash2 size={12} />
                    </button>
                  )}
                </div>
              </div>
            ))}
            {jobs.length === 0 && (
              <div className="text-slate-500 italic py-6 text-center">
                No jobs in SQLite queue yet.
              </div>
            )}
          </div>
        </div>

        <div className="bg-[#181a20] border border-[#272a34] rounded-lg p-3 overflow-y-auto max-h-80">
          <div className="text-[11px] font-bold uppercase tracking-wider text-slate-400 mb-2">
            {summaryMd
              ? "Wake-Up Daily Summary Report"
              : selectedJob
              ? `Job Log: ${selectedJob.name}`
              : "Job Output Log"}
          </div>
          <pre className="text-[11px] font-mono text-slate-300 whitespace-pre-wrap break-words bg-[#111318] p-2.5 rounded border border-[#222530]">
            {summaryMd ||
              selectedJob?.output_log ||
              selectedJob?.error_message ||
              "Select a job to inspect output logs or click 'Wake-Up Report'."}
          </pre>
        </div>
      </div>
    </div>
  );
};
