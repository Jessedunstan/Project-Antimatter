import React, { useEffect, useState } from "react";
import {
  Activity,
  Bot,
  Box,
  Cpu,
  HardDrive,
  RefreshCw,
  CheckCircle2,
  PanelRightOpen,
  PanelRightClose,
} from "lucide-react";
import { api } from "../services/api";
import { SubagentTelemetry, SystemHealth, WorkerStatus } from "../types";

export type ControlView = "worker" | "studio3d" | "canvas" | "terminal";

interface SidebarProps {
  activeView: ControlView;
  onSelectView: (view: ControlView) => void;
  showAgentDrawer: boolean;
  onToggleAgentDrawer: () => void;
}

const VIEW_TABS: Array<{ id: ControlView; label: string }> = [
  { id: "worker", label: "Worker" },
  { id: "studio3d", label: "3D Studio" },
  { id: "canvas", label: "Canvas" },
  { id: "terminal", label: "Terminal" },
];

export const Sidebar: React.FC<SidebarProps> = ({
  activeView,
  onSelectView,
  showAgentDrawer,
  onToggleAgentDrawer,
}) => {
  const [subagents, setSubagents] = useState<SubagentTelemetry[]>([]);
  const [health, setHealth] = useState<SystemHealth | null>(null);
  const [workerStatus, setWorkerStatus] = useState<WorkerStatus | null>(null);
  const [blenderReady, setBlenderReady] = useState<boolean>(false);
  const [loading, setLoading] = useState(false);

  const refreshData = async () => {
    setLoading(true);
    try {
      const [s, h, w, a] = await Promise.all([
        api.listSubagents(),
        api.getHealth(),
        api.getWorkerStatus(),
        api.list3DAssets(),
      ]);
      setSubagents(s);
      setHealth(h);
      setWorkerStatus(w);
      setBlenderReady(a.blender_available);
    } catch (e) {
      console.warn("Failed fetching sidebar status", e);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    refreshData();
    const interval = setInterval(refreshData, 5000);
    return () => clearInterval(interval);
  }, []);

  return (
    <div className="w-64 bg-[#18191e] border-r border-[#2b2e37] flex flex-col h-full select-none text-xs">
      {/* App Header */}
      <div className="p-3 border-b border-[#2b2e37] flex items-center justify-between">
        <div className="flex items-center space-x-2">
          <div className="w-3 h-3 rounded-full bg-blue-500 animate-pulse" />
          <span className="font-bold text-sm tracking-wide text-white">ANTIMATTER</span>
        </div>
        <div className="flex items-center space-x-1">
          <button
            onClick={onToggleAgentDrawer}
            className="text-[#9da3ae] hover:text-white p-1 rounded hover:bg-[#252830]"
            title={showAgentDrawer ? "Hide Agent Drawer" : "Show Agent Drawer"}
          >
            {showAgentDrawer ? <PanelRightClose size={14} /> : <PanelRightOpen size={14} />}
          </button>
          <button
            onClick={refreshData}
            className="text-[#9da3ae] hover:text-white p-1 rounded hover:bg-[#252830]"
            title="Refresh Control Center"
          >
            <RefreshCw size={14} className={loading ? "animate-spin" : ""} />
          </button>
        </div>
      </div>

      {/* Navigation Views */}
      <div className="flex border-b border-[#2b2e37] bg-[#141518]">
        {VIEW_TABS.map((tab) => (
          <button
            key={tab.id}
            onClick={() => onSelectView(tab.id)}
            className={`flex-1 py-2 text-center uppercase tracking-wider font-semibold text-[10px] ${
              activeView === tab.id
                ? "text-blue-400 border-b-2 border-blue-500 bg-[#1e2026]"
                : "text-[#9da3ae] hover:text-white"
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {/* Companion Stack & Subagents */}
      <div className="flex-1 overflow-y-auto p-3 space-y-5">
        <div>
          <div className="text-[10px] font-bold text-[#64748b] uppercase tracking-wider mb-2 flex items-center">
            <Cpu size={12} className="mr-1.5" /> Companion Stack
          </div>
          <div className="space-y-1.5 text-[11px]">
            <div className="bg-[#20222a] border border-[#2d313b] rounded p-2 flex items-center justify-between">
              <span className="text-slate-300">Foreground IDE</span>
              <span className="text-blue-300 font-semibold">VSCodium + Roo</span>
            </div>
            <div className="bg-[#20222a] border border-[#2d313b] rounded p-2 flex items-center justify-between">
              <span className="text-slate-300">Local LLM</span>
              <span className="text-emerald-400 font-mono">
                {health?.llm?.status === "ok" ? health.backend : "offline"}
              </span>
            </div>
            <div className="bg-[#20222a] border border-[#2d313b] rounded p-2 flex items-center justify-between">
              <span className="flex items-center text-slate-300">
                <Box size={11} className="mr-1 text-purple-400" /> 3D Engine
              </span>
              <span className={blenderReady ? "text-emerald-400" : "text-amber-300"}>
                {blenderReady ? "Blender Ready" : "OBJ Fallback"}
              </span>
            </div>
          </div>
        </div>

        {/* Active Subagents */}
        <div>
          <div className="text-[10px] font-bold text-[#64748b] uppercase tracking-wider mb-1.5 flex items-center">
            <Bot size={12} className="mr-1.5" /> Active Subagents ({subagents.length})
          </div>
          <div className="space-y-1">
            {subagents.map((sub) => (
              <div
                key={sub.id}
                className="bg-[#20222a] border border-[#2d313b] rounded p-2 text-[11px]"
              >
                <div className="flex items-center justify-between font-semibold text-white">
                  <span>{sub.name}</span>
                  <span className="text-[9px] px-1.5 py-0.5 rounded bg-blue-500/20 text-blue-300 uppercase">
                    {sub.workspace_mode}
                  </span>
                </div>
                <div className="text-[#9da3ae] text-[10px] truncate mt-0.5">{sub.role}</div>
                <div className="flex items-center mt-1 text-[10px] text-emerald-400">
                  <CheckCircle2 size={10} className="mr-1" /> {sub.status}
                </div>
              </div>
            ))}
            {subagents.length === 0 && (
              <div className="text-[#64748b] italic py-1 text-[11px]">No active subagents</div>
            )}
          </div>
        </div>
      </div>

      {/* System & Worker Health Footer */}
      <div className="p-3 border-t border-[#2b2e37] bg-[#141518] text-[11px] space-y-1.5">
        <div className="flex items-center justify-between text-[#9da3ae]">
          <span className="flex items-center">
            <Activity size={12} className="mr-1 text-blue-400" /> Worker
          </span>
          <span className="font-mono text-white uppercase">
            {workerStatus?.state || "idle"}
          </span>
        </div>
        <div className="flex items-center justify-between text-[#9da3ae]">
          <span className="flex items-center">
            <HardDrive size={12} className="mr-1 text-emerald-400" /> Mode
          </span>
          <span className="text-emerald-400 font-semibold flex items-center">
            <CheckCircle2 size={10} className="mr-1" /> 100% Offline
          </span>
        </div>
      </div>
    </div>
  );
};
