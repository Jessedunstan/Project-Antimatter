import React, { useEffect, useState } from "react";
import { ControlView, Sidebar } from "./components/Sidebar";
import { AgentChatPane } from "./components/AgentChatPane";
import { BackgroundWorkerPanel } from "./components/BackgroundWorkerPanel";
import { CanvasPane } from "./components/CanvasPane";
import { Studio3DPane } from "./components/Studio3DPane";
import { TerminalPane } from "./components/TerminalPane";
import { api } from "./services/api";

export const App: React.FC = () => {
  const [activeView, setActiveView] = useState<ControlView>("worker");
  const [showAgentDrawer, setShowAgentDrawer] = useState<boolean>(false);

  useEffect(() => {
    let unsubs: Array<() => void> = [];
    (async () => {
      try {
        const { listen } = await import("@tauri-apps/api/event");
        unsubs = await Promise.all([
          listen("worker-pause", () => void api.pauseWorker("Paused from Windows Tray")),
          listen("worker-resume", () => void api.resumeWorker()),
          listen("worker-open-dashboard", () => setActiveView("worker")),
          listen("worker-open-studio3d", () => setActiveView("studio3d")),
        ]);
      } catch {
        // Browser mode without Tauri runtime
      }
    })();
    return () => {
      unsubs.forEach((u) => u());
    };
  }, []);

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[#121316] select-none">
      {/* Left Sovereign Control Center Navigation */}
      <Sidebar
        activeView={activeView}
        onSelectView={setActiveView}
        showAgentDrawer={showAgentDrawer}
        onToggleAgentDrawer={() => setShowAgentDrawer((v) => !v)}
      />

      {/* Center Dynamic Surface */}
      <div className="flex-1 flex overflow-hidden">
        {activeView === "worker" && <BackgroundWorkerPanel />}
        {activeView === "studio3d" && <Studio3DPane />}
        {activeView === "canvas" && <CanvasPane />}
        {activeView === "terminal" && <TerminalPane />}
      </div>

      {/* Optional Right Sovereign Agent Drawer */}
      {showAgentDrawer && <AgentChatPane />}
    </div>
  );
};
