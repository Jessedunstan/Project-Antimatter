import React, { useEffect, useState } from "react";
import { Sidebar } from "./components/Sidebar";
import { MonacoEditor } from "./components/MonacoEditor";
import { AgentChatPane } from "./components/AgentChatPane";
import { BackgroundWorkerPanel } from "./components/BackgroundWorkerPanel";
import { CanvasPane } from "./components/CanvasPane";
import { TerminalPane } from "./components/TerminalPane";
import { api } from "./services/api";

export const App: React.FC = () => {
  const [currentFile, setCurrentFile] = useState<string>("pyproject.toml");
  const [activeView, setActiveView] = useState<string>("editor");

  useEffect(() => {
    let unsubs: Array<() => void> = [];
    (async () => {
      try {
        const { listen } = await import("@tauri-apps/api/event");
        unsubs = await Promise.all([
          listen("worker-pause", () => void api.pauseWorker("Paused from Windows Tray")),
          listen("worker-resume", () => void api.resumeWorker()),
          listen("worker-open-dashboard", () => setActiveView("worker")),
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
      {/* Left Sovereign Navigation & File Explorer */}
      <Sidebar
        currentFile={currentFile}
        onSelectFile={(path) => {
          setCurrentFile(path);
          setActiveView("editor");
        }}
        activeView={activeView}
        onSelectView={setActiveView}
      />

      {/* Center Dynamic Surface */}
      <div className="flex-1 flex overflow-hidden">
        {activeView === "editor" && <MonacoEditor currentFile={currentFile} />}
        {activeView === "canvas" && <CanvasPane />}
        {activeView === "terminal" && <TerminalPane />}
        {activeView === "worker" && <BackgroundWorkerPanel />}
      </div>

      {/* Right Sovereign Agent ReAct Loop */}
      <AgentChatPane />
    </div>
  );
};
