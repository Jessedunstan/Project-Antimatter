import React, { useEffect, useState } from "react";
import {
  Box,
  ExternalLink,
  Layers,
  Plus,
  RefreshCw,
  Sparkles,
} from "lucide-react";
import { api } from "../services/api";
import { Asset3DBundle, StagingScenario } from "../types";

export const Studio3DPane: React.FC = () => {
  const [assets, setAssets] = useState<Asset3DBundle[]>([]);
  const [scenarios, setScenarios] = useState<StagingScenario[]>([]);
  const [blenderAvailable, setBlenderAvailable] = useState(false);
  const [loading, setLoading] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  // Enqueue form
  const [assetName, setAssetName] = useState("");
  const [prompt, setPrompt] = useState("");
  const [mode, setMode] = useState<
    "bpy_procedural" | "mpfb2_character" | "neural_image_to_3d"
  >("bpy_procedural");

  const refresh = async () => {
    setLoading(true);
    try {
      const [aRes, sRes] = await Promise.all([
        api.list3DAssets(),
        api.listStagingScenarios(),
      ]);
      setAssets(aRes.assets);
      setBlenderAvailable(aRes.blender_available);
      setScenarios(sRes);
    } catch (e) {
      console.warn("3D Studio refresh failed", e);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    refresh();
  }, []);

  const handleQueue3D = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!assetName.trim() || !prompt.trim()) return;
    setStatusMsg("Queuing AFK 3D asset generation job...");
    try {
      const job = await api.enqueueWorkerJob({
        name: assetName.trim(),
        kind: "asset_3d_gen",
        payload: { prompt: prompt.trim(), mode },
        priority: 30,
      });
      setStatusMsg(
        `Queued job ${job.id}. Run it from the Worker tab or let the daemon process it AFK.`
      );
      setAssetName("");
      setPrompt("");
    } catch (err: any) {
      setStatusMsg(`Failed to queue 3D job: ${err?.message || err}`);
    }
  };

  const handleOpenInBlender = async (assetId: string) => {
    try {
      await api.open3DAssetInBlender(assetId);
      setStatusMsg(`Launched Blender with '${assetId}/model.blend'.`);
    } catch (err: any) {
      setStatusMsg(`Could not open Blender: ${err?.message || err}`);
    }
  };

  return (
    <div className="flex-1 flex flex-col bg-[#121316] text-slate-200 overflow-y-auto p-5 space-y-5">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#262932] pb-4">
        <div>
          <div className="flex items-center space-x-2.5">
            <Box size={18} className="text-purple-400" />
            <h2 className="text-base font-bold text-white tracking-wide">
              Antimatter 3D Asset & Character Studio
            </h2>
            <span
              className={`px-2 py-0.5 text-[10px] font-semibold rounded-full border ${
                blenderAvailable
                  ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/30"
                  : "bg-amber-500/15 text-amber-300 border-amber-500/30"
              }`}
            >
              {blenderAvailable ? "Blender Headless Ready" : "Python Fallback Mode"}
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            Queue zero-cloud-token AFK 3D builds (.blend, .glb, .obj, preview.png) and open them directly in Blender to sculpt or refine.
          </p>
        </div>

        <button
          onClick={refresh}
          className="p-1.5 rounded bg-[#1e212a] hover:bg-[#282c38] border border-[#323644] text-slate-300"
          title="Refresh 3D Gallery"
        >
          <RefreshCw size={14} className={loading ? "animate-spin" : ""} />
        </button>
      </div>

      {/* Queue New 3D Job */}
      <form
        onSubmit={handleQueue3D}
        className="bg-[#181a20] border border-[#272a34] rounded-lg p-4 space-y-3 text-xs"
      >
        <div className="text-[11px] font-bold uppercase tracking-wider text-slate-400 flex items-center">
          <Sparkles size={13} className="mr-1.5 text-purple-400" /> Queue AFK 3D Asset or Character Build
        </div>
        <div className="grid grid-cols-1 md:grid-cols-12 gap-2.5">
          <input
            type="text"
            placeholder="Asset Name (e.g. Sci-Fi Crate)"
            value={assetName}
            onChange={(e) => setAssetName(e.target.value)}
            className="md:col-span-3 bg-[#111318] border border-[#2d313d] rounded px-2.5 py-1.5 text-white focus:outline-none focus:border-purple-500"
          />
          <select
            value={mode}
            onChange={(e) => setMode(e.target.value as any)}
            className="md:col-span-3 bg-[#111318] border border-[#2d313d] rounded px-2.5 py-1.5 text-white focus:outline-none focus:border-purple-500"
          >
            <option value="bpy_procedural">Blender bpy Procedural (0 VRAM)</option>
            <option value="mpfb2_character">Character Bust / MPFB2 Base</option>
            <option value="neural_image_to_3d">Concept -&gt; 3D Prop (Queued)</option>
          </select>
          <input
            type="text"
            placeholder="Describe prop or character (e.g. Stylized robot bust with chamfer visor)"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            className="md:col-span-5 bg-[#111318] border border-[#2d313d] rounded px-2.5 py-1.5 text-white focus:outline-none focus:border-purple-500"
          />
          <button
            type="submit"
            className="md:col-span-1 flex items-center justify-center bg-purple-600 hover:bg-purple-500 text-white font-semibold rounded px-3 py-1.5"
          >
            <Plus size={14} className="mr-1" /> Queue
          </button>
        </div>
        {statusMsg && <div className="text-[11px] text-blue-300">{statusMsg}</div>}
      </form>

      {/* Generated 3D Asset Bundles */}
      <div className="space-y-2.5">
        <div className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
          Generated Asset Bundles ({assets.length})
        </div>
        {assets.length === 0 ? (
          <div className="bg-[#181a20] border border-[#272a34] rounded-lg p-6 text-center text-xs text-slate-500 italic">
            No generated assets yet. Queue a 3D job above and run it via the Worker dashboard.
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4 text-xs">
            {assets.map((asset) => {
              const hasPreview = asset.files.includes("preview.png");
              const hasBlend = asset.files.includes("model.blend");
              return (
                <div
                  key={asset.asset_id}
                  className="bg-[#181a20] border border-[#272a34] rounded-lg overflow-hidden flex flex-col"
                >
                  {hasPreview ? (
                    <img
                      src={api.get3DAssetFileUrl(asset.asset_id, "preview.png")}
                      alt={asset.prompt}
                      className="w-full h-40 object-cover bg-[#0f1115]"
                    />
                  ) : (
                    <div className="w-full h-32 bg-[#0f1115] flex items-center justify-center text-slate-600">
                      <Box size={28} />
                    </div>
                  )}
                  <div className="p-3 space-y-2 flex-1 flex flex-col justify-between">
                    <div>
                      <div className="font-semibold text-white truncate">
                        {asset.asset_id}
                      </div>
                      <div className="text-[11px] text-slate-400 line-clamp-2 mt-0.5">
                        {asset.prompt}
                      </div>
                      <div className="text-[10px] text-slate-500 mt-1">
                        {asset.generator} | {asset.vertices ?? 0} verts /{" "}
                        {asset.faces ?? 0} faces
                      </div>
                    </div>

                    <div className="flex items-center justify-between pt-2 border-t border-[#252833]">
                      <span className="text-[10px] text-slate-400 truncate">
                        {asset.files.join(", ")}
                      </span>
                      {hasBlend && (
                        <button
                          onClick={() => handleOpenInBlender(asset.asset_id)}
                          className="shrink-0 ml-2 flex items-center space-x-1 px-2 py-1 rounded bg-orange-600/20 hover:bg-orange-600/35 text-orange-300 border border-orange-500/30 text-[10px] font-semibold"
                        >
                          <ExternalLink size={11} />
                          <span>Edit in Blender</span>
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Design Lab Staging Proving Grounds */}
      <div className="space-y-2">
        <div className="text-[11px] font-bold uppercase tracking-wider text-slate-400 flex items-center">
          <Layers size={12} className="mr-1.5 text-blue-400" /> Staging 3D Proving Grounds ({scenarios.length})
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3 text-xs">
          {scenarios.map((sc) => (
            <div
              key={sc.id}
              className="bg-[#181a20] border border-[#272a34] rounded-lg p-3"
            >
              <div className="font-semibold text-white">{sc.id}</div>
              <div className="text-[10px] text-slate-400 mt-0.5">
                {sc.proof_count} proof files ({sc.path})
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
