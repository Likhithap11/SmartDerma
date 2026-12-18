import React, { useState } from "react";
import { Menu, RefreshCw, Server, Settings2 } from "lucide-react";
import { useAnalysis } from "../context/AnalysisContext";
import { getApiBaseUrl, setApiBaseUrl } from "../services/api";
import { StatusBadge } from "./StatusBadge";

interface TopBarProps {
  onOpenMobileMenu: () => void;
  pageTitle: string;
}

export const TopBar: React.FC<TopBarProps> = ({ onOpenMobileMenu, pageTitle }) => {
  const { backendOnline, modelsStatus, statusLoading, refreshBackendStatus } = useAnalysis();
  const [showConfig, setShowConfig] = useState(false);
  const [urlInput, setUrlInput] = useState(getApiBaseUrl());

  const handleSaveUrl = async (e: React.FormEvent) => {
    e.preventDefault();
    setApiBaseUrl(urlInput);
    setShowConfig(false);
    await refreshBackendStatus();
  };

  return (
    <header className="sticky top-0 z-20 bg-white/95 backdrop-blur border-b border-sky-100 px-4 sm:px-6 py-3">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3 min-w-0">
          <button
            type="button"
            onClick={onOpenMobileMenu}
            aria-label="Open navigation menu"
            className="lg:hidden rounded-lg border border-sky-100 p-2 text-navy-800 hover:bg-sky-50"
          >
            <Menu className="h-5 w-5" />
          </button>
          <div className="min-w-0">
            <h1 className="text-base sm:text-lg font-bold text-navy-800 truncate">{pageTitle}</h1>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <StatusBadge
            label={statusLoading ? "Checking API..." : backendOnline ? "Backend Online" : "Backend Offline"}
            ok={backendOnline}
            loading={statusLoading}
          />
          <StatusBadge
            label={modelsStatus?.unet.available ? "U-Net Ready" : "U-Net: Model not available"}
            ok={Boolean(modelsStatus?.unet.available)}
            loading={statusLoading}
          />
          <StatusBadge
            label={modelsStatus?.classifier.available ? "ResNet50 Ready" : "ResNet50: Model not available"}
            ok={Boolean(modelsStatus?.classifier.available)}
            loading={statusLoading}
          />

          <button
            type="button"
            onClick={() => refreshBackendStatus()}
            title="Refresh backend and checkpoint status"
            aria-label="Refresh backend status"
            className="rounded-lg border border-sky-100 p-1.5 text-slate-600 hover:bg-sky-50 hover:text-navy-800 transition"
          >
            <RefreshCw className={`h-4 w-4 ${statusLoading ? "animate-spin" : ""}`} />
          </button>

          <button
            type="button"
            onClick={() => {
              setUrlInput(getApiBaseUrl());
              setShowConfig((prev) => !prev);
            }}
            title="Configure FastAPI Backend URL"
            className="inline-flex items-center gap-1.5 rounded-lg border border-sky-200 bg-sky-50 px-3 py-1.5 text-xs font-semibold text-navy-800 hover:bg-sky-100 transition whitespace-nowrap shrink-0"
          >
            <Settings2 className="h-3.5 w-3.5" />
            <span>Backend URL</span>
          </button>
        </div>
      </div>

      {showConfig && (
        <form
          onSubmit={handleSaveUrl}
          className="mt-3 flex flex-col sm:flex-row items-stretch sm:items-center gap-2 rounded-xl border border-sky-200 bg-medical-50 p-3"
        >
          <div className="flex items-center gap-2 text-xs font-semibold text-navy-800 shrink-0">
            <Server className="h-4 w-4 text-sky-600" />
            FastAPI Base URL:
          </div>
          <input
            type="url"
            value={urlInput}
            onChange={(e) => setUrlInput(e.target.value)}
            placeholder="http://localhost:8000"
            className="flex-1 rounded-lg border border-sky-200 bg-white px-3 py-1.5 text-xs font-mono text-slate-800 focus:outline-none focus:ring-2 focus:ring-sky-500"
          />
          <div className="flex gap-2">
            <button
              type="submit"
              className="rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-sky-700 whitespace-nowrap"
            >
              Apply & Test
            </button>
            <button
              type="button"
              onClick={() => setShowConfig(false)}
              className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50 whitespace-nowrap"
            >
              Cancel
            </button>
          </div>
        </form>
      )}
    </header>
  );
};
