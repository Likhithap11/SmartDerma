import React, { useState } from "react";
import {
  BarChart3,
  BookOpen,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Database,
  Download,
  Eye,
  GitCompare,
  Home,
  ScanSearch,
} from "lucide-react";
import { PageId } from "../types/smartderma";
import { downloadSmartDermaSourceZip } from "../utils/downloadZip";
import { BrandLogo } from "./BrandLogo";

interface SidebarProps {
  activePage: PageId;
  onNavigate: (page: PageId) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

const NAV_ITEMS: { id: PageId; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: "home", label: "Home", icon: Home },
  { id: "analyze", label: "Skin Image Analysis", icon: ScanSearch },
  { id: "explainable", label: "Explainable AI", icon: Eye },
  { id: "models", label: "Model Information", icon: Cpu },
  { id: "dataset", label: "Dataset Overview", icon: Database },
  { id: "performance", label: "Model Performance", icon: BarChart3 },
  { id: "comparison", label: "Comparative Analysis", icon: GitCompare },
  { id: "about", label: "About Project", icon: BookOpen },
];

export const Sidebar: React.FC<SidebarProps> = ({
  activePage,
  onNavigate,
  collapsed,
  onToggleCollapse,
  mobileOpen,
  onCloseMobile,
}) => {
  const [downloadingZip, setDownloadingZip] = useState(false);

  const handleSelect = (id: PageId) => {
    onNavigate(id);
    onCloseMobile();
  };

  const handleDownloadZip = async () => {
    setDownloadingZip(true);
    try {
      await downloadSmartDermaSourceZip();
    } finally {
      setDownloadingZip(false);
    }
  };

  return (
    <>
      {mobileOpen && (
        <div
          className="fixed inset-0 z-30 bg-navy-900/40 backdrop-blur-sm lg:hidden"
          onClick={onCloseMobile}
        />
      )}
      <aside
        className={`fixed inset-y-0 left-0 z-40 flex flex-col bg-white border-r border-sky-100 transition-all duration-200 lg:static ${
          collapsed ? "lg:w-20" : "lg:w-64"
        } ${mobileOpen ? "translate-x-0 w-64" : "-translate-x-full lg:translate-x-0"}`}
      >
        <div className="flex items-center justify-between px-4 py-4 border-b border-sky-100">
          <BrandLogo compact={collapsed} />
          <button
            type="button"
            onClick={onToggleCollapse}
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            className="hidden lg:inline-flex items-center justify-center rounded-lg p-1.5 text-slate-500 hover:bg-sky-50 hover:text-navy-800 transition"
          >
            {collapsed ? <ChevronRight className="h-4 w-4" /> : <ChevronLeft className="h-4 w-4" />}
          </button>
        </div>

        <nav className="flex-1 overflow-y-auto px-3 py-4 space-y-1" aria-label="Main Navigation">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
            const active = activePage === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => handleSelect(id)}
                title={collapsed ? label : undefined}
                className={`w-full flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition whitespace-nowrap ${
                  active
                    ? "bg-sky-600 text-white"
                    : "text-slate-600 hover:bg-sky-50 hover:text-navy-800"
                } ${collapsed ? "justify-center" : ""}`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                {!collapsed && <span className="truncate">{label}</span>}
              </button>
            );
          })}
        </nav>

        <div className="p-3 border-t border-sky-100 space-y-2">
          <button
            type="button"
            onClick={handleDownloadZip}
            disabled={downloadingZip}
            title="Download full source code (Frontend + FastAPI + ML scripts)"
            className={`w-full flex items-center gap-2 rounded-lg border border-sky-200 bg-sky-50 px-3 py-2 text-xs font-semibold text-navy-800 hover:bg-sky-100 transition whitespace-nowrap ${
              collapsed ? "justify-center" : "justify-center"
            }`}
          >
            <Download className="h-4 w-4 text-sky-600 shrink-0" />
            {!collapsed && <span>{downloadingZip ? "Packaging ZIP..." : "Download Source ZIP"}</span>}
          </button>
          {!collapsed && (
            <div className="px-1 text-[11px] text-slate-500 leading-snug">
              B.Tech CSE Major Project · ISIC 2018 Research Prototype
            </div>
          )}
        </div>
      </aside>
    </>
  );
};
