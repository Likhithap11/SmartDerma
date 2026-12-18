import React, { useState } from "react";
import { Sidebar } from "./components/Sidebar";
import { TopBar } from "./components/TopBar";
import { AnalysisProvider } from "./context/AnalysisContext";
import { AboutProjectPage } from "./pages/AboutProjectPage";
import { AnalyzePage } from "./pages/AnalyzePage";
import { ComparativeAnalysisPage } from "./pages/ComparativeAnalysisPage";
import { DatasetOverviewPage } from "./pages/DatasetOverviewPage";
import { ExplainableAIPage } from "./pages/ExplainableAIPage";
import { HomePage } from "./pages/HomePage";
import { ModelInfoPage } from "./pages/ModelInfoPage";
import { ModelPerformancePage } from "./pages/ModelPerformancePage";
import { PageId } from "./types/smartderma";

const PAGE_TITLES: Record<PageId, string> = {
  home: "Home",
  analyze: "Skin Image Analysis",
  explainable: "Explainable AI (Grad-CAM)",
  models: "Model Information",
  dataset: "Dataset Overview",
  performance: "Model Performance",
  comparison: "Comparative Analysis",
  about: "About Project",
};

export default function App() {
  const [activePage, setActivePage] = useState<PageId>("home");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);

  const renderPage = () => {
    switch (activePage) {
      case "home":
        return <HomePage onNavigate={setActivePage} />;
      case "analyze":
        return <AnalyzePage />;
      case "explainable":
        return <ExplainableAIPage />;
      case "models":
        return <ModelInfoPage />;
      case "dataset":
        return <DatasetOverviewPage />;
      case "performance":
        return <ModelPerformancePage />;
      case "comparison":
        return <ComparativeAnalysisPage />;
      case "about":
        return <AboutProjectPage />;
      default:
        return <HomePage onNavigate={setActivePage} />;
    }
  };

  return (
    <AnalysisProvider>
      <div className="min-h-screen flex bg-medical-50">
        <Sidebar
          activePage={activePage}
          onNavigate={setActivePage}
          collapsed={sidebarCollapsed}
          onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
          mobileOpen={mobileOpen}
          onCloseMobile={() => setMobileOpen(false)}
        />
        <div className="flex-1 flex flex-col min-w-0">
          <TopBar
            pageTitle={PAGE_TITLES[activePage]}
            onOpenMobileMenu={() => setMobileOpen(true)}
          />
          <main className="flex-1 p-4 sm:p-6 max-w-7xl w-full mx-auto">
            {renderPage()}
          </main>
        </div>
      </div>
    </AnalysisProvider>
  );
}
