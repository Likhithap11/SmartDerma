import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { fetchModelsStatus } from "../services/api";
import { AnalyzeResponse, ModelsStatusResponse } from "../types/smartderma";

interface AnalysisContextValue {
  selectedFile: File | null;
  previewUrl: string | null;
  analysisResult: AnalyzeResponse | null;
  modelsStatus: ModelsStatusResponse | null;
  backendOnline: boolean;
  statusLoading: boolean;
  setSelectedFileWithPreview: (file: File | null, preview: string | null) => void;
  setAnalysisResult: (res: AnalyzeResponse | null) => void;
  refreshBackendStatus: () => Promise<void>;
}

const AnalysisContext = createContext<AnalysisContextValue | undefined>(undefined);

export const AnalysisProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [analysisResult, setAnalysisResult] = useState<AnalyzeResponse | null>(null);
  const [modelsStatus, setModelsStatus] = useState<ModelsStatusResponse | null>(null);
  const [backendOnline, setBackendOnline] = useState<boolean>(false);
  const [statusLoading, setStatusLoading] = useState<boolean>(true);

  const refreshBackendStatus = useCallback(async () => {
    setStatusLoading(true);
    try {
      const status = await fetchModelsStatus();
      setModelsStatus(status);
      setBackendOnline(true);
    } catch {
      setModelsStatus(null);
      setBackendOnline(false);
    } finally {
      setStatusLoading(false);
    }
  }, []);

  useEffect(() => {
    refreshBackendStatus();
  }, [refreshBackendStatus]);

  const setSelectedFileWithPreview = (file: File | null, preview: string | null) => {
    setSelectedFile(file);
    setPreviewUrl(preview);
  };

  return (
    <AnalysisContext.Provider
      value={{
        selectedFile,
        previewUrl,
        analysisResult,
        modelsStatus,
        backendOnline,
        statusLoading,
        setSelectedFileWithPreview,
        setAnalysisResult,
        refreshBackendStatus,
      }}
    >
      {children}
    </AnalysisContext.Provider>
  );
};

export function useAnalysis(): AnalysisContextValue {
  const ctx = useContext(AnalysisContext);
  if (!ctx) throw new Error("useAnalysis must be used inside AnalysisProvider");
  return ctx;
}
