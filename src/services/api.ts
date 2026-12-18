import {
  AnalyzeResponse,
  ComparisonResponse,
  DatasetStatisticsResponse,
  GradCAMResponse,
  MetricsResponse,
  ModelsStatusResponse,
} from "../types/smartderma";

const STORAGE_KEY = "smartderma_api_base_url";

export function getApiBaseUrl(): string {
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved && saved.trim()) return saved.trim().replace(/\/+$/, "");
  } catch {
    // ignore storage errors
  }
  const envUrl = import.meta.env.VITE_API_BASE_URL as string | undefined;
  return (envUrl || "http://localhost:8000").replace(/\/+$/, "");
}

export function setApiBaseUrl(url: string): void {
  const cleaned = url.trim().replace(/\/+$/, "");
  try {
    if (cleaned) {
      localStorage.setItem(STORAGE_KEY, cleaned);
    } else {
      localStorage.removeItem(STORAGE_KEY);
    }
  } catch {
    // ignore storage errors
  }
}

async function parseResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `Request failed with status ${res.status}`;
    try {
      const data = await res.json();
      if (data?.detail) detail = String(data.detail);
    } catch {
      // Ignore JSON parsing failure
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export async function fetchModelsStatus(): Promise<ModelsStatusResponse> {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 5000);
  try {
    const res = await fetch(`${getApiBaseUrl()}/api/models/status`, {
      signal: controller.signal,
    });
    return parseResponse<ModelsStatusResponse>(res);
  } finally {
    clearTimeout(timeoutId);
  }
}

export async function analyzeSkinImage(file: File): Promise<AnalyzeResponse> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${getApiBaseUrl()}/api/analyze`, {
    method: "POST",
    body: form,
  });
  return parseResponse<AnalyzeResponse>(res);
}

export async function generateGradCAM(
  file: File,
  targetCategory: string | null,
  alpha: number,
  useSegmentation = true
): Promise<GradCAMResponse> {
  const form = new FormData();
  form.append("file", file);
  if (targetCategory) form.append("target_category", targetCategory);
  form.append("alpha", String(alpha));
  form.append("use_segmentation", String(useSegmentation));

  const res = await fetch(`${getApiBaseUrl()}/api/gradcam`, {
    method: "POST",
    body: form,
  });
  return parseResponse<GradCAMResponse>(res);
}

export async function fetchDatasetStatistics(): Promise<DatasetStatisticsResponse> {
  const res = await fetch(`${getApiBaseUrl()}/api/dataset/statistics`);
  return parseResponse<DatasetStatisticsResponse>(res);
}

export async function fetchMetrics(): Promise<MetricsResponse> {
  const res = await fetch(`${getApiBaseUrl()}/api/metrics`);
  return parseResponse<MetricsResponse>(res);
}

export async function fetchComparison(): Promise<ComparisonResponse> {
  const res = await fetch(`${getApiBaseUrl()}/api/comparison`);
  return parseResponse<ComparisonResponse>(res);
}

export function getArtifactUrl(filename: string): string {
  return `${getApiBaseUrl()}/api/evaluation/artifact/${encodeURIComponent(filename)}`;
}
