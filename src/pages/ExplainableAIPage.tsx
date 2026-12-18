import React, { useEffect, useState } from "react";
import { AlertCircle, Download, Eye, Info, Loader2, Upload } from "lucide-react";
import { DisclaimerBanner } from "../components/DisclaimerBanner";
import { useAnalysis } from "../context/AnalysisContext";
import { generateGradCAM } from "../services/api";
import { GradCAMResponse, ISIC_CATEGORIES } from "../types/smartderma";

function downloadDataUrl(dataUrl: string, filename: string) {
  const link = document.createElement("a");
  link.href = dataUrl;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
}

export const ExplainableAIPage: React.FC = () => {
  const { selectedFile, backendOnline, modelsStatus, setSelectedFileWithPreview } = useAnalysis();
  const [targetCategory, setTargetCategory] = useState<string>("");
  const [opacity, setOpacity] = useState<number>(0.45);
  const [gradcamData, setGradcamData] = useState<GradCAMResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const runGradcam = async (file: File, category: string | null, alpha: number) => {
    if (!backendOnline) {
      setErrorMsg("Backend is offline. Start FastAPI locally to run Grad-CAM.");
      return;
    }
    if (!modelsStatus?.classifier.available) {
      setErrorMsg("Model not available. classifier_best.pth must be loaded on the backend.");
      return;
    }
    setLoading(true);
    setErrorMsg(null);
    try {
      const res = await generateGradCAM(file, category || null, alpha, true);
      setGradcamData(res);
      if (!category) setTargetCategory(res.explained_category);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Grad-CAM generation failed.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (selectedFile && backendOnline && modelsStatus?.classifier.available && !gradcamData) {
      runGradcam(selectedFile, null, opacity);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedFile, backendOnline, modelsStatus?.classifier.available]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      setSelectedFileWithPreview(file, String(reader.result || ""));
      setGradcamData(null);
      runGradcam(file, targetCategory || null, opacity);
    };
    reader.readAsDataURL(file);
  };

  return (
    <div className="space-y-6">
      <DisclaimerBanner compact />

      <section className="rounded-xl border border-sky-100 bg-white p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-lg font-bold text-navy-800">Interactive Grad-CAM Workspace</h2>
            <p className="text-xs text-slate-500">
              Inspect class-specific spatial gradients from ResNet50{" "}
              <code className="font-mono bg-medical-50 px-1 rounded">layer4[-1]</code> without retraining.
            </p>
          </div>
          <label className="inline-flex items-center gap-2 rounded-lg border border-sky-200 bg-sky-50 px-4 py-2 text-xs font-semibold text-navy-800 cursor-pointer hover:bg-sky-100 whitespace-nowrap">
            <Upload className="h-4 w-4 text-sky-600" />
            {selectedFile ? "Change Image" : "Upload Lesion Image"}
            <input type="file" accept=".jpg,.jpeg,.png" className="hidden" onChange={handleFileChange} />
          </label>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 rounded-xl border border-sky-100 bg-medical-50 p-4">
          <div>
            <label className="block text-xs font-semibold text-navy-800 mb-1.5">
              Explained Category
            </label>
            <select
              value={targetCategory}
              onChange={(e) => setTargetCategory(e.target.value)}
              className="w-full rounded-lg border border-sky-200 bg-white px-3 py-2 text-sm text-navy-800"
            >
              <option value="">Auto (Predicted Category)</option>
              {ISIC_CATEGORIES.map((c) => (
                <option key={c.code} value={c.code}>
                  {c.code} – {c.name}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs font-semibold text-navy-800 mb-1.5 font-mono tabular-nums">
              Heatmap Opacity: {Math.round(opacity * 100)}%
            </label>
            <input
              type="range"
              min={0.1}
              max={0.9}
              step={0.05}
              value={opacity}
              onChange={(e) => setOpacity(parseFloat(e.target.value))}
              className="w-full accent-sky-600 mt-2"
            />
          </div>

          <div className="flex items-end">
            <button
              type="button"
              disabled={!selectedFile || loading}
              onClick={() => selectedFile && runGradcam(selectedFile, targetCategory || null, opacity)}
              className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-sky-600 px-4 py-2 text-sm font-semibold text-white hover:bg-sky-700 disabled:opacity-50 whitespace-nowrap"
            >
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Eye className="h-4 w-4" />}
              Update Grad-CAM
            </button>
          </div>
        </div>

        {errorMsg && (
          <div className="flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-sm text-rose-800">
            <AlertCircle className="h-5 w-5 shrink-0 text-rose-600" />
            <span>{errorMsg}</span>
          </div>
        )}

        {!selectedFile && (
          <div className="rounded-xl border border-dashed border-sky-200 bg-medical-50 p-8 text-center text-sm text-slate-500">
            Upload a skin lesion image here or run an analysis on the{" "}
            <strong>Skin Image Analysis</strong> page to inspect Grad-CAM attributions.
          </div>
        )}

        {gradcamData && (
          <div className="space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-sky-100 bg-medical-50 px-4 py-3 text-sm">
              <div>
                <span className="text-slate-500">Predicted Category: </span>
                <strong className="text-navy-800">
                  {gradcamData.predicted_category} ({gradcamData.predicted_full_name})
                </strong>
              </div>
              <div>
                <span className="text-slate-500">Explained Category: </span>
                <strong className="text-sky-700">
                  {gradcamData.explained_category} ({gradcamData.explained_full_name})
                </strong>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div className="rounded-lg border border-sky-100 bg-medical-50 p-3">
                <div className="text-xs font-semibold text-navy-800 mb-2">
                  Classifier Input Image (224×224)
                </div>
                <img
                  src={gradcamData.classifier_input_image}
                  alt="Classifier input"
                  className="h-56 w-full object-contain rounded bg-white border border-sky-100"
                />
              </div>

              <div className="rounded-lg border border-sky-100 bg-medical-50 p-3">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-xs font-semibold text-navy-800">Grad-CAM Heatmap</span>
                  <button
                    type="button"
                    onClick={() => downloadDataUrl(gradcamData.gradcam_heatmap, "gradcam_heatmap.png")}
                    className="inline-flex items-center gap-1 text-xs font-semibold text-sky-700 hover:underline whitespace-nowrap"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Download
                  </button>
                </div>
                <img
                  src={gradcamData.gradcam_heatmap}
                  alt="Grad-CAM heatmap"
                  className="h-56 w-full object-contain rounded bg-white border border-sky-100"
                />
              </div>

              <div className="rounded-lg border border-sky-100 bg-medical-50 p-3">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-xs font-semibold text-navy-800">Grad-CAM Overlay</span>
                  <button
                    type="button"
                    onClick={() => downloadDataUrl(gradcamData.gradcam_overlay, "gradcam_overlay.png")}
                    className="inline-flex items-center gap-1 text-xs font-semibold text-sky-700 hover:underline whitespace-nowrap"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Download
                  </button>
                </div>
                <img
                  src={gradcamData.gradcam_overlay}
                  alt="Grad-CAM overlay"
                  className="h-56 w-full object-contain rounded bg-white border border-sky-100"
                />
              </div>
            </div>

            <div className="rounded-xl border border-sky-200 bg-sky-50/70 p-4 flex items-start gap-3 text-xs sm:text-sm text-navy-800">
              <Info className="h-5 w-5 text-sky-600 shrink-0 mt-0.5" />
              <div>{gradcamData.explanation_note}</div>
            </div>
          </div>
        )}
      </section>
    </div>
  );
};
