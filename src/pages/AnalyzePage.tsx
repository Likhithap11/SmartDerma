import React, { useRef, useState } from "react";
import {
  AlertCircle,
  Clock,
  Download,
  FileImage,
  Loader2,
  Play,
  RotateCcw,
  Trash2,
  UploadCloud,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { DisclaimerBanner } from "../components/DisclaimerBanner";
import { SkeletonCard } from "../components/SkeletonCard";
import { useAnalysis } from "../context/AnalysisContext";
import { analyzeSkinImage } from "../services/api";

const MAX_BYTES = 10 * 1024 * 1024;
const ALLOWED_MIME = ["image/jpeg", "image/jpg", "image/png"];

function downloadDataUrl(dataUrl: string, filename: string) {
  const link = document.createElement("a");
  link.href = dataUrl;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
}

export const AnalyzePage: React.FC = () => {
  const {
    selectedFile,
    previewUrl,
    analysisResult,
    backendOnline,
    modelsStatus,
    setSelectedFileWithPreview,
    setAnalysisResult,
  } = useAnalysis();

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [imageDims, setImageDims] = useState<{ w: number; h: number } | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const validateAndLoadFile = (file: File | undefined) => {
    setErrorMsg(null);
    if (!file) {
      setErrorMsg("Empty upload. Please select a valid dermoscopic image.");
      return;
    }
    if (file.size === 0) {
      setErrorMsg("Uploaded file is empty (0 bytes).");
      return;
    }
    if (file.size > MAX_BYTES) {
      setErrorMsg("File exceeds the 10 MB maximum upload limit.");
      return;
    }
    if (!ALLOWED_MIME.includes(file.type.toLowerCase())) {
      setErrorMsg("Unsupported file format. Only JPG, JPEG, and PNG images are allowed.");
      return;
    }

    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = String(reader.result || "");
      const img = new Image();
      img.onload = () => {
        if (img.width < 32 || img.height < 32) {
          setErrorMsg(`Invalid image dimensions (${img.width}×${img.height}). Minimum is 32×32.`);
          return;
        }
        setImageDims({ w: img.width, h: img.height });
        setSelectedFileWithPreview(file, dataUrl);
        setAnalysisResult(null);
      };
      img.onerror = () => {
        setErrorMsg("Corrupted image file. The browser could not decode the pixel data.");
      };
      img.src = dataUrl;
    };
    reader.readAsDataURL(file);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragActive(false);
    validateAndLoadFile(e.dataTransfer.files?.[0]);
  };

  const handleRemoveImage = () => {
    setSelectedFileWithPreview(null, null);
    setImageDims(null);
    setAnalysisResult(null);
    setErrorMsg(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const handleClearResults = () => {
    setAnalysisResult(null);
    setErrorMsg(null);
  };

  const handleAnalyze = async () => {
    if (!selectedFile) {
      setErrorMsg("Please upload an image before running analysis.");
      return;
    }
    if (!backendOnline) {
      setErrorMsg(
        "Backend connection failed. Start the FastAPI server locally and configure the Backend URL in the top bar."
      );
      return;
    }
    if (!modelsStatus?.ready_for_inference) {
      setErrorMsg(
        "Model not available. Place unet_best.pth and classifier_best.pth inside models/weights/ on the backend."
      );
      return;
    }

    setLoading(true);
    setErrorMsg(null);
    try {
      const res = await analyzeSkinImage(selectedFile);
      setAnalysisResult(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to analyze image.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <DisclaimerBanner compact />

      <section className="rounded-xl border border-sky-100 bg-white p-6">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <div className="lg:col-span-7">
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={handleDrop}
              className={`rounded-xl border-2 border-dashed p-8 text-center transition ${
                dragActive
                  ? "border-sky-500 bg-sky-50"
                  : "border-sky-200 bg-medical-50/70 hover:border-sky-400"
              }`}
            >
              <UploadCloud className="h-10 w-10 text-sky-600 mx-auto mb-3" />
              <h2 className="text-base font-bold text-navy-800">
                Drag & Drop Dermoscopic Skin Lesion Image
              </h2>
              <p className="text-xs text-slate-500 mt-1 mb-4">
                Supported formats: JPG, JPEG, PNG · Maximum size: 10 MB
              </p>
              <input
                ref={fileInputRef}
                type="file"
                accept=".jpg,.jpeg,.png,image/jpeg,image/png"
                className="hidden"
                onChange={(e) => validateAndLoadFile(e.target.files?.[0])}
              />
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center gap-2 rounded-lg bg-white border border-sky-200 px-4 py-2 text-sm font-semibold text-navy-800 hover:bg-sky-50 transition whitespace-nowrap"
              >
                <FileImage className="h-4 w-4 text-sky-600" />
                Upload Image
              </button>
            </div>
          </div>

          <div className="lg:col-span-5 space-y-4">
            <div className="rounded-xl border border-sky-100 bg-medical-50 p-4">
              <div className="text-xs font-semibold text-sky-700 mb-2">
                Selected Image Preview
              </div>
              {previewUrl ? (
                <div className="space-y-2">
                  <img
                    src={previewUrl}
                    alt="Uploaded lesion preview"
                    className="h-44 w-full object-contain rounded-lg bg-white border border-sky-100"
                  />
                  <div className="flex flex-wrap justify-between gap-2 text-xs text-slate-600 font-mono tabular-nums">
                    <span className="truncate max-w-[200px] font-sans">{selectedFile?.name}</span>
                    <span>
                      {selectedFile ? `${(selectedFile.size / (1024 * 1024)).toFixed(2)} MB` : ""}
                      {imageDims ? ` · ${imageDims.w}×${imageDims.h}px` : ""}
                    </span>
                  </div>
                </div>
              ) : (
                <div className="h-44 flex items-center justify-center rounded-lg border border-dashed border-sky-200 bg-white text-xs text-slate-400">
                  No image selected yet
                </div>
              )}
            </div>

            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                disabled={!selectedFile || loading}
                onClick={handleAnalyze}
                className="flex-1 inline-flex items-center justify-center gap-2 rounded-lg bg-sky-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-sky-700 disabled:opacity-50 disabled:cursor-not-allowed transition whitespace-nowrap"
              >
                {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
                {loading ? "Running AI Pipeline..." : "Analyze Image"}
              </button>
              <button
                type="button"
                disabled={!selectedFile || loading}
                onClick={handleRemoveImage}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3.5 py-2.5 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50 whitespace-nowrap"
              >
                <Trash2 className="h-4 w-4" />
                Remove
              </button>
              {analysisResult && (
                <button
                  type="button"
                  onClick={handleClearResults}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-sky-200 bg-white px-3.5 py-2.5 text-sm font-medium text-navy-800 hover:bg-sky-50 whitespace-nowrap"
                >
                  <RotateCcw className="h-4 w-4" />
                  Clear Results
                </button>
              )}
            </div>
          </div>
        </div>

        {errorMsg && (
          <div
            role="alert"
            className="mt-4 flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-sm text-rose-800"
          >
            <AlertCircle className="h-5 w-5 shrink-0 text-rose-600 mt-0.5" />
            <span>{errorMsg}</span>
          </div>
        )}
      </section>

      {loading && (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
          <SkeletonCard heightClass="h-64" />
          <SkeletonCard heightClass="h-64" />
          <SkeletonCard heightClass="h-64" />
        </div>
      )}

      {analysisResult && !loading && (
        <div className="space-y-6">
          <section className="rounded-xl border border-sky-100 bg-white p-6">
            <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
              <h3 className="text-lg font-bold text-navy-800">Visual Pipeline Outputs</h3>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => downloadDataUrl(analysisResult.segmentation_mask, "smartderma_mask.png")}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-sky-200 bg-sky-50 px-3 py-1.5 text-xs font-semibold text-navy-800 hover:bg-sky-100 whitespace-nowrap"
                >
                  <Download className="h-3.5 w-3.5" />
                  Download Mask
                </button>
                <button
                  type="button"
                  onClick={() =>
                    downloadDataUrl(analysisResult.gradcam_overlay, "smartderma_gradcam_overlay.png")
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg border border-sky-200 bg-sky-50 px-3 py-1.5 text-xs font-semibold text-navy-800 hover:bg-sky-100 whitespace-nowrap"
                >
                  <Download className="h-3.5 w-3.5" />
                  Download Grad-CAM Overlay
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
              {[
                { title: "Original Image", src: analysisResult.original_image },
                { title: "Predicted Segmentation Mask", src: analysisResult.segmentation_mask },
                { title: "Segmentation Overlay", src: analysisResult.segmentation_overlay },
                { title: "Lesion-Focused Image", src: analysisResult.lesion_focused_image },
                { title: "Grad-CAM Heatmap", src: analysisResult.gradcam_heatmap },
                { title: "Grad-CAM Overlay", src: analysisResult.gradcam_overlay },
              ].map((item) => (
                <div key={item.title} className="rounded-lg border border-sky-100 bg-medical-50 p-3">
                  <div className="text-xs font-semibold text-navy-800 mb-2">{item.title}</div>
                  <img
                    src={item.src}
                    alt={item.title}
                    className="h-52 w-full object-contain rounded bg-white border border-sky-100"
                  />
                </div>
              ))}
            </div>
          </section>

          <section className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-5 rounded-xl border border-sky-100 bg-white p-6 space-y-4">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-sky-700">
                  Top Predicted Category (Model Output)
                </span>
                <span className="inline-flex items-center gap-1 text-xs font-mono tabular-nums text-slate-600">
                  <Clock className="h-3.5 w-3.5" />
                  {analysisResult.inference_seconds.toFixed(3)}s
                </span>
              </div>

              <div className="rounded-lg bg-medical-50 border border-sky-100 p-4">
                <div className="text-2xl font-extrabold text-navy-800">
                  {analysisResult.predicted_category}
                </div>
                <div className="text-sm font-semibold text-sky-700">
                  {analysisResult.predicted_full_name}
                </div>
                <div className="mt-2 text-xs text-slate-600">
                  Input mode: <span className="font-medium">{analysisResult.classification_input_mode}</span> ·
                  Mask coverage:{" "}
                  <span className="font-mono tabular-nums font-medium">
                    {analysisResult.lesion_coverage_percent}%
                  </span>
                </div>
              </div>

              <div>
                <h4 className="text-xs font-bold text-slate-500 mb-2">
                  Top Three Categories (Softmax Model Scores)
                </h4>
                <div className="space-y-2">
                  {analysisResult.top_three.map((item, idx) => (
                    <div
                      key={item.code}
                      className="flex items-center justify-between rounded-lg border border-sky-100 px-3 py-2 text-sm"
                    >
                      <div>
                        <span className="font-bold text-navy-800 mr-2 font-mono">
                          #{idx + 1} {item.code}
                        </span>
                        <span className="text-xs text-slate-600">{item.name}</span>
                      </div>
                      <span className="font-mono tabular-nums font-semibold text-sky-700">
                        {(item.score * 100).toFixed(2)}%
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="rounded-lg border border-amber-200 bg-amber-50 p-3.5 text-xs text-amber-950 leading-relaxed">
                <span className="font-bold block mb-1">Healthcare Guidance (Non-Diagnostic):</span>
                {analysisResult.screening_recommendation}
              </div>
            </div>

            <div className="lg:col-span-7 rounded-xl border border-sky-100 bg-white p-6 space-y-5">
              <div>
                <h3 className="text-lg font-bold text-navy-800">Seven-Class Softmax Model Scores</h3>
                <p className="text-xs text-slate-500">
                  Values represent neural network softmax model scores, not patient disease
                  probabilities or a confirmed diagnosis.
                </p>
              </div>

              <div className="space-y-3">
                {analysisResult.class_probability_scores.map((cls) => {
                  const pct = Math.max(0, Math.min(100, cls.score * 100));
                  return (
                    <div key={cls.code} className="space-y-1">
                      <div className="flex justify-between text-xs font-medium">
                        <span className="text-navy-800">
                          <strong className="font-mono">{cls.code}</strong> – {cls.name}
                        </span>
                        <span className="font-mono tabular-nums text-sky-700 font-semibold">
                          {pct.toFixed(2)}%
                        </span>
                      </div>
                      <div className="h-2.5 w-full rounded-full bg-sky-100 overflow-hidden">
                        <div
                          className="h-full rounded-full bg-sky-600 transition-all duration-300"
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="h-52 pt-2">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={analysisResult.class_probability_scores.map((c) => ({
                      code: c.code,
                      scorePct: Number((c.score * 100).toFixed(2)),
                    }))}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="code" tick={{ fontSize: 12, fill: "#0F2942" }} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: "#475569" }} unit="%" />
                    <Tooltip formatter={(val) => [`${val}%`, "Model Score"]} />
                    <Bar dataKey="scorePct" fill="#0284C7" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </section>
        </div>
      )}
    </div>
  );
};
