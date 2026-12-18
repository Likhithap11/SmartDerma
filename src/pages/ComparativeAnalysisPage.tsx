import React, { useEffect, useState } from "react";
import { GitCompare } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { SkeletonCard } from "../components/SkeletonCard";
import { fetchComparison } from "../services/api";
import { ComparisonResponse } from "../types/smartderma";

export const ComparativeAnalysisPage: React.FC = () => {
  const [data, setData] = useState<ComparisonResponse | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchComparison()
      .then((res) => setData(res))
      .catch(() =>
        setData({
          available: false,
          message:
            "Comparative analysis results are not available. Run ml/evaluate.py on paired held-out test samples to generate measured results.",
        })
      )
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <SkeletonCard heightClass="h-64" />;

  if (!data?.available || !data.comparison) {
    return (
      <div className="rounded-xl border border-sky-200 bg-white p-10 text-center space-y-3">
        <GitCompare className="h-10 w-10 text-sky-600 mx-auto" />
        <h2 className="text-lg font-bold text-navy-800">
          Comparative Analysis: Original vs. Lesion-Focused Classification
        </h2>
        <p className="text-sm text-slate-600 max-w-xl mx-auto">
          {data?.message ||
            "Evaluation results are not available. Run the model evaluation pipeline to generate measured paired comparison metrics."}
        </p>
        <div className="inline-block rounded-lg bg-medical-50 border border-sky-100 px-4 py-2 text-xs font-mono text-navy-800">
          python -m ml.evaluate
        </div>
      </div>
    );
  }

  const orig = data.comparison.original_image_classification;
  const focus = data.comparison.lesion_focused_classification;
  const chartData = [
    { metric: "Accuracy", Original: orig.accuracy, LesionFocused: focus.accuracy },
    { metric: "Macro Precision", Original: orig.macro_precision, LesionFocused: focus.macro_precision },
    { metric: "Macro Recall", Original: orig.macro_recall, LesionFocused: focus.macro_recall },
    { metric: "Macro F1", Original: orig.macro_f1, LesionFocused: focus.macro_f1 },
  ];

  return (
    <div className="space-y-6">
      <section className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="rounded-xl border border-sky-100 bg-white p-6 space-y-2">
          <div className="text-xs font-semibold text-slate-500">Pipeline A</div>
          <h3 className="text-lg font-bold text-navy-800">Original Image Classification</h3>
          <p className="text-sm text-slate-600 font-mono tabular-nums">
            Accuracy: <strong>{orig.accuracy}</strong> · Macro F1: <strong>{orig.macro_f1}</strong> ·
            Avg Time: <strong>{orig.avg_inference_seconds}s</strong>
          </p>
        </div>

        <div className="rounded-xl border border-sky-100 bg-white p-6 space-y-2">
          <div className="text-xs font-semibold text-sky-700">Pipeline B</div>
          <h3 className="text-lg font-bold text-navy-800">Lesion-Focused Image Classification</h3>
          <p className="text-sm text-slate-600 font-mono tabular-nums">
            Accuracy: <strong>{focus.accuracy}</strong> · Macro F1: <strong>{focus.macro_f1}</strong> ·
            Avg Time: <strong>{focus.avg_inference_seconds}s</strong> · Coverage:{" "}
            <strong>{focus.avg_lesion_coverage_percent}%</strong>
          </p>
        </div>
      </section>

      <section className="rounded-xl border border-sky-100 bg-white p-6">
        <h3 className="text-base font-bold text-navy-800 mb-4">
          Paired Held-Out Test Comparison (n = {data.comparison.test_samples})
        </h3>
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="metric" />
              <YAxis domain={[0, 1]} />
              <Tooltip />
              <Legend />
              <Bar dataKey="Original" fill="#94A3B8" radius={[4, 4, 0, 0]} />
              <Bar dataKey="LesionFocused" fill="#0284C7" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      {data.comparison.paired_samples.length > 0 && (
        <section className="rounded-xl border border-sky-100 bg-white p-6 overflow-x-auto">
          <h3 className="text-base font-bold text-navy-800 mb-3">Paired Sample Predictions</h3>
          <table className="w-full text-sm text-left">
            <thead>
              <tr className="border-b border-sky-100 text-xs text-slate-500 uppercase">
                <th className="py-2">Image ID</th>
                <th className="py-2">True Class</th>
                <th className="py-2">Original Pred</th>
                <th className="py-2">Lesion-Focused Pred</th>
                <th className="py-2">Mask Coverage</th>
              </tr>
            </thead>
            <tbody className="font-mono tabular-nums">
              {data.comparison.paired_samples.map((s) => (
                <tr key={s.image_id} className="border-b border-slate-100">
                  <td className="py-2 text-xs">{s.image_id}</td>
                  <td className="py-2 font-semibold">{s.true_label}</td>
                  <td className="py-2">{s.original_pred}</td>
                  <td className="py-2 font-semibold text-sky-700">{s.lesion_focused_pred}</td>
                  <td className="py-2">{s.lesion_coverage_percent}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </div>
  );
};
