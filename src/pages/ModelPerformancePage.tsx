import React, { useEffect, useState } from "react";
import { BarChart3 } from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { SkeletonCard } from "../components/SkeletonCard";
import { fetchMetrics, getArtifactUrl } from "../services/api";
import { MetricsResponse } from "../types/smartderma";

export const ModelPerformancePage: React.FC = () => {
  const [data, setData] = useState<MetricsResponse | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchMetrics()
      .then((res) => setData(res))
      .catch(() =>
        setData({
          available: false,
          message:
            "Evaluation results are not available. Run the model evaluation pipeline to generate measured results.",
          artifacts: [],
        })
      )
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        <SkeletonCard />
        <SkeletonCard />
      </div>
    );
  }

  if (!data?.available || !data.metrics) {
    return (
      <div className="rounded-xl border border-sky-200 bg-white p-10 text-center space-y-3">
        <BarChart3 className="h-10 w-10 text-sky-600 mx-auto" />
        <h2 className="text-lg font-bold text-navy-800">Model Performance Metrics</h2>
        <p className="text-sm text-slate-600 max-w-xl mx-auto">
          Evaluation results are not available. Run the model evaluation pipeline to generate measured
          results.
        </p>
        <div className="inline-block rounded-lg bg-medical-50 border border-sky-100 px-4 py-2 text-xs font-mono text-navy-800">
          python -m ml.evaluate
        </div>
      </div>
    );
  }

  const seg = (data.metrics.segmentation || {}) as Record<string, unknown>;
  const clf = (data.metrics.classification || {}) as Record<string, unknown>;
  const clfHistory = data.metrics.training_history?.classifier || [];
  const unetHistory = data.metrics.training_history?.unet || [];
  const perClass = (clf.per_class_report || {}) as Record<string, Record<string, number>>;
  const misclassified = (clf.misclassified_samples || []) as Array<Record<string, unknown>>;

  return (
    <div className="space-y-6">
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {Boolean(seg.available) && (
          <>
            <div className="rounded-xl border border-sky-100 bg-white p-4">
              <div className="text-xs font-semibold text-sky-700">U-Net Dice Coefficient</div>
              <div className="text-2xl font-extrabold font-mono tabular-nums text-navy-800 mt-1">
                {String(seg.dice_coefficient)}
              </div>
            </div>
            <div className="rounded-xl border border-sky-100 bg-white p-4">
              <div className="text-xs font-semibold text-sky-700">U-Net IoU</div>
              <div className="text-2xl font-extrabold font-mono tabular-nums text-navy-800 mt-1">
                {String(seg.iou)}
              </div>
            </div>
          </>
        )}
        {Boolean(clf.available) && (
          <>
            <div className="rounded-xl border border-sky-100 bg-white p-4">
              <div className="text-xs font-semibold text-sky-700">Classifier Accuracy</div>
              <div className="text-2xl font-extrabold font-mono tabular-nums text-navy-800 mt-1">
                {String(clf.accuracy)}
              </div>
            </div>
            <div className="rounded-xl border border-sky-100 bg-white p-4">
              <div className="text-xs font-semibold text-sky-700">Macro F1-Score</div>
              <div className="text-2xl font-extrabold font-mono tabular-nums text-navy-800 mt-1">
                {String(clf.macro_f1)}
              </div>
            </div>
          </>
        )}
      </section>

      {(clfHistory.length > 0 || unetHistory.length > 0) && (
        <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {clfHistory.length > 0 && (
            <div className="rounded-xl border border-sky-100 bg-white p-5">
              <h3 className="text-sm font-bold text-navy-800 mb-3">Classifier Loss (Train vs Val)</h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={clfHistory}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="epoch" />
                    <YAxis />
                    <Tooltip />
                    <Legend />
                    <Line type="monotone" dataKey="train_loss" stroke="#0284C7" name="Train Loss" />
                    <Line type="monotone" dataKey="val_loss" stroke="#0F2942" name="Val Loss" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
          {clfHistory.length > 0 && (
            <div className="rounded-xl border border-sky-100 bg-white p-5">
              <h3 className="text-sm font-bold text-navy-800 mb-3">Classifier Accuracy (Train vs Val)</h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={clfHistory}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="epoch" />
                    <YAxis domain={[0, 1]} />
                    <Tooltip />
                    <Legend />
                    <Line type="monotone" dataKey="train_accuracy" stroke="#0284C7" name="Train Acc" />
                    <Line type="monotone" dataKey="val_accuracy" stroke="#0F2942" name="Val Acc" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </section>
      )}

      {data.artifacts.length > 0 && (
        <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {data.artifacts.includes("confusion_matrix.png") && (
            <div className="rounded-xl border border-sky-100 bg-white p-5">
              <h3 className="text-sm font-bold text-navy-800 mb-3">Confusion Matrix</h3>
              <img
                src={getArtifactUrl("confusion_matrix.png")}
                alt="Measured Confusion Matrix"
                className="w-full rounded-lg border border-sky-100"
              />
            </div>
          )}
          {data.artifacts.includes("roc_curves.png") && (
            <div className="rounded-xl border border-sky-100 bg-white p-5">
              <h3 className="text-sm font-bold text-navy-800 mb-3">ROC Curves</h3>
              <img
                src={getArtifactUrl("roc_curves.png")}
                alt="Measured ROC Curves"
                className="w-full rounded-lg border border-sky-100"
              />
            </div>
          )}
        </section>
      )}

      {Object.keys(perClass).length > 0 && (
        <section className="rounded-xl border border-sky-100 bg-white p-6 overflow-x-auto">
          <h3 className="text-base font-bold text-navy-800 mb-3">Per-Class Classification Report</h3>
          <table className="w-full text-sm text-left">
            <thead>
              <tr className="border-b border-sky-100 text-xs text-slate-500 uppercase">
                <th className="py-2">Class</th>
                <th className="py-2">Precision</th>
                <th className="py-2">Recall</th>
                <th className="py-2">F1-Score</th>
                <th className="py-2">Support</th>
              </tr>
            </thead>
            <tbody className="font-mono tabular-nums">
              {Object.entries(perClass).map(([clsName, vals]) => (
                <tr key={clsName} className="border-b border-slate-100">
                  <td className="py-2 font-bold text-navy-800 font-sans">{clsName}</td>
                  <td className="py-2">{Number(vals.precision).toFixed(4)}</td>
                  <td className="py-2">{Number(vals.recall).toFixed(4)}</td>
                  <td className="py-2">{Number(vals["f1-score"]).toFixed(4)}</td>
                  <td className="py-2">{String(vals.support)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      {misclassified.length > 0 && (
        <section className="rounded-xl border border-sky-100 bg-white p-6 overflow-x-auto">
          <h3 className="text-base font-bold text-navy-800 mb-3">Sample Misclassified Test Cases</h3>
          <table className="w-full text-sm text-left">
            <thead>
              <tr className="border-b border-sky-100 text-xs text-slate-500 uppercase">
                <th className="py-2">Image ID</th>
                <th className="py-2">True Label</th>
                <th className="py-2">Predicted Label</th>
                <th className="py-2">Top Score</th>
              </tr>
            </thead>
            <tbody className="font-mono tabular-nums">
              {misclassified.map((m, idx) => (
                <tr key={idx} className="border-b border-slate-100">
                  <td className="py-2 text-xs">{String(m.image_id)}</td>
                  <td className="py-2 font-semibold">{String(m.true_label)}</td>
                  <td className="py-2 text-rose-700 font-semibold">{String(m.predicted_label)}</td>
                  <td className="py-2">{String(m.top_score)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </div>
  );
};
