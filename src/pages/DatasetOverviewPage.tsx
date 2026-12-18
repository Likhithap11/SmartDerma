import React, { useEffect, useState } from "react";
import { ExternalLink, FolderTree } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fetchDatasetStatistics } from "../services/api";
import { DatasetStatisticsResponse } from "../types/smartderma";

const PUBLISHED_FALLBACK: DatasetStatisticsResponse = {
  success: true,
  official_source_url: "https://challenge.isic-archive.com/data/",
  isic_task1_official_count: 2594,
  isic_task3_official_count: 10015,
  published_ham10000_distribution: [
    { code: "NV", name: "Melanocytic Nevus", count: 6705 },
    { code: "MEL", name: "Melanoma", count: 1113 },
    { code: "BKL", name: "Benign Keratosis", count: 1099 },
    { code: "BCC", name: "Basal Cell Carcinoma", count: 514 },
    { code: "AKIEC", name: "Actinic Keratosis / IEC", count: 327 },
    { code: "VASC", name: "Vascular Lesion", count: 142 },
    { code: "DF", name: "Dermatofibroma", count: 115 },
  ],
  local_splits_available: false,
  local_splits: null,
  note:
    "ISIC 2018 Task 1 (2,594 segmentation images) and Task 3 (10,015 classification images) are distinct datasets and do not share identical image sets.",
};

const CHART_COLORS = ["#0284C7", "#0F2942", "#38BDF8", "#0369A1", "#7DD3FC", "#1E3A5F", "#BAE6FD"];

export const DatasetOverviewPage: React.FC = () => {
  const [data, setData] = useState<DatasetStatisticsResponse>(PUBLISHED_FALLBACK);

  useEffect(() => {
    fetchDatasetStatistics()
      .then((res) => setData(res))
      .catch(() => {
        // Retain official published ISIC 2018 reference statistics when backend is offline
      });
  }, []);

  const totalPublished = data.published_ham10000_distribution.reduce((acc, d) => acc + d.count, 0);

  return (
    <div className="space-y-6">
      <section className="grid grid-cols-1 md:grid-cols-3 gap-5">
        <div className="rounded-xl border border-sky-100 bg-white p-5">
          <div className="text-xs font-semibold text-sky-700">ISIC 2018 Task 1 (Segmentation)</div>
          <div className="text-3xl font-extrabold font-mono tabular-nums text-navy-800 mt-1">
            {data.isic_task1_official_count.toLocaleString()}
          </div>
          <p className="text-xs text-slate-500 mt-1">
            Official training dermoscopic images paired with binary ground-truth lesion masks.
          </p>
        </div>

        <div className="rounded-xl border border-sky-100 bg-white p-5">
          <div className="text-xs font-semibold text-sky-700">ISIC 2018 Task 3 (Classification)</div>
          <div className="text-3xl font-extrabold font-mono tabular-nums text-navy-800 mt-1">
            {data.isic_task3_official_count.toLocaleString()}
          </div>
          <p className="text-xs text-slate-500 mt-1">
            Official HAM10000 training images across 7 diagnostic skin lesion categories.
          </p>
        </div>

        <div className="rounded-xl border border-sky-100 bg-white p-5 flex flex-col justify-between">
          <div>
            <div className="text-xs font-semibold text-sky-700">Official Challenge Source</div>
            <p className="text-xs text-slate-600 mt-1 leading-relaxed">{data.note}</p>
          </div>
          <a
            href={data.official_source_url}
            target="_blank"
            rel="noreferrer"
            className="mt-3 inline-flex items-center gap-1.5 text-xs font-semibold text-sky-700 hover:underline"
          >
            ISIC Challenge Archive <ExternalLink className="h-3.5 w-3.5" />
          </a>
        </div>
      </section>

      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 rounded-xl border border-sky-100 bg-white p-6">
          <h3 className="text-base font-bold text-navy-800 mb-1">
            Published HAM10000 / ISIC 2018 Task 3 Class Distribution
          </h3>
          <p className="text-xs text-slate-500 mb-4 font-mono tabular-nums">
            Official training sample counts across 7 skin lesion classes (n = {totalPublished.toLocaleString()})
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.published_ham10000_distribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="code" tick={{ fontSize: 12, fill: "#0F2942" }} />
                <YAxis tick={{ fontSize: 11, fill: "#475569" }} />
                <Tooltip />
                <Bar dataKey="count" fill="#0284C7" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-5 rounded-xl border border-sky-100 bg-white p-6">
          <h3 className="text-base font-bold text-navy-800 mb-1">Class Imbalance Profile</h3>
          <p className="text-xs text-slate-500 mb-4">
            NV accounts for 66.95% of Task 3 samples while DF represents 1.15%, requiring weighted
            CrossEntropyLoss during training.
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={data.published_ham10000_distribution}
                  dataKey="count"
                  nameKey="code"
                  cx="50%"
                  cy="50%"
                  outerRadius={90}
                  label={({ name, percent }) =>
                    `${name ?? ""} (${(((percent ?? 0) * 100)).toFixed(1)}%)`
                  }
                >
                  {data.published_ham10000_distribution.map((entry, idx) => (
                    <Cell key={entry.code} fill={CHART_COLORS[idx % CHART_COLORS.length]} />
                  ))}
                </Pie>
                <Tooltip />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      <section className="rounded-xl border border-sky-100 bg-white p-6 space-y-3">
        <h3 className="text-base font-bold text-navy-800">
          Project-Specific Train / Validation / Test Splits
        </h3>
        {data.local_splits_available && data.local_splits ? (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-sm">
            <pre className="rounded-lg bg-medical-50 border border-sky-100 p-4 text-xs font-mono overflow-x-auto text-navy-800">
              {JSON.stringify(data.local_splits, null, 2)}
            </pre>
            <div className="text-xs text-slate-600 leading-relaxed">
              These counts were measured from your local dataset directory by{" "}
              <code className="font-mono">ml/prepare_datasets.py</code> using MD5 duplicate
              filtering and lesion-group-aware splitting.
            </div>
          </div>
        ) : (
          <div className="rounded-lg border border-dashed border-sky-200 bg-medical-50 p-4 text-sm text-slate-600">
            Local project split counts are not generated yet. Download ISIC 2018 Task 1 & Task 3
            into <code className="font-mono">data/</code> and run{" "}
            <code className="font-mono">python -m ml.prepare_datasets</code> to compute verified
            train/val/test split statistics.
          </div>
        )}
      </section>

      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-xl border border-sky-100 bg-white p-6">
          <div className="flex items-center gap-2 mb-3">
            <FolderTree className="h-5 w-5 text-sky-600" />
            <h3 className="text-base font-bold text-navy-800">Expected Dataset Folder Structure</h3>
          </div>
          <pre className="rounded-lg bg-medical-50 border border-sky-100 p-4 text-xs font-mono text-navy-800 overflow-x-auto">
{`data/
├── isic2018_task1/
│   ├── ISIC2018_Task1-2_Training_Input/
│   └── ISIC2018_Task1_Training_GroundTruth/
└── isic2018_task3/
    ├── ISIC2018_Task3_Training_Input/
    ├── ISIC2018_Task3_Training_GroundTruth/
    │   └── ISIC2018_Task3_Training_GroundTruth.csv
    └── HAM10000_metadata.csv`}
          </pre>
        </div>

        <div className="rounded-xl border border-sky-100 bg-white p-6">
          <h3 className="text-base font-bold text-navy-800 mb-3">Preprocessing Workflow</h3>
          <ol className="list-decimal list-inside space-y-2 text-sm text-slate-600">
            <li>Verify image readability with Pillow and remove corrupted files.</li>
            <li>Compute MD5 checksums to eliminate exact duplicate images.</li>
            <li>Pair Task 1 RGB images with <code className="font-mono text-xs">_segmentation.png</code> binary masks.</li>
            <li>Group Task 3 images by <code className="font-mono text-xs">lesion_id</code> so no lesion crosses train/val/test splits.</li>
            <li>Apply synchronized geometric transforms for segmentation and training-only augmentation for classification.</li>
          </ol>
        </div>
      </section>
    </div>
  );
};
