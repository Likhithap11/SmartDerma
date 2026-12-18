import React from "react";
import { ArrowRight, Cpu, Eye, Layers, ScanSearch, ShieldAlert } from "lucide-react";
import { DisclaimerBanner } from "../components/DisclaimerBanner";
import { PageId } from "../types/smartderma";

interface HomePageProps {
  onNavigate: (page: PageId) => void;
}

const WORKFLOW_STEPS = [
  "Image Upload",
  "Image Preprocessing",
  "U-Net Segmentation",
  "Lesion-Focused Image",
  "ResNet50 Classification",
  "Grad-CAM Explanation",
  "Analysis Results",
];

export const HomePage: React.FC<HomePageProps> = ({ onNavigate }) => {
  return (
    <div className="space-y-6">
      {/* Hero Section */}
      <section className="rounded-xl border border-sky-100 bg-white p-6 sm:p-10">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-stretch">
          <div className="lg:col-span-8 flex flex-col justify-center space-y-5">
            <div className="text-xs font-medium text-sky-700">
              ISIC 2018 Challenge · U-Net + ResNet50 + Grad-CAM Research Framework
            </div>
            <h2
              className="text-3xl sm:text-4xl font-extrabold tracking-tight text-navy-800 leading-tight max-w-2xl"
              style={{ textWrap: "balance" }}
            >
              Intelligent Skin Lesion Analysis with Explainable AI
            </h2>
            <p className="text-base sm:text-lg text-slate-600 max-w-2xl leading-relaxed">
              An integrated deep learning research framework for segmentation, classification and
              visual explainability.
            </p>
            <div className="flex flex-wrap gap-3 pt-1">
              <button
                type="button"
                onClick={() => onNavigate("analyze")}
                className="inline-flex items-center gap-2 rounded-lg bg-sky-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-sky-700 transition whitespace-nowrap shrink-0"
              >
                <ScanSearch className="h-4 w-4" />
                Analyze Skin Image
              </button>
              <button
                type="button"
                onClick={() => onNavigate("models")}
                className="inline-flex items-center gap-2 rounded-lg border border-sky-200 bg-white px-5 py-2.5 text-sm font-semibold text-navy-800 hover:bg-sky-50 transition whitespace-nowrap shrink-0"
              >
                <Cpu className="h-4 w-4 text-sky-600" />
                Explore AI Models
              </button>
            </div>
          </div>

          <div className="lg:col-span-4 rounded-xl border border-sky-100 bg-medical-50 p-5 flex flex-col justify-between">
            <div className="text-xs font-semibold text-navy-800 mb-3">
              Conceptual System Pipeline
            </div>
            <svg viewBox="0 0 260 170" className="w-full h-auto" aria-label="Conceptual AI research diagram">
              <rect x="8" y="12" width="72" height="44" rx="6" fill="#FFFFFF" stroke="#0284C7" />
              <text x="44" y="38" textAnchor="middle" fontSize="10" fontWeight="700" fill="#0F2942">
                Dermoscopy
              </text>
              <path d="M84 34 H104" stroke="#0284C7" strokeWidth="2" />
              <rect x="108" y="12" width="66" height="44" rx="6" fill="#E6F2FF" stroke="#0369A1" />
              <text x="141" y="38" textAnchor="middle" fontSize="10" fontWeight="700" fill="#0F2942">
                U-Net Mask
              </text>
              <path d="M178 34 H196" stroke="#0284C7" strokeWidth="2" />
              <rect x="196" y="12" width="56" height="44" rx="6" fill="#0F2942" />
              <text x="224" y="38" textAnchor="middle" fontSize="10" fontWeight="700" fill="#FFFFFF">
                ROI Crop
              </text>
              <path d="M224 60 V86 H130 V96" stroke="#0284C7" strokeWidth="2" fill="none" />
              <rect x="20" y="98" width="220" height="52" rx="8" fill="#FFFFFF" stroke="#0284C7" />
              <text x="130" y="120" textAnchor="middle" fontSize="11" fontWeight="700" fill="#0F2942">
                ResNet50 (7 Classes) + Grad-CAM
              </text>
              <text x="130" y="137" textAnchor="middle" fontSize="9.5" fill="#475569">
                Softmax Scores & Spatial Attribution
              </text>
            </svg>
            <p className="mt-3 text-xs text-slate-500">
              Conceptual architecture overview. Live results are computed strictly from uploaded images.
            </p>
          </div>
        </div>
      </section>

      {/* Three Feature Cards */}
      <section className="grid grid-cols-1 md:grid-cols-3 gap-5">
        <div className="rounded-xl border border-sky-100 bg-white p-6">
          <div className="h-10 w-10 rounded-lg bg-medical-50 border border-sky-100 flex items-center justify-center text-sky-600 mb-4">
            <Layers className="h-5 w-5" />
          </div>
          <h3 className="text-lg font-bold text-navy-800 mb-2">1. U-Net Segmentation</h3>
          <p className="text-sm text-slate-600 leading-relaxed">
            Encoder-decoder architecture with skip connections trained on ISIC 2018 Task 1 (256×256)
            to isolate lesion boundaries from surrounding skin, hair, and artifacts.
          </p>
        </div>

        <div className="rounded-xl border border-sky-100 bg-white p-6">
          <div className="h-10 w-10 rounded-lg bg-medical-50 border border-sky-100 flex items-center justify-center text-sky-600 mb-4">
            <Cpu className="h-5 w-5" />
          </div>
          <h3 className="text-lg font-bold text-navy-800 mb-2">2. ResNet50 Classification</h3>
          <p className="text-sm text-slate-600 leading-relaxed">
            Transfer-learned ResNet50 backbone trained on ISIC 2018 Task 3 (224×224) to compute
            softmax model scores across seven clinical dermoscopic lesion categories.
          </p>
        </div>

        <div className="rounded-xl border border-sky-100 bg-white p-6">
          <div className="h-10 w-10 rounded-lg bg-medical-50 border border-sky-100 flex items-center justify-center text-sky-600 mb-4">
            <Eye className="h-5 w-5" />
          </div>
          <h3 className="text-lg font-bold text-navy-800 mb-2">3. Grad-CAM Explainability</h3>
          <p className="text-sm text-slate-600 leading-relaxed">
            Gradient-weighted Class Activation Mapping extracts spatial gradients from the final
            residual block (<code className="font-mono text-xs bg-medical-50 px-1 rounded">layer4[-1]</code>) to highlight influential regions.
          </p>
        </div>
      </section>

      {/* Workflow Diagram */}
      <section className="rounded-xl border border-sky-100 bg-white p-6">
        <h3 className="text-lg font-bold text-navy-800 mb-4">End-to-End Inference Workflow</h3>
        <div className="flex flex-wrap items-center gap-2">
          {WORKFLOW_STEPS.map((step, idx) => (
            <React.Fragment key={step}>
              <div className="rounded-lg border border-sky-100 bg-medical-50 px-3.5 py-2 text-xs sm:text-sm font-semibold text-navy-800 whitespace-nowrap">
                <span className="font-mono text-sky-700 mr-1.5">{idx + 1}.</span>
                {step}
              </div>
              {idx < WORKFLOW_STEPS.length - 1 && (
                <ArrowRight className="h-4 w-4 text-sky-500 shrink-0" />
              )}
            </React.Fragment>
          ))}
        </div>
      </section>

      {/* Prototype Notice & Medical Disclaimer */}
      <section className="space-y-3">
        <div className="rounded-xl border border-sky-100 bg-white p-4 flex items-start gap-3 text-sm text-slate-600">
          <ShieldAlert className="h-5 w-5 text-sky-600 shrink-0 mt-0.5" />
          <div className="leading-relaxed">
            <span className="font-semibold text-navy-800">Research Prototype Notice: </span>
            Live model inference requires trained PyTorch checkpoints (
            <code className="font-mono text-xs bg-medical-50 px-1 rounded">unet_best.pth</code> and{" "}
            <code className="font-mono text-xs bg-medical-50 px-1 rounded">classifier_best.pth</code>)
            served by the local FastAPI backend. When checkpoints are absent, SmartDerma reports
            “Model not available” and never generates random or simulated predictions.
          </div>
        </div>
        <DisclaimerBanner />
      </section>
    </div>
  );
};
