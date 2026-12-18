import React from "react";

export const ModelInfoPage: React.FC = () => {
  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-sky-100 bg-white p-6 space-y-4">
        <h2 className="text-xl font-bold text-navy-800">1. U-Net Segmentation Architecture</h2>
        <p className="text-sm text-slate-600 leading-relaxed">
          U-Net uses a symmetric contracting encoder and expanding decoder connected via multi-scale
          skip connections. Input dermoscopic images are resized to <strong>256 × 256 × 3</strong>.
          Each stage applies two 3×3 convolutions with BatchNorm and ReLU, followed by 2×2 max
          pooling in the encoder (64 → 128 → 256 → 512 → 1024 bottleneck) and transposed
          convolutions in the decoder, culminating in a 1×1 convolution producing a binary lesion
          mask.
        </p>

        <div className="overflow-x-auto rounded-xl border border-sky-100 bg-medical-50 p-4">
          <svg viewBox="0 0 760 220" className="w-full min-w-[640px] h-auto" aria-label="U-Net architecture diagram">
            <rect x="20" y="20" width="85" height="40" rx="6" fill="#DBEAFE" stroke="#0284C7" />
            <text x="62" y="44" textAnchor="middle" fontSize="11" fontWeight="700" fill="#0F2942">Enc1 (64)</text>
            <rect x="115" y="58" width="85" height="40" rx="6" fill="#BFDBFE" stroke="#0284C7" />
            <text x="157" y="82" textAnchor="middle" fontSize="11" fontWeight="700" fill="#0F2942">Enc2 (128)</text>
            <rect x="210" y="96" width="85" height="40" rx="6" fill="#93C5FD" stroke="#0284C7" />
            <text x="252" y="120" textAnchor="middle" fontSize="11" fontWeight="700" fill="#0F2942">Enc3 (256)</text>
            <rect x="305" y="134" width="140" height="44" rx="8" fill="#0F2942" />
            <text x="375" y="160" textAnchor="middle" fontSize="11" fontWeight="700" fill="#FFFFFF">Bottleneck (1024)</text>
            <rect x="455" y="96" width="85" height="40" rx="6" fill="#93C5FD" stroke="#0284C7" />
            <text x="497" y="120" textAnchor="middle" fontSize="11" fontWeight="700" fill="#0F2942">Dec3 (256)</text>
            <rect x="550" y="58" width="85" height="40" rx="6" fill="#BFDBFE" stroke="#0284C7" />
            <text x="592" y="82" textAnchor="middle" fontSize="11" fontWeight="700" fill="#0F2942">Dec2 (128)</text>
            <rect x="645" y="20" width="95" height="40" rx="6" fill="#DBEAFE" stroke="#0284C7" />
            <text x="692" y="44" textAnchor="middle" fontSize="11" fontWeight="700" fill="#0F2942">Dec1 + 1×1 Mask</text>

            <path d="M105 40 H645" stroke="#0284C7" strokeDasharray="5 3" strokeWidth="1.5" />
            <path d="M200 78 H550" stroke="#0284C7" strokeDasharray="5 3" strokeWidth="1.5" />
            <path d="M295 116 H455" stroke="#0284C7" strokeDasharray="5 3" strokeWidth="1.5" />
            <text x="375" y="32" textAnchor="middle" fontSize="10" fontWeight="600" fill="#0369A1">
              Skip Connections (Concatenation)
            </text>
          </svg>
        </div>
      </section>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="rounded-xl border border-sky-100 bg-white p-6 space-y-3">
          <h2 className="text-xl font-bold text-navy-800">2. ResNet50 Classification</h2>
          <p className="text-sm text-slate-600 leading-relaxed">
            ResNet50 utilizes residual bottleneck blocks with identity shortcut connections (
            <code className="font-mono text-xs bg-medical-50 px-1 rounded">F(x) + x</code>) across 4 convolutional stages to prevent vanishing gradients.
            Initialized via ImageNet transfer learning and fine-tuned on ISIC 2018 Task 3
            (224×224), features pass through Global Average Pooling (2048-D), Dropout (0.3), and a
            7-class linear output layer.
          </p>
          <div className="rounded-lg bg-medical-50 border border-sky-100 p-4 text-xs font-mono text-navy-800 space-y-1">
            <div>Input (224×224×3) → Conv1 + MaxPool</div>
            <div>→ Layer1 (3 blocks) → Layer2 (4 blocks)</div>
            <div>→ Layer3 (6 blocks) → Layer4 (3 blocks, 2048 ch)</div>
            <div>→ GlobalAvgPool → Dropout(0.3) → Linear(2048, 7) → Softmax</div>
          </div>
        </section>

        <section className="rounded-xl border border-sky-100 bg-white p-6 space-y-3">
          <h2 className="text-xl font-bold text-navy-800">3. Grad-CAM Explainability</h2>
          <p className="text-sm text-slate-600 leading-relaxed">
            Grad-CAM computes the gradient of the target class logit <code className="font-mono text-xs">y^c</code> with respect
            to the feature maps <code className="font-mono text-xs">A^k</code> of ResNet50&apos;s final residual block (
            <code className="font-mono text-xs bg-medical-50 px-1 rounded">layer4[-1]</code>). Channel importance weights are obtained by global-average
            pooling gradients, combined linearly with activations, passed through ReLU, and upsampled
            to 224×224 as a visual overlay.
          </p>
          <div className="rounded-lg bg-medical-50 border border-sky-100 p-4 text-xs font-mono text-navy-800 space-y-1">
            <div>1. Forward pass: capture A^k ∈ R^(H×W) at layer4[-1]</div>
            <div>2. Backward pass: compute ∂y^c / ∂A^k</div>
            <div>3. Channel weights: α_k^c = (1/Z) Σ_i Σ_j (∂y^c / ∂A^k_ij)</div>
            <div>4. Heatmap: L^c = ReLU( Σ_k α_k^c · A^k )</div>
          </div>
        </section>
      </div>

      <section className="rounded-xl border border-sky-100 bg-white p-6 space-y-4">
        <h2 className="text-xl font-bold text-navy-800">Mathematical Formulations</h2>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="rounded-lg border border-sky-100 bg-medical-50 p-4">
            <div className="text-sm font-bold text-navy-800 mb-1">Dice Similarity Coefficient</div>
            <div className="font-mono text-sm text-sky-800 bg-white rounded p-3 border border-sky-100">
              DSC(P, G) = (2 · |P ∩ G|) / (|P| + |G|) = (2 · TP) / (2 · TP + FP + FN)
            </div>
          </div>

          <div className="rounded-lg border border-sky-100 bg-medical-50 p-4">
            <div className="text-sm font-bold text-navy-800 mb-1">Intersection over Union (IoU)</div>
            <div className="font-mono text-sm text-sky-800 bg-white rounded p-3 border border-sky-100">
              IoU(P, G) = |P ∩ G| / |P ∪ G| = TP / (TP + FP + FN)
            </div>
          </div>

          <div className="rounded-lg border border-sky-100 bg-medical-50 p-4">
            <div className="text-sm font-bold text-navy-800 mb-1">Multi-Class Softmax Function</div>
            <div className="font-mono text-sm text-sky-800 bg-white rounded p-3 border border-sky-100">
              P(y = c | z) = exp(z_c) / Σ_(j=1..7) exp(z_j)
            </div>
          </div>

          <div className="rounded-lg border border-sky-100 bg-medical-50 p-4">
            <div className="text-sm font-bold text-navy-800 mb-1">Grad-CAM Localization Map</div>
            <div className="font-mono text-sm text-sky-800 bg-white rounded p-3 border border-sky-100">
              L^c_Grad-CAM = ReLU( Σ_k [ (1/Z) Σ_i Σ_j (∂y^c / ∂A^k_ij) ] · A^k )
            </div>
          </div>
        </div>
      </section>
    </div>
  );
};
