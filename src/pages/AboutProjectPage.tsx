import React, { useState } from "react";
import { Download, Save } from "lucide-react";
import { downloadSmartDermaSourceZip } from "../utils/downloadZip";

const STORAGE_KEY = "smartderma_team_info";

export const AboutProjectPage: React.FC = () => {
  const initial = (() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) return JSON.parse(saved);
    } catch {
      // ignore
    }
    return {
      studentName: "B.Tech CSE Final Year Student(s)",
      rollNumber: "University Roll No.",
      department: "Department of Computer Science and Engineering",
      guideName: "Project Guide Name & Designation",
      institution: "College / University Name",
    };
  })();

  const [info, setInfo] = useState(initial);
  const [savedNotice, setSavedNotice] = useState(false);
  const [zipStatus, setZipStatus] = useState<string | null>(null);

  const handleSave = (e: React.FormEvent) => {
    e.preventDefault();
    localStorage.setItem(STORAGE_KEY, JSON.stringify(info));
    setSavedNotice(true);
    setTimeout(() => setSavedNotice(false), 2500);
  };

  const handleDownloadZip = async () => {
    setZipStatus("Packaging project files...");
    try {
      const count = await downloadSmartDermaSourceZip();
      setZipStatus(`Downloaded smartderma-complete-source.zip (${count} source files).`);
    } catch (err) {
      setZipStatus(err instanceof Error ? err.message : "Failed to generate ZIP.");
    }
  };

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-sky-100 bg-white p-6 space-y-3">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-2 max-w-3xl">
            <h2 className="text-2xl font-extrabold text-navy-800">
              SmartDerma – AI Powered Skin Assistant
            </h2>
            <p className="text-sm font-semibold text-sky-700">
              Research Title: “SmartDerma: An Explainable Deep Learning Framework for Skin Lesion
              Segmentation and Multi-Class Classification”
            </p>
          </div>
          <button
            type="button"
            onClick={handleDownloadZip}
            className="inline-flex items-center gap-2 rounded-lg bg-sky-600 px-4 py-2.5 text-xs font-semibold text-white hover:bg-sky-700 transition whitespace-nowrap shrink-0"
          >
            <Download className="h-4 w-4" />
            Download Complete Source ZIP
          </button>
        </div>

        {zipStatus && <div className="text-xs font-medium text-sky-700">{zipStatus}</div>}

        <p className="text-sm text-slate-600 leading-relaxed pt-1">
          <strong>Abstract:</strong> SmartDerma is an explainable deep learning research framework
          that integrates U-Net lesion segmentation, ResNet50 multi-class classification and
          Grad-CAM visual explanations for dermoscopic image analysis.
        </p>
      </section>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="rounded-xl border border-sky-100 bg-white p-6 space-y-3">
          <h3 className="text-base font-bold text-navy-800">Problem Statement & Objectives</h3>
          <p className="text-sm text-slate-600 leading-relaxed">
            Manual dermoscopic screening faces inter-observer variability, background visual noise
            (hair, rulers, illumination gradients), severe class imbalance, and opaque black-box
            predictions. SmartDerma combines automated U-Net lesion localization, weighted ResNet50
            transfer learning, and Grad-CAM visual attribution.
          </p>
          <ul className="list-disc list-inside text-sm text-slate-600 space-y-1">
            <li>Automated binary skin lesion segmentation on ISIC 2018 Task 1.</li>
            <li>Lesion-focused 7-class classification on ISIC 2018 Task 3 (HAM10000).</li>
            <li>Interactive Grad-CAM visual explanations for transparent model inspection.</li>
          </ul>
        </section>

        <section className="rounded-xl border border-sky-100 bg-white p-6 space-y-3">
          <h3 className="text-base font-bold text-navy-800">Contributions, Limitations & Future Scope</h3>
          <ul className="list-disc list-inside text-sm text-slate-600 space-y-1.5">
            <li>
              <strong>Contributions:</strong> Lesion-group-aware dataset splitting, paired
              original-vs-lesion-focused evaluation, and a full-stack explainable prototype.
            </li>
            <li>
              <strong>Limitations:</strong> Experimental prototype trained on retrospective
              dermoscopic datasets; not clinically validated across diverse skin tones or clinical
              settings.
            </li>
            <li>
              <strong>Future Scope:</strong> Probability calibration (temperature scaling),
              Vision Transformer comparison, and clinical metadata fusion.
            </li>
          </ul>
        </section>
      </div>

      <section className="rounded-xl border border-sky-100 bg-white p-6 space-y-3">
        <h3 className="text-base font-bold text-navy-800">
          Technologies Used & Local Execution Commands
        </h3>
        <p className="text-xs text-slate-500">
          Frontend: React, TypeScript, Tailwind CSS, Lucide Icons, Recharts · Backend & ML: Python,
          FastAPI, PyTorch, Torchvision, OpenCV, NumPy, Pandas, Pillow, Scikit-learn, Matplotlib.
        </p>
        <pre className="rounded-lg bg-medical-50 border border-sky-100 p-4 text-xs font-mono text-navy-800 overflow-x-auto">
{`# 1. Unzip downloaded source and install Python dependencies (Windows PowerShell)
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt

# 2. Place checkpoints in models/weights/unet_best.pth and models/weights/classifier_best.pth
# 3. Start FastAPI backend
cd backend && uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# 4. Run automated backend tests
pytest backend/tests/test_api.py -v`}
        </pre>
      </section>

      <form
        onSubmit={handleSave}
        className="rounded-xl border border-sky-100 bg-white p-6 space-y-4"
      >
        <div className="flex items-center justify-between">
          <h3 className="text-base font-bold text-navy-800">
            Student & Project Guide Information (Editable)
          </h3>
          <button
            type="submit"
            className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-4 py-2 text-xs font-semibold text-white hover:bg-sky-700 whitespace-nowrap"
          >
            <Save className="h-3.5 w-3.5" />
            Save Locally
          </button>
        </div>
        {savedNotice && (
          <div className="text-xs font-semibold text-emerald-700">
            Saved in browser local storage.
          </div>
        )}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-sm">
          <input
            type="text"
            value={info.studentName}
            onChange={(e) => setInfo({ ...info, studentName: e.target.value })}
            placeholder="Student Name(s)"
            className="rounded-lg border border-sky-200 px-3 py-2"
          />
          <input
            type="text"
            value={info.rollNumber}
            onChange={(e) => setInfo({ ...info, rollNumber: e.target.value })}
            placeholder="Roll Number"
            className="rounded-lg border border-sky-200 px-3 py-2"
          />
          <input
            type="text"
            value={info.guideName}
            onChange={(e) => setInfo({ ...info, guideName: e.target.value })}
            placeholder="Project Guide Name"
            className="rounded-lg border border-sky-200 px-3 py-2"
          />
          <input
            type="text"
            value={info.institution}
            onChange={(e) => setInfo({ ...info, institution: e.target.value })}
            placeholder="Institution / Department"
            className="rounded-lg border border-sky-200 px-3 py-2"
          />
        </div>
      </form>

      <section className="rounded-xl border border-sky-100 bg-white p-6 space-y-2">
        <h3 className="text-base font-bold text-navy-800">Academic References</h3>
        <ol className="list-decimal list-inside text-xs sm:text-sm text-slate-600 space-y-1.5">
          <li>
            Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for
            Biomedical Image Segmentation. <em>MICCAI</em>, 234–241.
          </li>
          <li>
            He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image
            Recognition. <em>IEEE CVPR</em>, 770–778.
          </li>
          <li>
            Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017).
            Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.{" "}
            <em>IEEE ICCV</em>, 618–626.
          </li>
          <li>
            Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset, a large
            collection of multi-source dermatoscopic images of common pigmented skin lesions.{" "}
            <em>Scientific Data</em>, 5, 180161.
          </li>
          <li>
            Codella, N., Rotemberg, V., Tschandl, P., et al. (2019). Skin Lesion Analysis Toward
            Melanoma Detection 2018: A Challenge Hosted by the International Skin Imaging
            Collaboration (ISIC). <em>arXiv:1902.03368</em>.
          </li>
        </ol>
      </section>
    </div>
  );
};
