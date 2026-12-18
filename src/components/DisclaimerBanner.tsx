import React from "react";
import { AlertTriangle } from "lucide-react";
import { MEDICAL_DISCLAIMER_TEXT } from "../types/smartderma";

export const DisclaimerBanner: React.FC<{ compact?: boolean }> = ({ compact = false }) => (
  <div
    role="note"
    aria-label="Medical Disclaimer"
    className={`rounded-xl border border-amber-200 bg-amber-50/90 text-amber-950 ${
      compact ? "px-4 py-3 text-xs" : "p-4 text-sm"
    } flex items-start gap-3`}
  >
    <AlertTriangle className="h-5 w-5 shrink-0 text-amber-600 mt-0.5" />
    <div className="leading-relaxed">
      <span className="font-semibold">Research Prototype & Medical Disclaimer: </span>
      {MEDICAL_DISCLAIMER_TEXT}
    </div>
  </div>
);
