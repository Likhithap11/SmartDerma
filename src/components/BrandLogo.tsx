import React from "react";

export const BrandLogo: React.FC<{ compact?: boolean }> = ({ compact = false }) => (
  <div className="flex items-center gap-3 min-w-0">
    <svg
      width="36"
      height="36"
      viewBox="0 0 40 40"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-label="SmartDerma Medical AI Logo"
      className="shrink-0"
    >
      <rect width="40" height="40" rx="10" fill="#0F2942" />
      <circle cx="20" cy="20" r="11.5" stroke="#38BDF8" strokeWidth="1.75" strokeDasharray="3 2" />
      <path
        d="M20 12C15.58 12 12 15.58 12 20C12 24.42 15.58 28 20 28C24.42 28 28 24.42 28 20"
        stroke="#BAE6FD"
        strokeWidth="2"
        strokeLinecap="round"
      />
      <path d="M20 15.5V24.5M15.5 20H24.5" stroke="#38BDF8" strokeWidth="2.2" strokeLinecap="round" />
    </svg>
    {!compact && (
      <div className="leading-tight truncate">
        <div className="text-base font-extrabold tracking-tight text-navy-800 whitespace-nowrap">
          SmartDerma
        </div>
        <div className="text-[11px] font-medium text-sky-700 whitespace-nowrap">
          Explainable Skin AI
        </div>
      </div>
    )}
  </div>
);
