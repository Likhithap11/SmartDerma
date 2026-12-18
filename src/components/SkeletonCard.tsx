import React from "react";

export const SkeletonCard: React.FC<{ heightClass?: string }> = ({ heightClass = "h-48" }) => (
  <div className={`animate-pulse rounded-xl border border-sky-100 bg-white p-5 ${heightClass}`}>
    <div className="h-4 w-1/3 rounded bg-sky-100 mb-4" />
    <div className="h-3 w-2/3 rounded bg-slate-100 mb-3" />
    <div className="h-24 w-full rounded-lg bg-sky-50" />
  </div>
);
