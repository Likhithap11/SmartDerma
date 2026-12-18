import React from "react";
import { CheckCircle2, Loader2, XCircle } from "lucide-react";

interface StatusBadgeProps {
  label: string;
  ok: boolean;
  loading?: boolean;
}

export const StatusBadge: React.FC<StatusBadgeProps> = ({ label, ok, loading = false }) => (
  <span
    className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-medium border whitespace-nowrap shrink-0 ${
      loading
        ? "bg-slate-50 text-slate-600 border-slate-200"
        : ok
        ? "bg-emerald-50 text-emerald-800 border-emerald-200"
        : "bg-rose-50 text-rose-800 border-rose-200"
    }`}
  >
    {loading ? (
      <Loader2 className="h-3.5 w-3.5 animate-spin text-slate-500" />
    ) : ok ? (
      <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />
    ) : (
      <XCircle className="h-3.5 w-3.5 text-rose-600" />
    )}
    {label}
  </span>
);
