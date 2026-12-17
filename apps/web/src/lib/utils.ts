import { clsx, type ClassValue } from "clsx";

/** Merge class names (clsx wrapper for consistency). */
export function cn(...inputs: ClassValue[]) {
  return clsx(inputs);
}

/** Normalize a probability/score that may be [0, 1] or legacy [0, 100] into [0, 1]. */
export function normalizeUnitProbability(p: number): number {
  if (typeof p !== "number" || !Number.isFinite(p) || p <= 0) return 0;
  const unit = p > 1 && p <= 100 ? p / 100 : p;
  return Math.max(0, Math.min(1, unit));
}

/** Format a probability (0..1 or legacy 0..100) as a bounded 0.0%–100.0% string. */
export function formatProbability(p: number): string {
  return `${(normalizeUnitProbability(p) * 100).toFixed(1)}%`;
}

/** Format a date string to locale display. */
export function formatDate(iso: string | undefined): string {
  if (!iso) return "—";
  return new Date(iso).toLocaleDateString("en-US", {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

/** Capitalize first letter. */
export function capitalize(s: string): string {
  return s.charAt(0).toUpperCase() + s.slice(1);
}

/** Truncate text with ellipsis. */
export function truncate(s: string, max: number): string {
  return s.length > max ? s.slice(0, max) + "…" : s;
}

/** Map specialty name to its accent color class. */
export function specialtyColor(name: string): string {
  const map: Record<string, string> = {
    cardiology: "text-red-400",
    neurology: "text-purple-400",
    pulmonology: "text-blue-400",
    osteology: "text-amber-400",
  };
  return map[name] ?? "text-accent-400";
}

/** Map specialty name to its bg color. */
export function specialtyBg(name: string): string {
  const map: Record<string, string> = {
    cardiology: "bg-red-500/10 border-red-500/20",
    neurology: "bg-purple-500/10 border-purple-500/20",
    pulmonology: "bg-blue-500/10 border-blue-500/20",
    osteology: "bg-amber-500/10 border-amber-500/20",
  };
  return map[name] ?? "bg-accent-500/10 border-accent-500/20";
}

/** Map specialty name to its icon emoji (placeholder). */
export function specialtyIcon(name: string): string {
  const map: Record<string, string> = {
    cardiology: "🫀",
    neurology: "🧠",
    pulmonology: "🫁",
    osteology: "🦴",
  };
  return map[name] ?? "🔬";
}

/** Metric display name mapping. */
export function metricLabel(key: string): string {
  const map: Record<string, string> = {
    accuracy: "Accuracy",
    precision: "Precision",
    recall: "Recall",
    f1: "F1 Score",
    roc_auc: "ROC AUC",
    cv_mean: "CV Mean",
    cv_std: "CV Std",
  };
  return map[key] ?? key;
}
