import { useState } from "react";
import { motion } from "framer-motion";
import {
  AlertCircle,
  BarChart3,
  Calendar,
  Database,
  FileCheck2,
  Image as ImageIcon,
} from "lucide-react";
import { getEvaluationPlotUrl } from "../../api/client";
import { cn, metricLabel } from "../../lib/utils";
import { getSpecialtyMeta } from "../../lib/constants";
import type { ModelMetadata } from "../../api/types";

interface ModelInfoCardProps {
  metadata: ModelMetadata;
}

const EVAL_PLOTS = [
  { key: "confusion_matrix", label: "Confusion Matrix" },
  { key: "roc_curve", label: "ROC Curve" },
  { key: "shap_summary", label: "SHAP Global Summary" },
  { key: "shap_bar", label: "Mean |SHAP| Importance" },
] as const;

export function ModelInfoCard({ metadata }: ModelInfoCardProps) {
  const specialtyMeta = getSpecialtyMeta(metadata.specialty);
  const [failedPlots, setFailedPlots] = useState<Record<string, boolean>>({});

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      className="space-y-6"
    >
      <div className="glass-card overflow-hidden">
        {/* Header */}
        <div className="px-6 py-4 border-b border-slate-200 dark:border-slate-700/40 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <span className="text-2xl">{specialtyMeta.icon}</span>
            <div>
              <h3 className="font-display text-lg font-bold text-slate-900 dark:text-slate-100">
                {specialtyMeta.label} — {metadata.model_type}
              </h3>
              <p className="text-xs text-slate-500">
                Version {metadata.model_version} · {metadata.supported_conditions.join(", ")}
              </p>
            </div>
          </div>
          <span
            className={cn(
              "inline-flex items-center rounded-full px-3 py-1 text-[10px] font-bold uppercase tracking-wider border",
              metadata.status === "deployed"
                ? "bg-accent-500/10 border-accent-500/25 text-accent-700 dark:text-accent-300"
                : metadata.status === "approved"
                ? "bg-blue-500/10 border-blue-500/25 text-blue-700 dark:text-blue-300"
                : "bg-amber-500/10 border-amber-500/25 text-amber-700 dark:text-amber-300"
            )}
          >
            Status: {metadata.status}
          </span>
        </div>

        <div className="p-6 space-y-6">
          {/* Real Evaluation Metrics */}
          <div>
            <h4 className="text-xs font-bold uppercase tracking-wider text-slate-500 mb-3 flex items-center gap-1.5">
              <BarChart3 size={13} /> Held-Out Evaluation & Cross-Validation Metrics
            </h4>
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
              {Object.entries(metadata.metrics).map(([key, value]) => (
                <div
                  key={key}
                  className="rounded-xl bg-slate-50 dark:bg-slate-800/40 border border-slate-200 dark:border-slate-700/30 px-3.5 py-3 text-center"
                >
                  <p className="text-[10px] font-semibold uppercase text-slate-500">
                    {metricLabel(key)}
                  </p>
                  <p className="mt-1 font-display text-lg font-bold text-slate-900 dark:text-slate-100">
                    {key === "cv_std" ? `±${(value * 100).toFixed(1)}%` : `${(value * 100).toFixed(1)}%`}
                  </p>
                </div>
              ))}
            </div>
          </div>

          {/* Provenance & Artifacts */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="rounded-xl bg-slate-50 dark:bg-slate-800/40 border border-slate-200 dark:border-slate-700/30 px-4 py-3.5">
              <div className="flex items-center gap-1.5 text-[10px] font-bold uppercase text-slate-500 mb-1">
                <Database size={12} /> Dataset Provenance
              </div>
              <p className="text-sm font-semibold text-slate-900 dark:text-slate-200">
                {metadata.dataset_name}
              </p>
              <p className="text-xs text-slate-500 mt-0.5">
                {metadata.dataset_size} samples (
                {Object.entries(metadata.class_distribution)
                  .map(([k, v]) => `${k.replace("_", " ")}: ${v}`)
                  .join(", ")}
                )
              </p>
            </div>

            <div className="rounded-xl bg-slate-50 dark:bg-slate-800/40 border border-slate-200 dark:border-slate-700/30 px-4 py-3.5">
              <div className="flex items-center gap-1.5 text-[10px] font-bold uppercase text-slate-500 mb-1">
                <Calendar size={12} /> Training & XAI
              </div>
              <p className="text-sm font-semibold text-slate-900 dark:text-slate-200">
                {new Date(metadata.training_date).toLocaleDateString()}
              </p>
              <p className="text-xs text-slate-500 mt-0.5">
                Method: {metadata.xai_method.toUpperCase()} TreeExplainer
              </p>
            </div>

            <div className="rounded-xl bg-slate-50 dark:bg-slate-800/40 border border-slate-200 dark:border-slate-700/30 px-4 py-3.5">
              <div className="flex items-center gap-1.5 text-[10px] font-bold uppercase text-slate-500 mb-1">
                <FileCheck2 size={12} /> Artifact SHA-256
              </div>
              <p className="text-xs font-mono text-slate-700 dark:text-slate-300 break-all mt-1">
                {metadata.artifact_hash.slice(0, 24)}…
              </p>
            </div>
          </div>

          {/* Preprocessing & Known Limitations */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div>
              <h4 className="text-xs font-bold uppercase tracking-wider text-slate-500 mb-2.5">
                Fitted Preprocessing Pipeline
              </h4>
              <ol className="space-y-1.5 list-decimal list-inside">
                {metadata.preprocessing_steps.map((step, i) => (
                  <li key={i} className="text-xs text-slate-600 dark:text-slate-400">
                    {step}
                  </li>
                ))}
              </ol>
            </div>

            <div>
              <h4 className="text-xs font-bold uppercase tracking-wider text-slate-500 mb-2.5 flex items-center gap-1.5">
                <AlertCircle size={13} /> Known Limitations
              </h4>
              <ul className="space-y-1.5">
                {metadata.known_limitations.map((lim, i) => (
                  <li
                    key={i}
                    className="flex items-start gap-2 text-xs text-slate-600 dark:text-slate-400 leading-relaxed"
                  >
                    <span className="mt-1.5 h-1.5 w-1.5 rounded-full bg-amber-500/70 shrink-0" />
                    {lim}
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      </div>

      {/* Offline Evaluation Figures */}
      <div className="glass-card p-6">
        <div className="flex items-center gap-2 mb-4">
          <ImageIcon size={16} className="text-accent-600 dark:text-accent-400" />
          <h4 className="text-xs font-bold uppercase tracking-wider text-slate-600 dark:text-slate-400">
            Evaluation Artifacts (Generated During Offline Training)
          </h4>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {EVAL_PLOTS.map((plot) => (
            <div
              key={plot.key}
              className="rounded-xl border border-slate-200 dark:border-slate-700/40 bg-white dark:bg-slate-900/60 p-3"
            >
              <p className="text-xs font-semibold text-slate-700 dark:text-slate-300 mb-2">
                {plot.label}
              </p>
              {failedPlots[plot.key] ? (
                <div className="flex h-48 items-center justify-center rounded-lg bg-slate-100 dark:bg-slate-800/50 text-xs text-slate-500">
                  Plot unavailable
                </div>
              ) : (
                <img
                  src={getEvaluationPlotUrl(metadata.specialty, plot.key)}
                  alt={`${specialtyMeta.label} ${plot.label}`}
                  className="w-full h-auto max-h-72 object-contain rounded-lg bg-white"
                  onError={() =>
                    setFailedPlots((prev) => ({ ...prev, [plot.key]: true }))
                  }
                />
              )}
            </div>
          ))}
        </div>
      </div>
    </motion.div>
  );
}
