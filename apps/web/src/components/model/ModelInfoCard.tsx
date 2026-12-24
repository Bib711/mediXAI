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
import { SpecialtyIcon } from "../common/SpecialtyIcon";
import type { ModelMetadata } from "../../api/types";

interface ModelInfoCardProps {
  metadata: ModelMetadata;
}

const CARDIOLOGY_PLOTS = [
  { key: "confusion_matrix", label: "Confusion Matrix" },
  { key: "roc_curve", label: "ROC Curve" },
  { key: "pr_curve", label: "Precision-Recall Curve" },
  { key: "calibration_curve", label: "Calibration Curve (OOF Platt)" },
  { key: "shap_summary", label: "SHAP Global Summary" },
  { key: "shap_bar", label: "Mean |SHAP| Importance" },
] as const;

const PULMONOLOGY_PLOTS = [
  { key: "roc_curve", label: "Validation ROC Curves" },
  { key: "pr_curve", label: "Validation PR Curves" },
  { key: "calibration_curve", label: "Validation Calibration Curves" },
  { key: "per_class_metrics", label: "Per-Class Validation Metrics" },
] as const;

const OSTEOLOGY_PLOTS = [
  { key: "osteology_examples", label: "Grad-CAM & LIME Suite Examples" },
  { key: "fracture_examples", label: "FracAtlas Fracture Examples" },
] as const;

function formatMetricDisplay(key: string, value: number): string {
  if (key === "cpu_latency_ms") return `${value.toFixed(1)} ms`;
  if (key === "evaluated_class_count") return `${Math.round(value)}`;
  if (key === "cv_std") return `±${(value * 100).toFixed(1)}%`;
  if (key === "knee_oa_qwk") return value.toFixed(3);
  return `${(value * 100).toFixed(1)}%`;
}

export function ModelInfoCard({ metadata }: ModelInfoCardProps) {
  const specialtyMeta = getSpecialtyMeta(metadata.specialty);
  const [failedPlots, setFailedPlots] = useState<Record<string, boolean>>({});
  const plotsToRender =
    metadata.specialty === "pulmonology"
      ? PULMONOLOGY_PLOTS
      : metadata.specialty === "osteology"
      ? OSTEOLOGY_PLOTS
      : CARDIOLOGY_PLOTS;
  const conditionsSummary =
    metadata.supported_conditions.length > 0
      ? metadata.supported_conditions.join(", ")
      : specialtyMeta.modality;
  const displayedLimitations = metadata.known_limitations;

  return (
    <motion.div
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="space-y-6"
    >
      <div className="surface-card overflow-hidden">
        {/* Header */}
        <div className="px-6 py-4 border-b border-border flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div
              className={cn(
                "flex h-10 w-10 items-center justify-center rounded-lg border",
                specialtyMeta.badgeBgClass,
                specialtyMeta.badgeTextClass
              )}
            >
              <SpecialtyIcon name={specialtyMeta.iconName} size={18} />
            </div>
            <div>
              <h3 className="font-display text-base font-semibold text-foreground">
                {specialtyMeta.label} — {metadata.model_type}
              </h3>
              <p className="text-xs text-muted-foreground">
                Version{" "}
                <span className="font-mono">
                  {/^\d/.test(metadata.model_version)
                    ? `v${metadata.model_version}`
                    : metadata.model_version}
                </span>{" "}
                · {conditionsSummary}
              </p>
            </div>
          </div>
          <span
            className={cn(
              "inline-flex items-center rounded-full px-2.5 py-0.5 text-[10px] font-mono font-semibold uppercase tracking-wider border",
              metadata.status === "deployed"
                ? "bg-emerald-500/10 border-emerald-500/25 text-emerald-600 dark:text-emerald-400"
                : metadata.status === "approved"
                ? "bg-blue-500/10 border-blue-500/25 text-blue-600 dark:text-blue-400"
                : "bg-amber-500/10 border-amber-500/25 text-amber-600 dark:text-amber-300"
            )}
          >
            Status: {metadata.status}
          </span>
        </div>

        <div className="p-6 space-y-6">
          {/* Evaluation Metrics Strip */}
          <div>
            <h4 className="text-xs font-mono uppercase tracking-wider text-muted-foreground mb-3 flex items-center gap-1.5">
              <BarChart3 size={13} /> Held-Out Evaluation & Cross-Validation Metrics
            </h4>
            <div className="grid grid-cols-2 sm:grid-cols-4 xl:grid-cols-7 gap-2.5">
              {Object.entries(metadata.metrics).map(([key, value]) => (
                <div
                  key={key}
                  className="rounded-lg border border-border bg-background px-3 py-3 text-center"
                >
                  <p className="text-[10px] font-mono uppercase text-muted-foreground">
                    {metricLabel(key)}
                  </p>
                  <p className="mt-1 font-display text-lg font-semibold text-foreground tabular-nums">
                    {formatMetricDisplay(key, value)}
                  </p>
                </div>
              ))}
            </div>
          </div>

          {/* Provenance & Artifacts */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="rounded-lg border border-border bg-background px-4 py-3.5">
              <div className="flex items-center gap-1.5 text-[10px] font-mono uppercase text-muted-foreground mb-1">
                <Database size={12} /> Dataset Provenance
              </div>
              <p className="text-sm font-semibold text-foreground">{metadata.dataset_name}</p>
              <p className="text-xs text-muted-foreground mt-0.5 tabular-nums">
                {metadata.dataset_size} samples (
                {Object.entries(metadata.class_distribution)
                  .map(([k, v]) => `${k.replace("_", " ")}: ${v}`)
                  .join(", ")}
                )
              </p>
            </div>

            <div className="rounded-lg border border-border bg-background px-4 py-3.5">
              <div className="flex items-center gap-1.5 text-[10px] font-mono uppercase text-muted-foreground mb-1">
                <Calendar size={12} /> Training & XAI
              </div>
              <p className="text-sm font-semibold text-foreground">
                {new Date(metadata.training_date).toLocaleDateString()}
              </p>
              <p className="text-xs text-muted-foreground mt-0.5">
                Method:{" "}
                {metadata.xai_method === "shap"
                  ? "SHAP TreeExplainer"
                  : metadata.xai_method.toUpperCase()}
              </p>
            </div>

            <div className="rounded-lg border border-border bg-background px-4 py-3.5">
              <div className="flex items-center gap-1.5 text-[10px] font-mono uppercase text-muted-foreground mb-1">
                <FileCheck2 size={12} /> Artifact SHA-256
              </div>
              <p className="text-xs font-mono text-foreground break-all mt-1">
                {metadata.artifact_hash.slice(0, 24)}…
              </p>
            </div>
          </div>

          {/* Preprocessing & Known Limitations */}
          <div className={cn("grid grid-cols-1 gap-6", displayedLimitations.length > 0 && "md:grid-cols-2")}>
            <div>
              <h4 className="text-xs font-mono uppercase tracking-wider text-muted-foreground mb-2.5">
                Fitted Preprocessing Pipeline
              </h4>
              <ol className="space-y-1.5 list-decimal list-inside">
                {metadata.preprocessing_steps.map((step, i) => (
                  <li key={i} className="text-xs text-muted-foreground">
                    {step}
                  </li>
                ))}
              </ol>
            </div>

            {displayedLimitations.length > 0 && (
              <div>
                <h4 className="text-xs font-mono uppercase tracking-wider text-muted-foreground mb-2.5 flex items-center gap-1.5">
                  <AlertCircle size={13} /> Known Limitations
                </h4>
                <ul className="space-y-1.5">
                  {displayedLimitations.map((lim, i) => (
                    <li
                      key={i}
                      className="flex items-start gap-2 text-xs text-muted-foreground leading-relaxed"
                    >
                      <span className="mt-1.5 h-1.5 w-1.5 rounded-full bg-amber-500 shrink-0" />
                      {lim}
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Offline Evaluation Figures */}
      <div className="surface-card p-6">
        <div className="flex items-center gap-2 mb-4">
          <ImageIcon size={15} className="text-muted-foreground" />
          <h4 className="text-xs font-mono uppercase tracking-wider text-muted-foreground">
            Evaluation Artifacts (Generated During Offline Training)
          </h4>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {plotsToRender.map((plot) => (
            <div key={plot.key} className="rounded-lg border border-border bg-background p-3">
              <p className="text-xs font-medium text-foreground mb-2">{plot.label}</p>
              {failedPlots[plot.key] ? (
                <div className="flex h-48 items-center justify-center rounded-md bg-muted text-xs text-muted-foreground">
                  Plot unavailable
                </div>
              ) : (
                <img
                  src={getEvaluationPlotUrl(metadata.specialty, plot.key)}
                  alt={`${specialtyMeta.label} ${plot.label}`}
                  className="w-full h-auto max-h-72 object-contain rounded-md bg-white"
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
