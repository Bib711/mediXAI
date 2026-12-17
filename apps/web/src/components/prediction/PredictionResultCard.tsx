import { useState } from "react";
import { motion } from "framer-motion";
import { AlertTriangle, CheckCircle, ChevronDown, ChevronUp, Clock, Cpu } from "lucide-react";
import { ProbabilityGauge } from "./ProbabilityGauge";
import { LowConfidenceAlert } from "./LowConfidenceAlert";
import { DisclaimerBanner } from "../common/DisclaimerBanner";
import { SpecialtyIcon } from "../common/SpecialtyIcon";
import { cn, normalizeUnitProbability } from "../../lib/utils";
import { getSpecialtyMeta } from "../../lib/constants";
import type { PredictionData } from "../../api/types";

interface PredictionResultCardProps {
  prediction: PredictionData;
  specialty: string;
  assessmentId?: string;
  modelVersion?: string | null;
  processingTime?: number | null;
  inputSummary?: Record<string, unknown> | null;
  timestamp?: string | null;
}

export function PredictionResultCard({
  prediction,
  specialty,
  assessmentId,
  modelVersion,
  processingTime,
  inputSummary,
  timestamp,
}: PredictionResultCardProps) {
  const [showInputs, setShowInputs] = useState(false);
  const meta = getSpecialtyMeta(specialty);
  const isPositiveOutcome =
    prediction.prediction_class === 1 ||
    (prediction.label.toLowerCase().includes("detected") &&
      !prediction.label.toLowerCase().includes("no "));

  const isPulmonology = specialty === "pulmonology";
  const entries = Object.entries(prediction.probabilities ?? {});
  const normalizedDisplayProbability = normalizeUnitProbability(
    prediction.probability_display
  );

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="surface-card overflow-hidden print:break-inside-avoid"
    >
      {/* Header strip */}
      <div
        className={cn(
          "px-5 py-3 border-b border-border print:border-slate-300 flex flex-wrap items-center justify-between gap-2",
          isPositiveOutcome
            ? "bg-red-500/[0.06] print:bg-red-50"
            : "bg-emerald-500/[0.06] print:bg-emerald-50"
        )}
      >
        <div className="flex items-center gap-2">
          {isPositiveOutcome ? (
            <AlertTriangle size={15} className="text-red-500 dark:text-red-400 print:text-red-700" />
          ) : (
            <CheckCircle size={15} className="text-emerald-600 dark:text-emerald-400 print:text-emerald-700" />
          )}
          <span className="text-xs font-mono font-semibold uppercase tracking-wider text-foreground print:text-slate-800">
            Prediction Output
          </span>
          {modelVersion && (
            <span className="inline-flex items-center gap-1 rounded border border-border bg-background print:bg-white print:border-slate-300 px-2 py-0.5 text-[10px] font-mono text-muted-foreground print:text-slate-700">
              <Cpu size={10} /> {/^\d/.test(modelVersion) ? `v${modelVersion}` : modelVersion}
            </span>
          )}
        </div>
        {processingTime != null && (
          <div className="flex items-center gap-1 text-[11px] text-muted-foreground font-mono tabular-nums">
            <Clock size={12} />
            {processingTime.toFixed(0)}ms
          </div>
        )}
      </div>

      {/* Main result body */}
      <div className="p-5 print:p-4 space-y-5 print:space-y-3">
        <div className="flex flex-col sm:flex-row print:flex-row sm:items-center print:items-center justify-between gap-6">
          <div className="flex-1 min-w-0">
            <div className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground print:text-slate-600 mb-1">
              <SpecialtyIcon name={meta.iconName} size={13} className={meta.badgeTextClass} />
              <span>
                {meta.label} · {meta.modality}
              </span>
            </div>
            <h3
              className={cn(
                "font-display text-2xl font-semibold tracking-tight",
                isPositiveOutcome
                  ? "text-red-600 dark:text-red-400 print:text-red-700"
                  : "text-emerald-600 dark:text-emerald-400 print:text-emerald-700"
              )}
            >
              {prediction.label}
            </h3>

            {/* Class Probabilities / Finding Scores */}
            {entries.length > 0 && (
              <div className="mt-4 print:mt-3 space-y-2.5">
                <p className="text-[10px] font-mono uppercase tracking-wider text-muted-foreground print:text-slate-600">
                  {isPulmonology
                    ? "Top Finding Scores (Calibrated)"
                    : "Class Predicted Probabilities (Uncalibrated)"}
                </p>
                {entries.map(([cls, prob], index) => {
                  const unitProb = normalizeUnitProbability(prob);
                  const pct = Number((unitProb * 100).toFixed(1));
                  const isRiskClass = isPulmonology
                    ? (isPositiveOutcome && index === 0) ||
                      unitProb >= normalizeUnitProbability(prediction.flag_threshold)
                    : cls.includes("disease") && !cls.startsWith("no_");
                  return (
                    <div key={cls} className="flex items-center gap-3">
                      <span
                        title={cls.replace(/_/g, " ")}
                        className="text-xs font-medium text-foreground print:text-slate-800 w-36 sm:w-44 shrink-0 capitalize truncate"
                      >
                        {cls.replace(/_/g, " ")}
                      </span>
                      <div className="print-bar-track flex-1 h-2 rounded-full bg-muted overflow-hidden">
                        <div
                          data-testid={`prob-bar-${cls}`}
                          style={{ width: `${pct}%` }}
                          className={cn(
                            "h-full rounded-full transition-all duration-700",
                            isRiskClass
                              ? "print-bar-risk bg-red-500"
                              : isPulmonology
                              ? "bg-zinc-400 dark:bg-zinc-500"
                              : "print-bar-safe bg-emerald-500"
                          )}
                        />
                      </div>
                      <span className="text-xs font-mono font-semibold text-foreground print:text-slate-900 w-14 text-right tabular-nums shrink-0">
                        {pct.toFixed(1)}%
                      </span>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          <ProbabilityGauge
            probability={normalizedDisplayProbability}
            label={isPulmonology ? "Top Finding Score" : "Predicted Probability"}
            lowConfidence={prediction.low_confidence_flag}
          />
        </div>

        {prediction.low_confidence_flag && (
          <LowConfidenceAlert
            probability={prediction.probability_display}
            threshold={prediction.flag_threshold}
          />
        )}

        {/* Input Summary — collapsible on screen, always expanded in printed PDF */}
        {inputSummary && Object.keys(inputSummary).length > 0 && (
          <div className="rounded-lg border border-border print:border-slate-300 bg-background print:bg-slate-50">
            <button
              type="button"
              onClick={() => setShowInputs((v) => !v)}
              className="flex w-full items-center justify-between px-4 py-2.5 text-xs font-medium text-muted-foreground hover:text-foreground print:text-slate-800 transition-colors"
            >
              <span>Submitted Input Summary ({Object.keys(inputSummary).length} parameters)</span>
              <span className="no-print">
                {showInputs ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
              </span>
            </button>
            <div
              className={cn(
                "grid-cols-2 sm:grid-cols-3 print:grid-cols-3 gap-2.5 px-4 pb-3.5 pt-2 border-t border-border print:border-slate-300",
                showInputs ? "grid" : "hidden print:grid"
              )}
            >
              {Object.entries(inputSummary).map(([k, v]) => (
                <div key={k} className="text-xs">
                  <span className="text-muted-foreground print:text-slate-600 block truncate">
                    {k}
                  </span>
                  <span className="font-mono font-medium text-foreground print:text-slate-900 tabular-nums">
                    {String(v)}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}

        <DisclaimerBanner />

        {(assessmentId || timestamp) && (
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-muted-foreground print:text-slate-600 font-mono pt-1">
            {assessmentId && <span>Assessment ID: {assessmentId}</span>}
            {timestamp && <span>{new Date(timestamp).toLocaleString()}</span>}
          </div>
        )}
      </div>
    </motion.div>
  );
}
