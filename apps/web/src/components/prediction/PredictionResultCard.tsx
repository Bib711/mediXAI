import { useState } from "react";
import { motion } from "framer-motion";
import { AlertTriangle, CheckCircle, ChevronDown, ChevronUp, Clock, Cpu } from "lucide-react";
import { ProbabilityGauge } from "./ProbabilityGauge";
import { LowConfidenceAlert } from "./LowConfidenceAlert";
import { DisclaimerBanner } from "../common/DisclaimerBanner";
import { cn } from "../../lib/utils";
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

  const entries = Object.entries(prediction.probabilities ?? {});

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35 }}
      className="glass-card overflow-hidden print:break-inside-avoid"
    >
      {/* Header strip */}
      <div
        className={cn(
          "px-6 py-3.5 border-b border-slate-200 dark:border-slate-700/40 print:border-slate-300 flex flex-wrap items-center justify-between gap-2",
          isPositiveOutcome
            ? "bg-red-50/80 dark:bg-red-500/10 print:bg-red-50"
            : "bg-accent-50/80 dark:bg-accent-500/10 print:bg-emerald-50"
        )}
      >
        <div className="flex items-center gap-2">
          {isPositiveOutcome ? (
            <AlertTriangle size={16} className="text-red-600 dark:text-red-400 print:text-red-700" />
          ) : (
            <CheckCircle size={16} className="text-accent-600 dark:text-accent-400 print:text-emerald-700" />
          )}
          <span className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300 print:text-slate-800">
            Prediction Output
          </span>
          {modelVersion && (
            <span className="inline-flex items-center gap-1 rounded-full border border-slate-300 dark:border-slate-600/60 bg-white/70 dark:bg-slate-800/60 print:bg-white print:border-slate-300 px-2 py-0.5 text-[10px] font-mono text-slate-600 dark:text-slate-400 print:text-slate-700">
              <Cpu size={10} /> v{modelVersion}
            </span>
          )}
        </div>
        {processingTime != null && (
          <div className="flex items-center gap-1 text-[11px] text-slate-500 font-mono">
            <Clock size={12} />
            {processingTime.toFixed(0)}ms
          </div>
        )}
      </div>

      {/* Main result body */}
      <div className="p-6 print:p-4 space-y-5 print:space-y-3">
        <div className="flex flex-col sm:flex-row print:flex-row sm:items-center print:items-center justify-between gap-6">
          <div className="flex-1 min-w-0">
            <p className="text-xs font-semibold text-slate-500 dark:text-slate-400 print:text-slate-600 mb-1">
              {meta.icon} {meta.label} · {meta.modality}
            </p>
            <h3
              className={cn(
                "font-display text-2xl font-bold",
                isPositiveOutcome
                  ? "text-red-700 dark:text-red-300 print:text-red-700"
                  : "text-accent-700 dark:text-accent-300 print:text-emerald-700"
              )}
            >
              {prediction.label}
            </h3>

            {/* Class Probabilities */}
            {entries.length > 0 && (
              <div className="mt-5 print:mt-3 space-y-2.5">
                <p className="text-[11px] font-bold uppercase tracking-wider text-slate-500 print:text-slate-600">
                  Class Predicted Probabilities (uncalibrated)
                </p>
                {entries.map(([cls, prob]) => {
                  const isRiskClass =
                    cls.includes("disease") && !cls.startsWith("no_");
                  return (
                    <div key={cls} className="flex items-center gap-3">
                      <span className="text-xs font-medium text-slate-600 dark:text-slate-300 print:text-slate-800 w-28 capitalize truncate">
                        {cls.replace(/_/g, " ")}
                      </span>
                      <div className="print-bar-track flex-1 h-2.5 rounded-full bg-slate-200 dark:bg-slate-700/60 overflow-hidden">
                        <div
                          style={{ width: `${Math.max(0, Math.min(100, prob * 100))}%` }}
                          className={cn(
                            "h-full rounded-full transition-all duration-700",
                            isRiskClass
                              ? "print-bar-risk bg-red-500 dark:bg-red-400"
                              : "print-bar-safe bg-accent-600 dark:bg-accent-400"
                          )}
                        />
                      </div>
                      <span className="text-xs font-mono font-semibold text-slate-800 dark:text-slate-200 print:text-slate-900 w-14 text-right">
                        {(prob * 100).toFixed(1)}%
                      </span>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          <ProbabilityGauge
            probability={prediction.probability_display}
            label="Predicted Probability"
            lowConfidence={prediction.low_confidence_flag}
          />
        </div>

        {/* Low-Probability Alert */}
        {prediction.low_confidence_flag && (
          <LowConfidenceAlert
            probability={prediction.probability_display}
            threshold={prediction.flag_threshold}
          />
        )}

        {/* Input Summary — collapsible on screen, always expanded in printed PDF report */}
        {inputSummary && Object.keys(inputSummary).length > 0 && (
          <div className="rounded-xl border border-slate-200 dark:border-slate-700/40 print:border-slate-300 bg-slate-50/70 dark:bg-slate-900/30 print:bg-slate-50">
            <button
              type="button"
              onClick={() => setShowInputs((v) => !v)}
              className="flex w-full items-center justify-between px-4 py-2.5 text-xs font-semibold text-slate-600 dark:text-slate-300 print:text-slate-800"
            >
              <span>Submitted Input Summary ({Object.keys(inputSummary).length} parameters)</span>
              <span className="no-print">
                {showInputs ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
              </span>
            </button>
            <div
              className={cn(
                "grid-cols-2 sm:grid-cols-3 print:grid-cols-3 gap-2.5 px-4 pb-4 pt-2 border-t border-slate-200/70 dark:border-slate-700/40 print:border-slate-300",
                showInputs ? "grid" : "hidden print:grid"
              )}
            >
              {Object.entries(inputSummary).map(([k, v]) => (
                <div key={k} className="text-xs">
                  <span className="text-slate-500 print:text-slate-600 block truncate">{k}</span>
                  <span className="font-mono font-medium text-slate-800 dark:text-slate-200 print:text-slate-900">
                    {String(v)}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}

        <DisclaimerBanner />

        {(assessmentId || timestamp) && (
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500 print:text-slate-600 font-mono pt-1">
            {assessmentId && <span>Assessment ID: {assessmentId}</span>}
            {timestamp && <span>{new Date(timestamp).toLocaleString()}</span>}
          </div>
        )}
      </div>
    </motion.div>
  );
}
