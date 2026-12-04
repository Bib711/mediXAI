import { useState } from "react";
import { motion } from "framer-motion";
import { Info, Sparkles } from "lucide-react";
import { FeatureChart } from "./FeatureChart";
import { DisclaimerBanner } from "../common/DisclaimerBanner";
import type { ExplanationData } from "../../api/types";

interface ExplanationViewProps {
  explanation?: ExplanationData | null;
}

export function ExplanationView({ explanation }: ExplanationViewProps) {
  const [imageError, setImageError] = useState(false);

  if (!explanation) {
    return (
      <div className="glass-card p-6">
        <div className="flex items-center gap-2 mb-2">
          <Sparkles size={16} className="text-slate-400" />
          <h3 className="text-xs font-bold uppercase tracking-wider text-slate-500">
            AI Explanation Unavailable
          </h3>
        </div>
        <p className="text-sm text-slate-600 dark:text-slate-400">
          Prediction completed, but a feature explanation could not be attached for this record.
        </p>
      </div>
    );
  }

  const imageSrc = explanation.heatmap ?? explanation.force_plot ?? explanation.summary_plot;

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35, delay: 0.1 }}
      className="glass-card overflow-hidden print:break-before-page print:break-inside-avoid"
    >
      <div className="flex items-center justify-between px-6 py-4 print:px-5 print:py-2.5 border-b border-slate-200 dark:border-slate-700/40">
        <div className="flex items-center gap-2">
          <Sparkles size={16} className="text-purple-600 dark:text-purple-400" />
          <span className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300">
            Explainable AI Analysis
          </span>
        </div>
        <span className="inline-flex items-center rounded-full bg-purple-500/10 border border-purple-500/25 px-2.5 py-0.5 text-[10px] font-bold text-purple-700 dark:text-purple-300 uppercase tracking-wider">
          {explanation.method}
        </span>
      </div>

      <div className="p-6 space-y-6 print:p-4 print:space-y-3">
        {/* Explanation summary */}
        <div className="flex gap-3 rounded-xl bg-slate-50 dark:bg-slate-800/40 border border-slate-200 dark:border-slate-700/40 px-4 py-3.5">
          <Info size={16} className="mt-0.5 text-blue-600 dark:text-blue-400 shrink-0" />
          <p className="text-sm leading-relaxed text-slate-700 dark:text-slate-300">
            {explanation.explanation_text}
          </p>
        </div>

        {/* Tabular feature attributions */}
        {explanation.feature_contributions &&
          explanation.feature_contributions.length > 0 && (
            <FeatureChart contributions={explanation.feature_contributions} />
          )}

        {/* Seam for future Grad-CAM / base64 visualization */}
        {imageSrc && !imageError && (
          <div className="rounded-xl border border-slate-200 dark:border-slate-700/40 p-3 bg-slate-50 dark:bg-slate-900/40">
            <img
              src={imageSrc.startsWith("data:") ? imageSrc : `data:image/png;base64,${imageSrc}`}
              alt="Model explanation visual attribution"
              className="mx-auto max-h-80 rounded-lg object-contain"
              onError={() => setImageError(true)}
            />
          </div>
        )}
        {imageSrc && imageError && (
          <p className="text-xs text-amber-600 dark:text-amber-400">
            Explanation chart could not be displayed, but text attributions remain available above.
          </p>
        )}

        <DisclaimerBanner
          disclaimers={
            explanation.disclaimers && explanation.disclaimers.length > 0
              ? explanation.disclaimers
              : [
                  "SHAP values explain model behavior relative to training baseline — not medical causation.",
                  "Experimental clinical decision support — not a medical diagnosis.",
                ]
          }
        />
      </div>
    </motion.div>
  );
}
