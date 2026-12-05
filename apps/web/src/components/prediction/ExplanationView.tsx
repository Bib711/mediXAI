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
      <div className="surface-card p-5">
        <div className="flex items-center gap-2 mb-2">
          <Sparkles size={15} className="text-muted-foreground" />
          <h3 className="text-xs font-mono font-semibold uppercase tracking-wider text-muted-foreground">
            AI Explanation Unavailable
          </h3>
        </div>
        <p className="text-sm text-muted-foreground">
          Prediction completed, but a feature explanation could not be attached for this record.
        </p>
      </div>
    );
  }

  const imageSrc = explanation.heatmap ?? explanation.force_plot ?? explanation.summary_plot;

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25, delay: 0.05 }}
      className="surface-card overflow-hidden print:break-before-page print:break-inside-avoid"
    >
      <div className="flex items-center justify-between px-5 py-3.5 print:px-5 print:py-2.5 border-b border-border">
        <div className="flex items-center gap-2">
          <Sparkles size={15} className="text-muted-foreground" />
          <span className="text-xs font-mono font-semibold uppercase tracking-wider text-foreground">
            Explainable AI Analysis
          </span>
        </div>
        <span className="inline-flex items-center rounded border border-border bg-background px-2 py-0.5 text-[10px] font-mono font-semibold text-foreground uppercase tracking-wider">
          {explanation.method}
        </span>
      </div>

      <div className="p-5 space-y-5 print:p-4 print:space-y-3">
        {/* Explanation summary */}
        <div className="flex gap-3 rounded-lg bg-background border border-border px-4 py-3">
          <Info size={15} className="mt-0.5 text-muted-foreground shrink-0" />
          <p className="text-xs sm:text-sm leading-relaxed text-foreground">
            {explanation.explanation_text}
          </p>
        </div>

        {/* Tabular feature attributions */}
        {explanation.feature_contributions &&
          explanation.feature_contributions.length > 0 && (
            <FeatureChart contributions={explanation.feature_contributions} />
          )}

        {/* Seam for Grad-CAM / base64 visualization */}
        {imageSrc && !imageError && (
          <div className="rounded-lg border border-border p-3 bg-background">
            <img
              src={imageSrc.startsWith("data:") ? imageSrc : `data:image/png;base64,${imageSrc}`}
              alt="Model explanation visual attribution"
              className="mx-auto max-h-80 rounded-md object-contain"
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
