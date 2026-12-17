import { AlertTriangle } from "lucide-react";
import { motion } from "framer-motion";
import { normalizeUnitProbability } from "../../lib/utils";

interface LowConfidenceAlertProps {
  probability: number;
  threshold: number;
}

export function LowConfidenceAlert({ probability, threshold }: LowConfidenceAlertProps) {
  const unitProb = normalizeUnitProbability(probability);
  const unitThreshold = normalizeUnitProbability(threshold);
  return (
    <motion.div
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      role="alert"
      className="flex items-start gap-3 rounded-lg border border-amber-500/30 bg-amber-500/5 px-4 py-3"
    >
      <AlertTriangle size={15} className="mt-0.5 text-amber-600 dark:text-amber-400 shrink-0" />
      <div>
        <p className="text-xs font-semibold text-amber-700 dark:text-amber-300">
          Low-Probability Flag Triggered
        </p>
        <p className="mt-0.5 text-xs text-muted-foreground leading-relaxed tabular-nums">
          Highest predicted class probability ({(unitProb * 100).toFixed(1)}%) is below the
          configured review threshold ({(unitThreshold * 100).toFixed(0)}%). Additional clinical review
          is strongly recommended.
        </p>
      </div>
    </motion.div>
  );
}
