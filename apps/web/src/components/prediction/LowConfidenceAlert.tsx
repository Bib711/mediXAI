import { AlertTriangle } from "lucide-react";
import { motion } from "framer-motion";

interface LowConfidenceAlertProps {
  probability: number;
  threshold: number;
}

export function LowConfidenceAlert({ probability, threshold }: LowConfidenceAlertProps) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      role="alert"
      className="flex items-start gap-3 rounded-xl border border-amber-400/50 dark:border-amber-500/30 bg-amber-50 dark:bg-amber-500/10 px-4 py-3"
    >
      <AlertTriangle size={16} className="mt-0.5 text-amber-600 dark:text-amber-400 shrink-0" />
      <div>
        <p className="text-xs font-bold text-amber-900 dark:text-amber-300">
          Low-Probability Flag Triggered
        </p>
        <p className="mt-0.5 text-xs text-amber-800/90 dark:text-amber-200/80 leading-relaxed">
          Highest predicted class probability ({(probability * 100).toFixed(1)}%) is below the
          configured review threshold ({(threshold * 100).toFixed(0)}%). Additional clinical review
          is strongly recommended.
        </p>
      </div>
    </motion.div>
  );
}
