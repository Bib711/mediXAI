import { useEffect, useState } from "react";
import { cn } from "../../lib/utils";

interface ProbabilityGaugeProps {
  probability: number;
  label?: string;
  lowConfidence: boolean;
  size?: number;
  className?: string;
}

export function ProbabilityGauge({
  probability,
  label,
  lowConfidence,
  size = 136,
  className,
}: ProbabilityGaugeProps) {
  const [mounted, setMounted] = useState(false);
  useEffect(() => {
    setMounted(true);
  }, []);

  const clamped = Math.max(0, Math.min(1, probability));
  const radius = 40;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference - clamped * circumference;
  const percentage = (clamped * 100).toFixed(1);

  const color = lowConfidence
    ? "stroke-amber-500 dark:stroke-amber-400 print:stroke-amber-600"
    : clamped >= 0.8
    ? "stroke-accent-600 dark:stroke-accent-400 print:stroke-emerald-600"
    : "stroke-blue-500 dark:stroke-blue-400 print:stroke-blue-600";

  return (
    <div className={cn("flex flex-col items-center shrink-0", className)}>
      <svg
        width={size}
        height={size}
        viewBox="0 0 100 100"
        aria-label={`Predicted probability ${percentage} percent`}
      >
        <circle cx="50" cy="50" r={radius} className="gauge-track" />
        <circle
          cx="50"
          cy="50"
          r={radius}
          className={cn("gauge-fill", color)}
          strokeDasharray={circumference}
          strokeDashoffset={mounted ? offset : circumference}
          transform="rotate(-90 50 50)"
        />
        <text
          x="50"
          y="46"
          textAnchor="middle"
          className="gauge-value fill-slate-900 dark:fill-white font-display text-[17px] font-bold"
        >
          {percentage}%
        </text>
        <text
          x="50"
          y="60"
          textAnchor="middle"
          className="gauge-label fill-slate-500 dark:fill-slate-400 text-[7px] uppercase tracking-wider"
        >
          probability
        </text>
      </svg>
      {label && (
        <p className="mt-1.5 text-xs font-semibold text-slate-700 dark:text-slate-300 print:text-slate-800">
          {label}
        </p>
      )}
      {lowConfidence && (
        <span className="mt-1 inline-flex items-center gap-1 rounded-full bg-amber-500/10 border border-amber-500/25 px-2.5 py-0.5 text-[10px] font-bold text-amber-700 dark:text-amber-400 print:text-amber-800">
          Low-Probability Flag
        </span>
      )}
    </div>
  );
}
