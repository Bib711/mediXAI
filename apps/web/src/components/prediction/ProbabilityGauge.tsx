import { useEffect, useState } from "react";
import { cn, normalizeUnitProbability } from "../../lib/utils";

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
  size = 132,
  className,
}: ProbabilityGaugeProps) {
  const [mounted, setMounted] = useState(false);
  useEffect(() => {
    setMounted(true);
  }, []);

  const clamped = normalizeUnitProbability(probability);
  const radius = 40;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference - clamped * circumference;
  const percentage = (clamped * 100).toFixed(1);

  const color = lowConfidence
    ? "stroke-amber-500 dark:stroke-amber-400 print:stroke-amber-600"
    : clamped >= 0.8
    ? "stroke-emerald-600 dark:stroke-emerald-400 print:stroke-emerald-600"
    : "stroke-blue-600 dark:stroke-blue-400 print:stroke-blue-600";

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
          y="47"
          textAnchor="middle"
          className="gauge-value fill-foreground font-mono text-[16px] font-semibold tabular-nums"
        >
          {percentage}%
        </text>
        <text
          x="50"
          y="60"
          textAnchor="middle"
          className="gauge-label fill-muted-foreground font-mono text-[7px] uppercase tracking-wider"
        >
          probability
        </text>
      </svg>
      {label && (
        <p className="mt-1.5 text-xs font-medium text-foreground print:text-slate-800">
          {label}
        </p>
      )}
      {lowConfidence && (
        <span className="mt-1 inline-flex items-center gap-1 rounded-full bg-amber-500/10 border border-amber-500/25 px-2.5 py-0.5 text-[10px] font-mono font-semibold text-amber-600 dark:text-amber-400 print:text-amber-800">
          Low-Probability Flag
        </span>
      )}
    </div>
  );
}
