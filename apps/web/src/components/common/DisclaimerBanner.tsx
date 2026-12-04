import { AlertTriangle } from "lucide-react";
import { cn } from "../../lib/utils";

interface DisclaimerBannerProps {
  disclaimers?: string[];
  className?: string;
}

const DEFAULT_DISCLAIMER = [
  "Experimental clinical decision support — not an autonomous diagnosis or medical device.",
  "Always review clinical measurements, patient history, and model explanations before any decision.",
];

export function DisclaimerBanner({ disclaimers, className }: DisclaimerBannerProps) {
  const items = disclaimers && disclaimers.length > 0 ? disclaimers : DEFAULT_DISCLAIMER;
  return (
    <div
      role="note"
      className={cn(
        "rounded-xl border border-amber-300/80 dark:border-amber-500/25 bg-amber-50/90 dark:bg-amber-500/10 px-5 py-4",
        className
      )}
    >
      <div className="flex items-start gap-3">
        <AlertTriangle size={16} className="mt-0.5 text-amber-600 dark:text-amber-400 shrink-0" />
        <div>
          <p className="text-[11px] font-bold uppercase tracking-wider text-amber-800 dark:text-amber-300 mb-1.5">
            Clinical Safety Disclaimer
          </p>
          <ul className="space-y-1">
            {items.map((d, i) => (
              <li key={i} className="text-xs leading-relaxed text-amber-900/85 dark:text-amber-200/80">
                {d}
              </li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
}
