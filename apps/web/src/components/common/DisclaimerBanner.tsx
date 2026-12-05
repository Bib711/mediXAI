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
        "rounded-xl border border-amber-500/30 bg-amber-500/5 dark:bg-amber-500/[0.06] px-4 py-3.5",
        className
      )}
    >
      <div className="flex items-start gap-3">
        <AlertTriangle size={15} className="mt-0.5 text-amber-600 dark:text-amber-400 shrink-0" />
        <div>
          <p className="text-[11px] font-mono font-semibold uppercase tracking-wider text-amber-700 dark:text-amber-300 mb-1">
            Clinical Safety Disclaimer
          </p>
          <ul className="space-y-0.5">
            {items.map((d, i) => (
              <li key={i} className="text-xs leading-relaxed text-muted-foreground">
                {d}
              </li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
}
