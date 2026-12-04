import { AlertTriangle } from "lucide-react";
import { cn } from "../../lib/utils";

interface ErrorStateProps {
  message: string;
  title?: string;
  className?: string;
  onRetry?: () => void;
}

export function ErrorState({
  message,
  title = "Unable to complete request",
  className,
  onRetry,
}: ErrorStateProps) {
  return (
    <div
      role="alert"
      className={cn(
        "rounded-xl border border-red-300 dark:border-red-500/25 bg-red-50 dark:bg-red-500/10 px-5 py-4",
        className
      )}
    >
      <div className="flex items-start gap-3">
        <AlertTriangle size={18} className="mt-0.5 text-red-600 dark:text-red-400 shrink-0" />
        <div className="flex-1 min-w-0">
          <p className="text-sm font-semibold text-red-800 dark:text-red-300">{title}</p>
          <p className="mt-1 text-xs text-red-700/90 dark:text-red-400/90">{message}</p>
        </div>
        {onRetry && (
          <button
            type="button"
            onClick={onRetry}
            className="shrink-0 rounded-lg border border-red-300 dark:border-red-500/30 bg-white dark:bg-red-500/15 px-3 py-1.5 text-xs font-semibold text-red-700 dark:text-red-300 hover:bg-red-100 dark:hover:bg-red-500/25 transition-colors"
          >
            Retry
          </button>
        )}
      </div>
    </div>
  );
}
