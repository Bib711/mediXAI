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
        "rounded-xl border border-red-500/30 bg-red-500/5 px-5 py-4",
        className
      )}
    >
      <div className="flex items-start gap-3">
        <AlertTriangle size={16} className="mt-0.5 text-red-500 dark:text-red-400 shrink-0" />
        <div className="flex-1 min-w-0">
          <p className="text-sm font-semibold text-red-600 dark:text-red-300">{title}</p>
          <p className="mt-1 text-xs text-muted-foreground">{message}</p>
        </div>
        {onRetry && (
          <button
            type="button"
            onClick={onRetry}
            className="btn-secondary shrink-0 px-3 py-1.5 border-red-500/30 text-red-600 dark:text-red-300 hover:bg-red-500/10"
          >
            Retry
          </button>
        )}
      </div>
    </div>
  );
}
