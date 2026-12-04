import { cn } from "../../lib/utils";

interface LoadingStateProps {
  text?: string;
  className?: string;
}

export function LoadingState({ text = "Loading...", className }: LoadingStateProps) {
  return (
    <div
      className={cn(
        "flex items-center gap-3 rounded-xl border border-slate-200 dark:border-slate-700/40 bg-white/80 dark:bg-slate-800/30 px-5 py-4",
        className
      )}
    >
      <div className="h-4 w-4 rounded-full border-2 border-slate-300 dark:border-slate-600 border-t-accent-500 animate-spin" />
      <span className="text-sm text-slate-600 dark:text-slate-400">{text}</span>
    </div>
  );
}

export function LoadingSkeleton({ className }: { className?: string }) {
  return <div className={cn("animate-pulse rounded-xl bg-slate-200/70 dark:bg-slate-800/50", className)} />;
}

export function PageLoading() {
  return (
    <div className="space-y-4">
      <LoadingSkeleton className="h-8 w-48" />
      <LoadingSkeleton className="h-4 w-72" />
      <div className="mt-6 grid grid-cols-1 md:grid-cols-3 gap-4">
        <LoadingSkeleton className="h-28" />
        <LoadingSkeleton className="h-28" />
        <LoadingSkeleton className="h-28" />
      </div>
    </div>
  );
}
