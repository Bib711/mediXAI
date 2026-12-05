import { cn } from "../../lib/utils";

interface LoadingStateProps {
  text?: string;
  className?: string;
}

export function LoadingState({ text = "Loading...", className }: LoadingStateProps) {
  return (
    <div
      className={cn(
        "flex items-center gap-3 rounded-xl border border-border bg-card px-5 py-4",
        className
      )}
    >
      <div className="h-4 w-4 rounded-full border-2 border-border border-t-foreground animate-spin" />
      <span className="text-sm text-muted-foreground">{text}</span>
    </div>
  );
}

export function LoadingSkeleton({ className }: { className?: string }) {
  return <div className={cn("animate-pulse rounded-lg bg-muted", className)} />;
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
