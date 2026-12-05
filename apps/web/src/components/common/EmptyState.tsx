import { Inbox } from "lucide-react";
import { cn } from "../../lib/utils";

interface EmptyStateProps {
  title: string;
  children?: React.ReactNode;
  icon?: React.ReactNode;
  className?: string;
  action?: React.ReactNode;
}

export function EmptyState({ title, children, icon, className, action }: EmptyStateProps) {
  return (
    <div className={cn("surface-card flex flex-col items-center justify-center py-12 px-6 text-center", className)}>
      <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-lg border border-border bg-muted text-muted-foreground">
        {icon ?? <Inbox size={20} strokeWidth={1.75} />}
      </div>
      <h3 className="font-display text-base font-semibold text-foreground">{title}</h3>
      {children && (
        <p className="mt-1.5 max-w-md text-xs leading-relaxed text-muted-foreground">{children}</p>
      )}
      {action && <div className="mt-5">{action}</div>}
    </div>
  );
}
