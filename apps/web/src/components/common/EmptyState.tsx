import { cn } from "../../lib/utils";
import { Inbox } from "lucide-react";

interface EmptyStateProps {
  title: string;
  children?: React.ReactNode;
  icon?: React.ReactNode;
  className?: string;
  action?: React.ReactNode;
}

export function EmptyState({ title, children, icon, className, action }: EmptyStateProps) {
  return (
    <div className={cn("glass-card flex flex-col items-center justify-center py-12 px-6 text-center", className)}>
      <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-2xl bg-slate-100 dark:bg-slate-700/40 text-slate-500 dark:text-slate-400">
        {icon ?? <Inbox size={22} />}
      </div>
      <h3 className="font-display text-base font-semibold text-slate-800 dark:text-slate-200">{title}</h3>
      {children && (
        <p className="mt-2 max-w-md text-sm leading-relaxed text-slate-500 dark:text-slate-400">{children}</p>
      )}
      {action && <div className="mt-5">{action}</div>}
    </div>
  );
}
