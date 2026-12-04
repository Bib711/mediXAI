import { Link } from "react-router-dom";
import { ArrowRight, BarChart3, Lock } from "lucide-react";
import { getSpecialtyMeta } from "../../lib/constants";
import { cn } from "../../lib/utils";
import type { SpecialtyInfo } from "../../api/types";

export function SpecialtyCard({ specialty }: { specialty: SpecialtyInfo }) {
  const meta = getSpecialtyMeta(specialty.name);
  const isActive = specialty.status === "active";
  const displayName = specialty.display_name ?? meta.label;
  const modality = specialty.modality ?? meta.modality;
  const description = specialty.description ?? meta.description;

  return (
    <article
      className={cn(
        "glass-card p-6 flex flex-col justify-between gap-4 transition-all duration-200",
        isActive
          ? "hover:border-accent-500/40 dark:hover:border-accent-500/40"
          : "opacity-85"
      )}
    >
      <div className="flex items-start gap-4">
        <div
          className={cn(
            "flex h-12 w-12 shrink-0 items-center justify-center rounded-2xl border text-2xl",
            meta.bgClass
          )}
        >
          {meta.icon}
        </div>

        <div className="flex-1 min-w-0">
          <div className="flex items-center justify-between gap-2">
            <h3 className="font-display text-lg font-bold text-slate-900 dark:text-slate-100">
              {displayName}
            </h3>
            {isActive ? (
              <span className="inline-flex items-center gap-1.5 rounded-full bg-accent-500/10 border border-accent-500/25 px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-accent-700 dark:text-accent-300">
                <span className="h-1.5 w-1.5 rounded-full bg-accent-500" />
                Active
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-slate-500">
                <Lock size={10} />
                {specialty.status === "not_configured" ? "Not Configured" : "Planned"}
              </span>
            )}
          </div>

          <p className="mt-1.5 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
            {description}
          </p>

          <div className="mt-3 flex flex-wrap items-center gap-2 text-[11px] font-semibold text-slate-500">
            <span>{modality}</span>
            {specialty.model_version && (
              <>
                <span>·</span>
                <span className="font-mono text-slate-600 dark:text-slate-300">
                  v{specialty.model_version} ({specialty.model_type})
                </span>
              </>
            )}
          </div>
        </div>
      </div>

      {isActive ? (
        <div className="flex flex-wrap items-center gap-2.5 pt-2 border-t border-slate-200/70 dark:border-slate-700/40">
          <Link
            to={`/predict/${specialty.name}`}
            className="inline-flex items-center gap-1.5 rounded-xl bg-accent-600 hover:bg-accent-700 px-4 py-2 text-xs font-bold text-white transition-colors"
          >
            Open Prediction Workspace
            <ArrowRight size={13} />
          </Link>
          <Link
            to={`/models/${specialty.name}`}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 dark:border-slate-700/60 bg-white dark:bg-slate-800/40 px-3.5 py-2 text-xs font-semibold text-slate-700 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors"
          >
            <BarChart3 size={13} />
            Model Info
          </Link>
        </div>
      ) : (
        <div className="pt-2 border-t border-slate-200/70 dark:border-slate-700/40 text-[11px] text-slate-500">
          Planned module — implements the shared `SpecialtyModule` contract in next phase.
        </div>
      )}
    </article>
  );
}
