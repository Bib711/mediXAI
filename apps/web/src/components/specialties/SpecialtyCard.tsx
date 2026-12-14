import { Link } from "react-router-dom";
import { ArrowRight, BarChart3, Lock } from "lucide-react";
import { getSpecialtyMeta } from "../../lib/constants";
import { SpecialtyIcon } from "../common/SpecialtyIcon";
import { cn } from "../../lib/utils";
import type { SpecialtyInfo } from "../../api/types";

export function SpecialtyCard({ specialty }: { specialty: SpecialtyInfo }) {
  const meta = getSpecialtyMeta(specialty.name);
  const isActive = specialty.status === "active";
  const isDemo = Boolean(specialty.demo_enabled) && specialty.name !== "pulmonology";
  const displayName = specialty.display_name ?? meta.label;
  const modality = specialty.modality ?? meta.modality;
  const description = specialty.description ?? meta.description;

  return (
    <article
      className={cn(
        "surface-card p-6 flex flex-col justify-between gap-5 transition-colors duration-150",
        isActive ? "hover:border-zinc-400 dark:hover:border-zinc-700" : "opacity-80"
      )}
    >
      <div className="flex items-start gap-4">
        <div
          className={cn(
            "flex h-11 w-11 shrink-0 items-center justify-center rounded-lg border",
            meta.badgeBgClass,
            meta.badgeTextClass
          )}
        >
          <SpecialtyIcon name={meta.iconName} size={20} />
        </div>

        <div className="flex-1 min-w-0">
          <div className="flex items-center justify-between gap-2">
            <h3 className="font-display text-lg font-semibold text-foreground">{displayName}</h3>
            {isActive && isDemo ? (
              <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-500/10 border border-amber-500/30 px-2.5 py-0.5 text-[10px] font-mono font-semibold uppercase tracking-wider text-amber-700 dark:text-amber-300">
                <span className="h-1.5 w-1.5 rounded-full bg-amber-500" />
                Research Demo
              </span>
            ) : isActive ? (
              <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-500/10 border border-emerald-500/25 px-2.5 py-0.5 text-[10px] font-mono font-semibold uppercase tracking-wider text-emerald-600 dark:text-emerald-400">
                <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
                Active
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 rounded-full bg-muted border border-border px-2.5 py-0.5 text-[10px] font-mono font-medium uppercase tracking-wider text-muted-foreground">
                <Lock size={10} />
                {specialty.status === "not_configured" ? "Not Configured" : "Planned"}
              </span>
            )}
          </div>

          <p className="mt-1.5 text-xs leading-relaxed text-muted-foreground">{description}</p>

          <div className="mt-3 flex flex-wrap items-center gap-2 text-[11px] font-medium text-muted-foreground">
            <span>{modality}</span>
            {specialty.model_version && (
              <>
                <span className="text-border">·</span>
                <span className="font-mono text-foreground">
                  {/^\d/.test(specialty.model_version)
                    ? `v${specialty.model_version}`
                    : specialty.model_version}{" "}
                  ({specialty.model_type})
                </span>
              </>
            )}
          </div>
        </div>
      </div>

      {isActive ? (
        <div className="flex flex-wrap items-center gap-2.5 pt-3 border-t border-border">
          <Link to={`/predict/${specialty.name}`} className="btn-primary">
            {isDemo ? "Open Research Demo" : "Open Prediction Workspace"}
            <ArrowRight size={13} />
          </Link>
          <Link to={`/models/${specialty.name}`} className="btn-secondary">
            <BarChart3 size={13} />
            Model Info
          </Link>
        </div>
      ) : (
        <div className="pt-3 border-t border-border text-[11px] text-muted-foreground">
          Planned module — implements the shared <code className="font-mono">SpecialtyModule</code> contract in the next phase.
        </div>
      )}
    </article>
  );
}
