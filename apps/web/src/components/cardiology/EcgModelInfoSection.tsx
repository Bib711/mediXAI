import { useState } from "react";
import { AlertCircle, BarChart3, FileCheck2, Image as ImageIcon, ShieldAlert } from "lucide-react";
import { getCardiologyEcgPlotUrl } from "../../api/client";
import type { EcgMetadata } from "../../api/types";

interface EcgModelInfoSectionProps {
  metadata: EcgMetadata;
}

const ECG_PLOTS = [
  { key: "roc_curve", label: "Locked Fold-10 ROC Curves" },
  { key: "pr_curve", label: "Locked Fold-10 PR Curves" },
  { key: "calibration_curve", label: "Fold-10 Calibration Curves (Platt)" },
  { key: "per_class_metrics", label: "Per-Label Fold-10 Metrics" },
  { key: "robustness", label: "Perturbation Robustness" },
] as const;

export function EcgModelInfoSection({ metadata }: EcgModelInfoSectionProps) {
  const [failedPlots, setFailedPlots] = useState<Record<string, boolean>>({});
  const evalData = metadata.evaluation;
  const macro = evalData?.macro_metrics ?? {};
  const ciAuroc = evalData?.patient_cluster_bootstrap_95_ci?.macro_auroc;
  const ciAuprc = evalData?.patient_cluster_bootstrap_95_ci?.macro_auprc;

  return (
    <div className="space-y-6">
      <div className="surface-card overflow-hidden">
        <div className="px-6 py-4 border-b border-border flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="font-display text-base font-semibold text-foreground">
              Cardiology 12-Lead Digital ECG — {metadata.model_type ?? "ResNet1D18"}
            </h3>
            <p className="text-xs text-muted-foreground font-mono">
              model_key: {metadata.model_key} · v{metadata.model_version} · seed{" "}
              {metadata.selected_seed ?? "—"}
            </p>
          </div>
          <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/35 bg-amber-500/10 px-2.5 py-0.5 text-[10px] font-mono font-semibold uppercase text-amber-700 dark:text-amber-300">
            <ShieldAlert size={11} /> {metadata.release_status}
          </span>
        </div>

        <div className="p-6 space-y-6">
          {evalData && (
            <div>
              <h4 className="text-xs font-mono uppercase tracking-wider text-muted-foreground mb-3 flex items-center gap-1.5">
                <BarChart3 size={13} /> Locked PTB-XL Fold-{evalData.test_fold} Test Metrics (
                {evalData.test_records} records, {evalData.test_unique_patients} patients,{" "}
                {evalData.test_excluded_count} excluded)
              </h4>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                <div className="rounded-lg border border-border bg-background px-3 py-3 text-center">
                  <p className="text-[10px] font-mono uppercase text-muted-foreground">
                    Macro AUROC
                  </p>
                  <p className="mt-1 font-display text-lg font-semibold text-foreground tabular-nums">
                    {macro.auroc !== undefined ? macro.auroc.toFixed(4) : "—"}
                  </p>
                  {ciAuroc && (
                    <p className="text-[10px] font-mono text-muted-foreground tabular-nums">
                      95% CI {ciAuroc.ci_95_low.toFixed(3)}–{ciAuroc.ci_95_high.toFixed(3)}
                    </p>
                  )}
                </div>
                <div className="rounded-lg border border-border bg-background px-3 py-3 text-center">
                  <p className="text-[10px] font-mono uppercase text-muted-foreground">
                    Macro AUPRC
                  </p>
                  <p className="mt-1 font-display text-lg font-semibold text-foreground tabular-nums">
                    {macro.auprc !== undefined ? macro.auprc.toFixed(4) : "—"}
                  </p>
                  {ciAuprc && (
                    <p className="text-[10px] font-mono text-muted-foreground tabular-nums">
                      95% CI {ciAuprc.ci_95_low.toFixed(3)}–{ciAuprc.ci_95_high.toFixed(3)}
                    </p>
                  )}
                </div>
                <div className="rounded-lg border border-border bg-background px-3 py-3 text-center">
                  <p className="text-[10px] font-mono uppercase text-muted-foreground">
                    Macro F1 / Sens / Spec
                  </p>
                  <p className="mt-1 font-display text-lg font-semibold text-foreground tabular-nums">
                    {macro.f1 !== undefined ? macro.f1.toFixed(3) : "—"}
                  </p>
                  <p className="text-[10px] font-mono text-muted-foreground tabular-nums">
                    S {macro.sensitivity?.toFixed(2)} · Sp {macro.specificity?.toFixed(2)}
                  </p>
                </div>
                <div className="rounded-lg border border-border bg-background px-3 py-3 text-center">
                  <p className="text-[10px] font-mono uppercase text-muted-foreground">
                    Brier / ECE ({evalData.calibration_method})
                  </p>
                  <p className="mt-1 font-display text-lg font-semibold text-foreground tabular-nums">
                    {macro.ece !== undefined ? macro.ece.toFixed(4) : "—"}
                  </p>
                  <p className="text-[10px] font-mono text-muted-foreground tabular-nums">
                    Brier {macro.brier_score?.toFixed(4)}
                  </p>
                </div>
              </div>
            </div>
          )}

          {/* Per-Label Fold-10 Table */}
          {evalData?.per_label_metrics && (
            <div className="space-y-2">
              <h4 className="text-xs font-mono uppercase tracking-wider text-muted-foreground">
                Per-Label Locked Fold-10 Performance & Frozen Fold-9 Thresholds
              </h4>
              <div className="overflow-x-auto rounded-lg border border-border">
                <table className="w-full text-xs">
                  <thead className="bg-muted/40 border-b border-border font-mono text-[10px] uppercase text-muted-foreground">
                    <tr>
                      <th className="px-3 py-2 text-left">Label</th>
                      <th className="px-3 py-2 text-right">AUROC</th>
                      <th className="px-3 py-2 text-right">AUPRC</th>
                      <th className="px-3 py-2 text-right">Sens</th>
                      <th className="px-3 py-2 text-right">Spec</th>
                      <th className="px-3 py-2 text-right">F1</th>
                      <th className="px-3 py-2 text-right">ECE</th>
                      <th className="px-3 py-2 text-right">Thr</th>
                      <th className="px-3 py-2 text-right">Pos (Mask)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border font-mono tabular-nums">
                    {metadata.ordered_labels.map((lid) => {
                      const row = evalData.per_label_metrics[lid];
                      if (!row) return null;
                      return (
                        <tr key={lid} className="hover:bg-muted/20">
                          <td className="px-3 py-1.5 font-semibold text-foreground">{lid}</td>
                          <td className="px-3 py-1.5 text-right">{row.auroc.toFixed(4)}</td>
                          <td className="px-3 py-1.5 text-right">{row.auprc.toFixed(4)}</td>
                          <td className="px-3 py-1.5 text-right">{row.sensitivity.toFixed(3)}</td>
                          <td className="px-3 py-1.5 text-right">{row.specificity.toFixed(3)}</td>
                          <td className="px-3 py-1.5 text-right">{row.f1.toFixed(3)}</td>
                          <td className="px-3 py-1.5 text-right">{row.ece.toFixed(4)}</td>
                          <td className="px-3 py-1.5 text-right">{row.threshold.toFixed(2)}</td>
                          <td className="px-3 py-1.5 text-right text-muted-foreground">
                            {row.positives} ({row.masked})
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* XAI Faithfulness Audit + SHA-256 + Known Limitations */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {evalData?.xai_faithfulness_audit && (
              <div className="rounded-lg border border-border bg-background p-4 space-y-2">
                <h4 className="text-xs font-mono uppercase tracking-wider text-muted-foreground">
                  XAI Faithfulness Audit (Integrated Gradients)
                </h4>
                <div className="grid grid-cols-2 gap-3 text-xs font-mono">
                  <div>
                    <p className="text-[10px] text-muted-foreground">Deletion Delta (n={evalData.xai_faithfulness_audit.n_records_checked})</p>
                    <p className="text-base font-semibold text-foreground tabular-nums">
                      +{evalData.xai_faithfulness_audit.mean_faithfulness_delta_random_minus_attr.toFixed(4)}
                    </p>
                  </div>
                  <div>
                    <p className="text-[10px] text-muted-foreground">Param-Rand Spearman</p>
                    <p className="text-base font-semibold text-foreground tabular-nums">
                      {evalData.xai_faithfulness_audit.mean_param_randomization_spearman.toFixed(2)}
                    </p>
                  </div>
                </div>
                <p className="text-[11px] text-muted-foreground leading-relaxed">
                  {evalData.xai_faithfulness_audit.interpretation} Note: moderate Spearman (
                  {evalData.xai_faithfulness_audit.mean_param_randomization_spearman.toFixed(2)})
                  reflects partial randomization (only <code>layer4</code> + <code>head</code> reset).
                </p>
              </div>
            )}

            <div className="rounded-lg border border-border bg-background p-4 space-y-2">
              <div className="flex items-center gap-1.5 text-[10px] font-mono uppercase text-muted-foreground">
                <FileCheck2 size={12} /> Verified Artifact SHA-256 & Provenance
              </div>
              <p className="text-[11px] font-mono text-foreground break-all">
                {metadata.artifact_hash_sha256}
              </p>
              <p className="text-xs text-muted-foreground">
                {metadata.dataset_name} ({metadata.dataset_size} records) ·{" "}
                {metadata.thresholds_frozen_on}
              </p>
            </div>
          </div>

          {metadata.known_limitations.length > 0 && (
            <div className="space-y-1.5">
              <h4 className="text-xs font-mono uppercase tracking-wider text-muted-foreground flex items-center gap-1.5">
                <AlertCircle size={13} /> Known Limitations
              </h4>
              <ul className="space-y-1">
                {metadata.known_limitations.map((lim, i) => (
                  <li key={i} className="flex items-start gap-2 text-xs text-muted-foreground">
                    <span className="mt-1.5 h-1.5 w-1.5 rounded-full bg-amber-500 shrink-0" />
                    <span>{lim}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </div>

      {/* Fold-10 Evaluation Plots */}
      <div className="surface-card p-6">
        <div className="flex items-center gap-2 mb-4">
          <ImageIcon size={15} className="text-muted-foreground" />
          <h4 className="text-xs font-mono uppercase tracking-wider text-muted-foreground">
            ECG Locked Fold-10 Evaluation Plots
          </h4>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {ECG_PLOTS.map((plot) => (
            <div key={plot.key} className="rounded-lg border border-border bg-background p-3">
              <p className="text-xs font-medium text-foreground mb-2">{plot.label}</p>
              {failedPlots[plot.key] ? (
                <div className="flex h-48 items-center justify-center rounded-md bg-muted text-xs text-muted-foreground">
                  Plot unavailable
                </div>
              ) : (
                <img
                  src={getCardiologyEcgPlotUrl(plot.key)}
                  alt={plot.label}
                  className="w-full h-auto max-h-72 object-contain rounded-md bg-white"
                  onError={() => setFailedPlots((prev) => ({ ...prev, [plot.key]: true }))}
                />
              )}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
