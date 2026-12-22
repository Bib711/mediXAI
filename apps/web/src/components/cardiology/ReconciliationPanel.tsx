import { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Eye,
  GitCompareArrows,
  Info,
  Loader2,
  ShieldCheck,
} from "lucide-react";
import { useCreateCardiologyReview } from "../../hooks/useApi";
import { cn } from "../../lib/utils";
import type { ReconciliationResult } from "../../api/types";

interface ReconciliationPanelProps {
  patientId?: string | null;
  rfAssessmentId?: string | null;
  ecgAssessmentId?: string | null;
  reconciliation: ReconciliationResult | null;
  isComputing?: boolean;
  onCompute?: () => void;
}

const RESOLUTION_OPTIONS = [
  { id: "rf_consistent", label: "Consistent with Clinical Parameters (RF)" },
  { id: "ecg_consistent", label: "Consistent with 12-Lead ECG" },
  { id: "both", label: "Consistent with Both Pathways" },
  { id: "neither", label: "Consistent with Neither Pathway" },
  { id: "undecided", label: "Undecided / Needs Further Workup" },
] as const;

export function ReconciliationPanel({
  patientId,
  rfAssessmentId,
  ecgAssessmentId,
  reconciliation,
  isComputing,
  onCompute,
}: ReconciliationPanelProps) {
  const createReview = useCreateCardiologyReview();
  const [clinicianFirstMode, setClinicianFirstMode] = useState(false);
  const [preRevealImpression, setPreRevealImpression] = useState("");
  const [revealed, setRevealed] = useState(true);
  const [resolution, setResolution] = useState<
    "rf_consistent" | "ecg_consistent" | "both" | "neither" | "undecided" | ""
  >("");
  const [comments, setComments] = useState("");

  if (!rfAssessmentId && !ecgAssessmentId) return null;

  const canSave = Boolean(patientId && reconciliation && resolution);

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!patientId || !resolution) return;
    await createReview.mutateAsync({
      patient_id: patientId,
      rf_assessment_id: rfAssessmentId ?? null,
      ecg_assessment_id: ecgAssessmentId ?? null,
      resolution,
      clinician_first_mode: clinicianFirstMode,
      pre_reveal_impression: preRevealImpression.trim() || null,
      comments: comments.trim() || null,
    });
  };

  return (
    <div
      className="surface-card overflow-hidden"
      data-testid="cardiology-reconciliation-panel"
    >
      <div className="px-5 py-3.5 border-b border-border flex flex-wrap items-center justify-between gap-2 bg-muted/20">
        <div className="flex items-center gap-2">
          <GitCompareArrows size={15} className="text-foreground" />
          <div>
            <h3 className="text-xs font-mono font-semibold uppercase tracking-wider text-foreground">
              Side-by-Side Evidence Reconciliation
            </h3>
            <p className="text-[11px] text-muted-foreground">
              Rule-based comparison · Pending cardiologist review
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <label className="inline-flex items-center gap-1.5 text-[11px] text-muted-foreground cursor-pointer">
            <input
              type="checkbox"
              checked={clinicianFirstMode}
              onChange={(e) => {
                const next = e.target.checked;
                setClinicianFirstMode(next);
                setRevealed(!next);
              }}
            />
            Clinician-first mode
          </label>
          {onCompute && (
            <button
              type="button"
              onClick={onCompute}
              disabled={isComputing}
              className="btn-secondary text-xs py-1 px-2.5"
            >
              {isComputing ? <Loader2 size={12} className="animate-spin" /> : "Refresh"}
            </button>
          )}
        </div>
      </div>

      <div className="p-5 space-y-4">
        {/* Absolute No-Combined-Score Notice */}
        <div className="rounded-md border border-border bg-background px-3.5 py-2.5 flex items-start gap-2 text-[11px] text-muted-foreground">
          <ShieldCheck size={14} className="shrink-0 mt-0.5 text-emerald-500" />
          <span>
            {reconciliation?.no_combined_score_notice ??
              "No combined probability, score, or unified diagnosis is produced. Both pathways remain independent decision-support signals for clinician review."}
          </span>
        </div>

        {clinicianFirstMode && !revealed && (
          <div className="rounded-lg border border-border bg-muted/20 p-4 space-y-3">
            <p className="text-xs font-semibold text-foreground">
              Record your independent clinical impression before revealing comparison:
            </p>
            <textarea
              rows={2}
              value={preRevealImpression}
              onChange={(e) => setPreRevealImpression(e.target.value)}
              placeholder="Document initial impression (no patient PII)..."
              className="clinical-input text-xs resize-none"
            />
            <button
              type="button"
              onClick={() => setRevealed(true)}
              className="btn-primary text-xs inline-flex items-center gap-1.5"
            >
              <Eye size={13} /> Reveal Side-by-Side Comparison
            </button>
          </div>
        )}

        {reconciliation && revealed && (
          <>
            {/* State Header */}
            <div
              className={cn(
                "rounded-lg border p-4 space-y-1.5",
                reconciliation.state === "A" || reconciliation.state === "D"
                  ? "border-red-500/35 bg-red-500/5"
                  : reconciliation.state === "C" || reconciliation.state === "E"
                  ? "border-amber-500/35 bg-amber-500/5"
                  : "border-border bg-background"
              )}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="rounded border border-foreground/30 bg-background px-2 py-0.5 font-mono text-xs font-bold text-foreground">
                    State {reconciliation.state}
                  </span>
                  <span className="text-sm font-semibold text-foreground">
                    {reconciliation.title}
                  </span>
                </div>
                <span className="font-mono text-[10px] text-muted-foreground">
                  {reconciliation.rule_version}
                </span>
              </div>
              <p className="text-xs text-muted-foreground leading-relaxed">
                {reconciliation.message}
              </p>
            </div>

            {/* Strictly Side-by-Side Independent Pathways */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {/* Pathway A: Clinical Parameters RF */}
              <div className="rounded-lg border border-border bg-background p-4 space-y-2">
                <div className="flex items-center justify-between border-b border-border pb-2">
                  <span className="text-[11px] font-mono uppercase tracking-wider text-muted-foreground">
                    Pathway A · Clinical Parameters (RF)
                  </span>
                  {reconciliation.rf_pathway ? (
                    <span className="font-mono text-[10px] uppercase text-foreground">
                      {reconciliation.rf_pathway.status}
                    </span>
                  ) : (
                    <span className="font-mono text-[10px] text-muted-foreground">Not run</span>
                  )}
                </div>
                {reconciliation.rf_pathway ? (
                  <div className="space-y-1.5 text-xs">
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">P(CAD &gt;50% narrowing)</span>
                      <span className="font-mono font-semibold text-foreground tabular-nums">
                        {(reconciliation.rf_pathway.probability_disease * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">Uncertain band flag</span>
                      <span className="font-mono text-foreground">
                        {reconciliation.rf_pathway.low_confidence_flag ? "YES" : "No"}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">Entered restecg</span>
                      <span className="font-mono text-foreground">
                        {reconciliation.rf_pathway.restecg ?? "—"}
                      </span>
                    </div>
                  </div>
                ) : (
                  <p className="text-xs text-muted-foreground">
                    Run the Clinical Parameters form to compare side by side.
                  </p>
                )}
              </div>

              {/* Pathway B: 12-Lead ECG */}
              <div className="rounded-lg border border-border bg-background p-4 space-y-2">
                <div className="flex items-center justify-between border-b border-border pb-2">
                  <span className="text-[11px] font-mono uppercase tracking-wider text-muted-foreground">
                    Pathway B · 12-Lead ECG (cardio14)
                  </span>
                  {reconciliation.ecg_pathway ? (
                    <span className="font-mono text-[10px] uppercase text-foreground">
                      {reconciliation.ecg_pathway.ischemia_status.replace(/_/g, " ")}
                    </span>
                  ) : (
                    <span className="font-mono text-[10px] text-muted-foreground">Not run</span>
                  )}
                </div>
                {reconciliation.ecg_pathway ? (
                  <div className="space-y-1.5 text-xs">
                    <div className="flex justify-between gap-2">
                      <span className="text-muted-foreground">Ischemia labels (MI/STTC)</span>
                      <span className="font-mono font-semibold text-foreground text-right">
                        {reconciliation.ecg_pathway.ischemia_flagged_labels.length > 0
                          ? reconciliation.ecg_pathway.ischemia_flagged_labels.join(", ")
                          : "None flagged"}
                      </span>
                    </div>
                    <div className="flex justify-between gap-2">
                      <span className="text-muted-foreground">Other findings (separate)</span>
                      <span className="font-mono text-foreground text-right">
                        {reconciliation.ecg_pathway.other_flagged_labels.length > 0
                          ? reconciliation.ecg_pathway.other_flagged_labels.join(", ")
                          : "None flagged"}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">NORM flagged</span>
                      <span className="font-mono text-foreground">
                        {reconciliation.ecg_pathway.norm_flagged ? "Yes" : "No"}
                      </span>
                    </div>
                  </div>
                ) : (
                  <p className="text-xs text-muted-foreground">
                    Upload a digital 12-lead ECG to compare side by side.
                  </p>
                )}
              </div>
            </div>

            {/* Warnings (restecg mismatch, >24h temporal gap, separate findings) */}
            {reconciliation.warnings.length > 0 && (
              <div className="space-y-2">
                {reconciliation.warnings.map((w) => (
                  <div
                    key={w.code}
                    className={cn(
                      "rounded-md border px-3.5 py-2.5 flex items-start gap-2 text-xs",
                      w.severity === "warning"
                        ? "border-amber-500/35 bg-amber-500/10 text-amber-800 dark:text-amber-200"
                        : "border-border bg-background text-muted-foreground"
                    )}
                  >
                    {w.severity === "warning" ? (
                      <AlertTriangle size={13} className="shrink-0 mt-0.5" />
                    ) : (
                      <Info size={13} className="shrink-0 mt-0.5" />
                    )}
                    <span>{w.message}</span>
                  </div>
                ))}
              </div>
            )}

            {reconciliation.temporal_gap_hours !== null &&
              reconciliation.temporal_gap_hours !== undefined && (
                <p className="flex items-center gap-1.5 text-[11px] font-mono text-muted-foreground">
                  <Clock size={12} /> Time gap between pathways:{" "}
                  {reconciliation.temporal_gap_hours.toFixed(1)}h (window:{" "}
                  {reconciliation.temporal_window_hours}h)
                </p>
              )}

            {/* Clinician Resolution Capture */}
            {patientId && (
              <form
                onSubmit={handleSave}
                className="rounded-lg border border-border bg-muted/15 p-4 space-y-3"
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-foreground">
                    Save Clinician Resolution
                  </span>
                  <span className="text-[10px] font-mono text-muted-foreground">
                    review_status: pending
                  </span>
                </div>

                {createReview.isSuccess ? (
                  <div className="flex items-center gap-2 rounded-md border border-emerald-500/35 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-700 dark:text-emerald-300">
                    <CheckCircle2 size={14} />
                    <span>
                      Reconciliation review saved (ID:{" "}
                      {createReview.data.data.review_id.slice(0, 12)}…, pending verification).
                    </span>
                  </div>
                ) : (
                  <>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5">
                      {RESOLUTION_OPTIONS.map((opt) => (
                        <label
                          key={opt.id}
                          className={cn(
                            "flex items-center gap-2 rounded border px-2.5 py-2 text-xs cursor-pointer transition-colors",
                            resolution === opt.id
                              ? "border-foreground bg-muted text-foreground font-medium"
                              : "border-border bg-background text-muted-foreground hover:text-foreground"
                          )}
                        >
                          <input
                            type="radio"
                            name="reconciliation-resolution"
                            checked={resolution === opt.id}
                            onChange={() => setResolution(opt.id)}
                          />
                          <span>{opt.label}</span>
                        </label>
                      ))}
                    </div>

                    <textarea
                      rows={2}
                      value={comments}
                      onChange={(e) => setComments(e.target.value)}
                      placeholder="Optional clinical note explaining your resolution..."
                      className="clinical-input text-xs resize-none"
                    />

                    <button
                      type="submit"
                      disabled={!canSave || createReview.isPending}
                      className="btn-primary text-xs"
                    >
                      {createReview.isPending ? "Saving..." : "Save Reconciliation Review"}
                    </button>
                  </>
                )}
              </form>
            )}
          </>
        )}
      </div>
    </div>
  );
}
