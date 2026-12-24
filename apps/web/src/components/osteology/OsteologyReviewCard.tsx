import { useEffect, useState } from "react";
import { CheckCircle2, Loader2, ShieldCheck, XCircle, Edit3 } from "lucide-react";
import type {
  OsteologyFeedbackData,
  OsteologyFeedbackRequest,
  OsteologyReviewDecision,
  OsteologyTaskResult,
  ReviewerSession,
} from "../../api/types";

interface OsteologyReviewCardProps {
  reviewId?: string;
  primaryTask?: OsteologyTaskResult | null;
  reviewerSession?: ReviewerSession | null;
  recordedReview?: OsteologyFeedbackData | null;
  onSubmitReview?: (payload: OsteologyFeedbackRequest) => Promise<OsteologyFeedbackData>;
  onSignInDemoReviewer?: () => Promise<void> | void;
}

const CORRECTION_OPTIONS: Record<string, string[]> = {
  fracture: ["No Fracture", "Fracture", "Suspected Hairline Fracture", "Indeterminate"],
  knee_oa: [
    "KL Grade 0 · Normal",
    "KL Grade 1 · Doubtful",
    "KL Grade 2 · Minimal",
    "KL Grade 3 · Moderate",
    "KL Grade 4 · Severe",
  ],
  bone_tumor: [
    "No Tumor",
    "Suspected Bone Lesion / Tumor",
    "Benign-Appearing Lesion",
    "Indeterminate",
  ],
};

export function OsteologyReviewCard({
  reviewId,
  primaryTask,
  reviewerSession,
  recordedReview,
  onSubmitReview,
  onSignInDemoReviewer,
}: OsteologyReviewCardProps) {
  const [decision, setDecision] = useState<OsteologyReviewDecision | null>(null);
  const [correctedFinding, setCorrectedFinding] = useState("");
  const [comments, setComments] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setDecision(null);
    setCorrectedFinding("");
    setComments("");
    setError(null);
  }, [reviewId]);

  if (!reviewId || !primaryTask) return null;

  if (recordedReview) {
    return (
      <div className="rounded-xl border border-emerald-500/35 bg-emerald-500/[0.06] p-4 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-emerald-600 dark:text-emerald-400">
            <CheckCircle2 size={15} /> Clinician Review Recorded
          </span>
          <span className="rounded border border-emerald-500/35 bg-background px-2 py-0.5 text-[10px] font-mono uppercase text-foreground">
            {recordedReview.review_status}
          </span>
        </div>
        <p className="text-xs text-muted-foreground">
          Decision: <strong className="text-foreground uppercase">{recordedReview.decision}</strong>
          {recordedReview.corrected_finding
            ? ` · Corrected to: ${recordedReview.corrected_finding}`
            : ""}
        </p>
        {recordedReview.comments && (
          <p className="text-xs text-muted-foreground italic">“{recordedReview.comments}”</p>
        )}
        <p className="text-[10px] font-mono text-muted-foreground">
          ID: {recordedReview.feedback_id} · Queued for Admin governance verification (no automatic
          model mutation).
        </p>
      </div>
    );
  }

  const options = CORRECTION_OPTIONS[primaryTask.task_id] ?? [];

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!onSubmitReview || submitting) return;
    if (!decision) {
      setError("Select Accept, Reject, or Correct first.");
      return;
    }
    if (decision === "reject" && !comments.trim()) {
      setError("Provide a brief clinical reason when rejecting a prediction.");
      return;
    }
    if (decision === "correct" && !correctedFinding.trim()) {
      setError("Select or enter the corrected finding.");
      return;
    }
    setError(null);
    setSubmitting(true);
    try {
      await onSubmitReview({
        review_id: reviewId,
        decision,
        corrected_finding: decision === "correct" ? correctedFinding.trim() : undefined,
        comments: comments.trim() || undefined,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to submit clinician review.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="rounded-xl border border-border bg-card p-4 space-y-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 border-b border-border">
        <div className="flex items-center gap-2">
          <ShieldCheck size={14} className="text-amber-500" />
          <h4 className="text-xs font-semibold uppercase tracking-wider text-foreground">
            Clinician Review (HITL)
          </h4>
        </div>
        <span className="text-[10px] font-mono text-muted-foreground">
          {primaryTask.short_label} · Pending
        </span>
      </div>

      {!reviewerSession ? (
        <div className="text-xs text-muted-foreground space-y-2.5">
          <p>Sign in as a clinician to record Accept / Reject / Correct feedback for this scan.</p>
          {onSignInDemoReviewer && (
            <button
              type="button"
              onClick={() => void onSignInDemoReviewer()}
              className="btn-secondary text-xs py-1.5 px-3"
            >
              Sign in as Demo Reviewer
            </button>
          )}
        </div>
      ) : (
        <form onSubmit={handleSubmit} className="space-y-3">
          <div className="grid grid-cols-3 gap-2">
            {(
              [
                { id: "accept", label: "Accept", icon: CheckCircle2, cls: "border-emerald-500/50 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400" },
                { id: "correct", label: "Correct", icon: Edit3, cls: "border-amber-500/50 bg-amber-500/10 text-amber-600 dark:text-amber-300" },
                { id: "reject", label: "Reject", icon: XCircle, cls: "border-red-500/50 bg-red-500/10 text-red-600 dark:text-red-400" },
              ] as const
            ).map((btn) => {
              const Icon = btn.icon;
              const selected = decision === btn.id;
              return (
                <button
                  key={btn.id}
                  type="button"
                  onClick={() => {
                    setDecision(btn.id);
                    setError(null);
                  }}
                  className={`inline-flex items-center justify-center gap-1.5 rounded-lg border px-2.5 py-2 text-xs font-medium transition-colors ${
                    selected
                      ? btn.cls
                      : "border-border bg-background text-muted-foreground hover:text-foreground"
                  }`}
                >
                  <Icon size={13} />
                  {btn.label}
                </button>
              );
            })}
          </div>

          {decision === "correct" && (
            <div className="space-y-1.5">
              <label className="text-[11px] font-medium text-foreground">Corrected Finding</label>
              <input
                list="osteology-correction-options"
                type="text"
                value={correctedFinding}
                onChange={(e) => setCorrectedFinding(e.target.value)}
                placeholder="Select or type corrected label..."
                className="clinical-input text-xs py-1.5 w-full"
              />
              <datalist id="osteology-correction-options">
                {options.map((opt) => (
                  <option key={opt} value={opt} />
                ))}
              </datalist>
            </div>
          )}

          <div className="space-y-1">
            <label className="text-[11px] font-medium text-foreground">
              {decision === "reject" ? "Clinical Reason (Required)" : "Clinical Notes (Optional)"}
            </label>
            <textarea
              rows={2}
              value={comments}
              onChange={(e) => setComments(e.target.value)}
              placeholder="Document radiographic observations or disagreement rationale..."
              className="clinical-input text-xs py-1.5 w-full resize-none"
            />
          </div>

          {error && (
            <p role="alert" className="text-xs text-red-500">
              {error}
            </p>
          )}

          <button
            type="submit"
            disabled={submitting || !decision}
            className="btn-primary w-full justify-center text-xs py-2"
          >
            {submitting ? (
              <>
                <Loader2 size={13} className="animate-spin" />
                Recording Review...
              </>
            ) : (
              "Submit Clinician Review"
            )}
          </button>
        </form>
      )}
    </div>
  );
}
