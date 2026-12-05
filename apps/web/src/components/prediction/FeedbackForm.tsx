import { useState } from "react";
import { Check, CheckCircle2, Edit3, Loader2, MessageSquare, X } from "lucide-react";
import { useSubmitFeedback } from "../../hooks/useApi";
import { cn } from "../../lib/utils";
import type { FeedbackData } from "../../api/types";

interface FeedbackFormProps {
  assessmentId: string;
  existingFeedback?: FeedbackData | null;
  onSuccess?: () => void;
}

const decisions = [
  { value: "accept", label: "Accept", icon: Check, tone: "accent" },
  { value: "reject", label: "Reject", icon: X, tone: "red" },
  { value: "correct", label: "Correct", icon: Edit3, tone: "amber" },
] as const;

export function FeedbackForm({
  assessmentId,
  existingFeedback,
  onSuccess,
}: FeedbackFormProps) {
  const [decision, setDecision] = useState<"accept" | "reject" | "correct" | "">("");
  const [correctedDiagnosis, setCorrectedDiagnosis] = useState("");
  const [comments, setComments] = useState("");
  const submitFeedback = useSubmitFeedback();

  const feedbackRecord = existingFeedback ?? submitFeedback.data?.data;

  if (feedbackRecord) {
    return (
      <div className="surface-card overflow-hidden">
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-border">
          <div className="flex items-center gap-2">
            <CheckCircle2 size={15} className="text-accent-500" />
            <span className="text-xs font-mono font-semibold uppercase tracking-wider text-foreground">
              Clinician Feedback Recorded
            </span>
          </div>
          <span className="rounded-full bg-amber-500/10 border border-amber-500/25 px-2.5 py-0.5 text-[10px] font-mono font-semibold uppercase tracking-wider text-amber-600 dark:text-amber-300">
            Review Status: {feedbackRecord.review_status}
          </span>
        </div>
        <div className="p-5 space-y-3 text-sm">
          <div className="flex items-center justify-between">
            <span className="text-muted-foreground">Decision</span>
            <span className="font-semibold capitalize text-foreground">
              {feedbackRecord.decision}
            </span>
          </div>
          {feedbackRecord.corrected_diagnosis && (
            <div className="flex items-center justify-between">
              <span className="text-muted-foreground">Corrected Label</span>
              <span className="font-semibold text-foreground">
                {feedbackRecord.corrected_diagnosis}
              </span>
            </div>
          )}
          {feedbackRecord.comments && (
            <div className="pt-2 border-t border-border">
              <span className="text-xs text-muted-foreground block mb-1">Clinical Notes</span>
              <p className="text-foreground">{feedbackRecord.comments}</p>
            </div>
          )}
          <p className="pt-1 text-xs text-muted-foreground">
            Feedback is stored as <strong>pending verification</strong> and never alters the active
            model automatically.
          </p>
        </div>
      </div>
    );
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!decision) return;
    if (decision === "correct" && !correctedDiagnosis.trim()) return;

    await submitFeedback.mutateAsync({
      assessmentId,
      body: {
        decision,
        corrected_diagnosis:
          decision === "correct" ? correctedDiagnosis.trim() : undefined,
        comments: comments.trim() || undefined,
      },
    });
    onSuccess?.();
  };

  return (
    <form onSubmit={handleSubmit} className="surface-card overflow-hidden">
      <div className="flex items-center justify-between px-5 py-3.5 border-b border-border">
        <div className="flex items-center gap-2">
          <MessageSquare size={15} className="text-muted-foreground" />
          <span className="text-xs font-mono font-semibold uppercase tracking-wider text-foreground">
            Human-in-the-Loop Review
          </span>
        </div>
        <span className="text-[11px] font-mono text-muted-foreground">Pending verification</span>
      </div>

      <div className="p-5 space-y-4">
        <div>
          <label className="block text-xs font-medium text-muted-foreground mb-2">
            Clinician Decision
          </label>
          <div className="grid grid-cols-3 gap-2 rounded-lg border border-border bg-background p-1">
            {decisions.map(({ value, label, icon: Icon, tone }) => (
              <button
                key={value}
                type="button"
                onClick={() => setDecision(value)}
                className={cn(
                  "flex items-center justify-center gap-1.5 rounded-md py-2 px-3 text-xs font-medium transition-colors",
                  decision === value
                    ? tone === "accent"
                      ? "bg-emerald-500/15 text-emerald-600 dark:text-emerald-300 border border-emerald-500/30"
                      : tone === "red"
                      ? "bg-red-500/15 text-red-600 dark:text-red-300 border border-red-500/30"
                      : "bg-amber-500/15 text-amber-600 dark:text-amber-300 border border-amber-500/30"
                    : "text-muted-foreground hover:text-foreground hover:bg-muted border border-transparent"
                )}
              >
                <Icon size={13} />
                {label}
              </button>
            ))}
          </div>
        </div>

        {decision === "correct" && (
          <div className="space-y-1.5">
            <label
              htmlFor="corrected-diagnosis"
              className="block text-xs font-medium text-muted-foreground"
            >
              Corrected Label / Diagnosis *
            </label>
            <input
              id="corrected-diagnosis"
              type="text"
              value={correctedDiagnosis}
              onChange={(e) => setCorrectedDiagnosis(e.target.value)}
              required
              placeholder="e.g., No Heart Disease / Coronary Artery Disease"
              className="clinical-input"
            />
          </div>
        )}

        <div className="space-y-1.5">
          <label
            htmlFor="clinical-notes"
            className="block text-xs font-medium text-muted-foreground"
          >
            Clinical Notes (Optional)
          </label>
          <textarea
            id="clinical-notes"
            value={comments}
            onChange={(e) => setComments(e.target.value)}
            rows={2}
            placeholder="Record clinical observations or rationale for audit log..."
            className="clinical-input resize-none"
          />
        </div>

        <button
          type="submit"
          disabled={
            !decision ||
            (decision === "correct" && !correctedDiagnosis.trim()) ||
            submitFeedback.isPending
          }
          className="btn-primary w-full sm:w-auto"
        >
          {submitFeedback.isPending ? (
            <>
              <Loader2 size={14} className="animate-spin" />
              Saving Feedback...
            </>
          ) : (
            <>
              <Check size={14} />
              Submit Clinician Feedback
            </>
          )}
        </button>

        {submitFeedback.isError && (
          <p className="text-xs text-red-500 dark:text-red-400">
            {submitFeedback.error.message}
          </p>
        )}
      </div>
    </form>
  );
}
