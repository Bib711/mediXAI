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
  { value: "accept", label: "Accept Prediction", icon: Check, tone: "accent" },
  { value: "reject", label: "Reject Prediction", icon: X, tone: "red" },
  { value: "correct", label: "Correct Diagnosis", icon: Edit3, tone: "amber" },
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
      <div className="glass-card overflow-hidden">
        <div className="flex items-center justify-between px-6 py-4 border-b border-slate-200 dark:border-slate-700/40">
          <div className="flex items-center gap-2">
            <CheckCircle2 size={16} className="text-accent-600 dark:text-accent-400" />
            <span className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300">
              Clinician Feedback Recorded
            </span>
          </div>
          <span className="rounded-full bg-amber-500/10 border border-amber-500/25 px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-amber-700 dark:text-amber-300">
            Review Status: {feedbackRecord.review_status}
          </span>
        </div>
        <div className="p-6 space-y-3 text-sm">
          <div className="flex items-center justify-between">
            <span className="text-slate-500">Decision</span>
            <span className="font-semibold capitalize text-slate-900 dark:text-slate-100">
              {feedbackRecord.decision}
            </span>
          </div>
          {feedbackRecord.corrected_diagnosis && (
            <div className="flex items-center justify-between">
              <span className="text-slate-500">Corrected Label</span>
              <span className="font-semibold text-slate-900 dark:text-slate-100">
                {feedbackRecord.corrected_diagnosis}
              </span>
            </div>
          )}
          {feedbackRecord.comments && (
            <div className="pt-2 border-t border-slate-200/70 dark:border-slate-700/40">
              <span className="text-xs text-slate-500 block mb-1">Clinical Notes</span>
              <p className="text-slate-700 dark:text-slate-300">{feedbackRecord.comments}</p>
            </div>
          )}
          <p className="pt-2 text-xs text-slate-500">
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
    <form onSubmit={handleSubmit} className="glass-card overflow-hidden">
      <div className="flex items-center justify-between px-6 py-4 border-b border-slate-200 dark:border-slate-700/40">
        <div className="flex items-center gap-2">
          <MessageSquare size={16} className="text-blue-600 dark:text-blue-400" />
          <span className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300">
            Human-in-the-Loop Feedback
          </span>
        </div>
        <span className="text-[11px] text-slate-500">Stored as pending verification</span>
      </div>

      <div className="p-6 space-y-5">
        <div>
          <label className="block text-xs font-semibold text-slate-600 dark:text-slate-400 mb-2.5">
            Clinician Assessment Decision
          </label>
          <div className="flex flex-wrap gap-2">
            {decisions.map(({ value, label, icon: Icon, tone }) => (
              <button
                key={value}
                type="button"
                onClick={() => setDecision(value)}
                className={cn(
                  "flex items-center gap-2 rounded-xl border px-4 py-2.5 text-xs sm:text-sm font-semibold transition-all",
                  decision === value
                    ? tone === "accent"
                      ? "border-accent-500/50 bg-accent-500/15 text-accent-700 dark:text-accent-300"
                      : tone === "red"
                      ? "border-red-500/50 bg-red-500/15 text-red-700 dark:text-red-300"
                      : "border-amber-500/50 bg-amber-500/15 text-amber-700 dark:text-amber-300"
                    : "border-slate-200 dark:border-slate-700/60 bg-slate-50 dark:bg-slate-800/40 text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800"
                )}
              >
                <Icon size={15} />
                {label}
              </button>
            ))}
          </div>
        </div>

        {decision === "correct" && (
          <div className="space-y-1.5">
            <label
              htmlFor="corrected-diagnosis"
              className="block text-xs font-semibold text-slate-600 dark:text-slate-400"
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
            className="block text-xs font-semibold text-slate-600 dark:text-slate-400"
          >
            Clinical Reasoning Notes (Optional)
          </label>
          <textarea
            id="clinical-notes"
            value={comments}
            onChange={(e) => setComments(e.target.value)}
            rows={3}
            placeholder="Record clinical observations, ECG context, or discrepancies..."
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
          className="inline-flex items-center gap-2 rounded-xl bg-accent-600 hover:bg-accent-700 disabled:bg-slate-200 dark:disabled:bg-slate-800 disabled:text-slate-400 dark:disabled:text-slate-600 px-5 py-2.5 text-sm font-bold text-white transition-colors"
        >
          {submitFeedback.isPending ? (
            <>
              <Loader2 size={15} className="animate-spin" />
              Saving Feedback...
            </>
          ) : (
            <>
              <Check size={15} />
              Submit Feedback
            </>
          )}
        </button>

        {submitFeedback.isError && (
          <p className="text-xs text-red-600 dark:text-red-400">
            {submitFeedback.error.message}
          </p>
        )}
      </div>
    </form>
  );
}
