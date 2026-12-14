import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  ClipboardCheck,
  Edit3,
  Loader2,
  Lock,
  LogOut,
  ThumbsDown,
  ThumbsUp,
} from "lucide-react";
import {
  clearStoredReviewerSession,
  createPulmonologyDemoSession,
  getStoredReviewerSession,
  setStoredReviewerSession,
  submitPulmonologyFeedback,
} from "../../api/pulmonologyReview";
import type {
  PulmonologyFeedbackData,
  PulmonologyFeedbackRequest,
  PulmonologyPredictionData,
  PulmonologyReviewDecision,
  PulmonologyScoreItem,
  ReviewerSession,
} from "../../api/types";

interface PulmonologyReviewCardProps {
  prediction: PulmonologyPredictionData;
  topFinding: PulmonologyScoreItem;
  formatFindingName: (displayName: string) => string;
  reviewerSession?: ReviewerSession | null;
  onSignOutReviewer?: () => void;
  onSignInDemoReviewer?: () => Promise<void> | void;
  onSubmitReview?: (payload: PulmonologyFeedbackRequest) => Promise<PulmonologyFeedbackData>;
  recordedReview?: PulmonologyFeedbackData | null;
  onReviewRecorded?: (saved: PulmonologyFeedbackData) => void;
}

const OTHER_FINDING_VALUE = "__other__";
const NO_ACUTE_FINDING_LABEL = "No acute cardiopulmonary finding";

const DECISION_DISPLAY_LABELS: Record<PulmonologyReviewDecision, string> = {
  accept: "Approved finding",
  reject: "Rejected finding",
  correct: "Corrected finding",
};

function formatPctOne(score: number): string {
  return `${Math.max(0, Math.min(100, score * 100)).toFixed(1)}%`;
}

function formatTimestamp(iso: string): string {
  const dt = new Date(iso);
  return Number.isNaN(dt.getTime()) ? iso : dt.toLocaleString();
}

export function PulmonologyReviewCard({
  prediction,
  topFinding,
  formatFindingName,
  reviewerSession,
  onSignOutReviewer,
  onSignInDemoReviewer,
  onSubmitReview,
  recordedReview: controlledRecordedReview,
  onReviewRecorded,
}: PulmonologyReviewCardProps) {
  const reviewKey = prediction.review_id ?? `${prediction.artifact_hash}-${topFinding.label_id}`;

  const [localSession, setLocalSession] = useState<ReviewerSession | null>(() =>
    getStoredReviewerSession()
  );
  const [decision, setDecision] = useState<PulmonologyReviewDecision | null>(null);
  const [correctedChoice, setCorrectedChoice] = useState("");
  const [customCorrected, setCustomCorrected] = useState("");
  const [comments, setComments] = useState("");
  const [formError, setFormError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [isSigningIn, setIsSigningIn] = useState(false);
  const [localRecordedReview, setLocalRecordedReview] =
    useState<PulmonologyFeedbackData | null>(null);

  const submittingRef = useRef(false);

  const activeSession = reviewerSession !== undefined ? reviewerSession : localSession;
  const recordedReview =
    controlledRecordedReview !== undefined ? controlledRecordedReview : localRecordedReview;

  // Belt-and-suspenders reset whenever the displayed inference changes.
  useEffect(() => {
    setDecision(null);
    setCorrectedChoice("");
    setCustomCorrected("");
    setComments("");
    setFormError(null);
    setIsSubmitting(false);
    setLocalRecordedReview(null);
    submittingRef.current = false;
  }, [reviewKey]);

  const alternativeFindings = useMemo(
    () =>
      prediction.scores
        .filter((item) => item.label_id !== topFinding.label_id)
        .map((item) => ({
          value: formatFindingName(item.display_name),
          label: `${formatFindingName(item.display_name)} (${formatPctOne(item.calibrated_score)})`,
        })),
    [prediction.scores, topFinding.label_id, formatFindingName]
  );

  const handleSelectDecision = (next: PulmonologyReviewDecision) => {
    setDecision(next);
    setFormError(null);
  };

  const handleSignOut = () => {
    setFormError(null);
    if (onSignOutReviewer) {
      onSignOutReviewer();
    } else {
      clearStoredReviewerSession(true);
      setLocalSession(null);
    }
  };

  const handleSignIn = async () => {
    setFormError(null);
    setIsSigningIn(true);
    try {
      if (onSignInDemoReviewer) {
        await onSignInDemoReviewer();
      } else {
        const res = await createPulmonologyDemoSession();
        setStoredReviewerSession(res.data);
        setLocalSession(res.data);
      }
    } catch (err) {
      setFormError(
        err instanceof Error ? err.message : "Unable to restore clinician session."
      );
    } finally {
      setIsSigningIn(false);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (submittingRef.current || isSubmitting || recordedReview) {
      return;
    }

    if (!decision) {
      setFormError("Select Approve finding, Reject finding, or Correct finding before submitting.");
      return;
    }

    const trimmedComments = comments.trim();
    if (decision === "reject" && !trimmedComments) {
      setFormError("A clinical reason in comments is required when rejecting a finding.");
      return;
    }

    let resolvedCorrected: string | null = null;
    if (decision === "correct") {
      if (!correctedChoice) {
        setFormError("Select a corrected finding before submitting a correction.");
        return;
      }
      if (correctedChoice === OTHER_FINDING_VALUE) {
        const customTrimmed = customCorrected.trim();
        if (!customTrimmed) {
          setFormError("Enter the corrected finding before submitting a correction.");
          return;
        }
        resolvedCorrected = customTrimmed;
      } else {
        resolvedCorrected = correctedChoice;
      }
    }

    if (!prediction.review_id) {
      setFormError(
        "Missing server review ID for this inference. Re-run chest X-ray analysis to submit."
      );
      return;
    }

    submittingRef.current = true;
    setIsSubmitting(true);
    setFormError(null);

    try {
      const payload: PulmonologyFeedbackRequest = {
        review_id: prediction.review_id,
        decision,
        corrected_finding: resolvedCorrected,
        comments: trimmedComments || null,
      };
      const saved = onSubmitReview
        ? await onSubmitReview(payload)
        : (await submitPulmonologyFeedback(payload)).data;

      setLocalRecordedReview(saved);
      onReviewRecorded?.(saved);
    } catch (err) {
      // Preserve draft inputs so the clinician can retry or sign in without losing notes.
      setFormError(
        err instanceof Error ? err.message : "Failed to submit clinician review."
      );
    } finally {
      submittingRef.current = false;
      setIsSubmitting(false);
    }
  };

  if (recordedReview) {
    return (
      <section
        data-testid="pulmonology-clinician-review"
        className="rounded-xl border border-border bg-background p-4 space-y-3.5"
      >
        <div data-testid="pulmonology-review-recorded" className="space-y-3">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div className="flex items-start gap-2.5">
              <CheckCircle2 size={18} className="text-emerald-500 mt-0.5 shrink-0" />
              <div>
                <h3 className="text-sm font-semibold text-foreground">
                  Clinician review recorded
                </h3>
                <p className="text-[11px] text-muted-foreground">
                  Applied to {formatFindingName(recordedReview.finding_display_name)} ·{" "}
                  {formatPctOne(recordedReview.score)}
                </p>
              </div>
            </div>
            <span
              data-testid="pulmonology-review-status-badge"
              className="rounded-full border border-amber-500/35 bg-amber-500/10 px-2.5 py-0.5 text-[10px] font-mono font-semibold uppercase text-amber-700 dark:text-amber-300"
            >
              Pending verification
            </span>
          </div>

          <div className="rounded-lg border border-border bg-card px-3.5 py-2.5 space-y-1.5 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-muted-foreground">Decision</span>
              <span
                data-testid="pulmonology-review-recorded-decision"
                className="font-semibold text-foreground"
              >
                {DECISION_DISPLAY_LABELS[recordedReview.decision] ?? recordedReview.decision}
              </span>
            </div>

            {recordedReview.corrected_finding && (
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-muted-foreground">Corrected finding</span>
                <span
                  data-testid="pulmonology-review-recorded-correction"
                  className="font-medium text-foreground"
                >
                  {recordedReview.corrected_finding}
                </span>
              </div>
            )}

            {recordedReview.comments && (
              <div className="pt-1 border-t border-border/60 space-y-0.5">
                <span className="text-[11px] font-mono uppercase tracking-wider text-muted-foreground">
                  Review notes
                </span>
                <p
                  data-testid="pulmonology-review-recorded-comments"
                  className="text-foreground whitespace-pre-wrap break-words"
                >
                  {recordedReview.comments}
                </p>
              </div>
            )}

            <div className="pt-1.5 border-t border-border/60 flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono text-muted-foreground">
              <span>
                Reviewer: {recordedReview.reviewer_id} · Model: {recordedReview.model_version}
              </span>
              <span>{formatTimestamp(recordedReview.created_at)}</span>
            </div>
            <div className="text-[10px] font-mono text-muted-foreground truncate">
              Review ID: {recordedReview.review_id}
            </div>
          </div>

          <p className="text-[11px] leading-relaxed text-muted-foreground">
            This review applies to this finding with{" "}
            <strong className="font-medium text-foreground">Pending verification</strong> status.
          </p>
        </div>
      </section>
    );
  }

  return (
    <section
      data-testid="pulmonology-clinician-review"
      className="rounded-xl border border-border bg-background p-4 space-y-3.5"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-foreground flex items-center gap-1.5">
            <ClipboardCheck size={15} className="text-blue-500 shrink-0" />
            Clinician Review
          </h3>
          <p className="text-[11px] text-muted-foreground mt-0.5">
            Decision applies to this finding and remains{" "}
            <strong className="font-medium text-foreground">Pending verification</strong>.
          </p>
        </div>
        <span className="rounded border border-border bg-card px-2 py-0.5 text-[10px] font-mono uppercase text-muted-foreground shrink-0">
          Pending verification
        </span>
      </div>

      {/* Target finding and score context */}
      <div
        data-testid="pulmonology-review-target"
        className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border bg-card px-3 py-2 text-xs"
      >
        <div className="font-medium text-foreground tabular-nums">
          Reviewing: {formatFindingName(topFinding.display_name)} ·{" "}
          {formatPctOne(topFinding.calibrated_score)}
        </div>
        <span className="font-mono text-[10px] text-muted-foreground">
          {prediction.model_version}
        </span>
      </div>

      {/* Authenticated clinician session status */}
      <div
        data-testid="pulmonology-review-session"
        className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-muted-foreground"
      >
        {activeSession ? (
          <>
            <span>
              Signed in as{" "}
              <strong className="font-medium text-foreground">
                {activeSession.user.name}
              </strong>{" "}
              <span className="font-mono">({activeSession.user.user_id})</span>
            </span>
            <button
              type="button"
              data-testid="pulmonology-reviewer-signout"
              onClick={handleSignOut}
              className="inline-flex items-center gap-1 rounded border border-border bg-card px-2 py-0.5 text-[10px] font-mono text-muted-foreground hover:text-foreground transition-colors"
            >
              <LogOut size={10} />
              Sign out
            </button>
          </>
        ) : (
          <>
            <span className="inline-flex items-center gap-1 text-amber-700 dark:text-amber-300">
              <Lock size={11} />
              Not signed in — authenticated reviewer required to submit
            </span>
            <button
              type="button"
              data-testid="pulmonology-reviewer-signin"
              onClick={() => void handleSignIn()}
              disabled={isSigningIn}
              className="inline-flex items-center gap-1 rounded border border-blue-500/40 bg-blue-500/10 px-2 py-0.5 text-[10px] font-mono text-blue-700 dark:text-blue-300 hover:bg-blue-500/20 transition-colors"
            >
              {isSigningIn ? "Signing in..." : "Sign in as Dr. Demo"}
            </button>
          </>
        )}
      </div>

      <form onSubmit={handleSubmit} className="space-y-3" noValidate>
        {/* Decision Toggle Buttons (modeled on Cardiology FeedbackForm) */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
          <button
            type="button"
            data-testid="pulmonology-review-accept"
            aria-pressed={decision === "accept"}
            onClick={() => handleSelectDecision("accept")}
            disabled={isSubmitting}
            className={`flex items-center justify-center gap-1.5 rounded-lg border px-2.5 py-2 text-xs font-medium transition-all ${
              decision === "accept"
                ? "border-emerald-500 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                : "border-border bg-card text-muted-foreground hover:text-foreground"
            }`}
          >
            <ThumbsUp size={13} />
            Approve finding
          </button>

          <button
            type="button"
            data-testid="pulmonology-review-reject"
            aria-pressed={decision === "reject"}
            onClick={() => handleSelectDecision("reject")}
            disabled={isSubmitting}
            className={`flex items-center justify-center gap-1.5 rounded-lg border px-2.5 py-2 text-xs font-medium transition-all ${
              decision === "reject"
                ? "border-red-500 bg-red-500/15 text-red-700 dark:text-red-300"
                : "border-border bg-card text-muted-foreground hover:text-foreground"
            }`}
          >
            <ThumbsDown size={13} />
            Reject finding
          </button>

          <button
            type="button"
            data-testid="pulmonology-review-correct"
            aria-pressed={decision === "correct"}
            onClick={() => handleSelectDecision("correct")}
            disabled={isSubmitting}
            className={`flex items-center justify-center gap-1.5 rounded-lg border px-2.5 py-2 text-xs font-medium transition-all ${
              decision === "correct"
                ? "border-amber-500 bg-amber-500/15 text-amber-700 dark:text-amber-300"
                : "border-border bg-card text-muted-foreground hover:text-foreground"
            }`}
          >
            <Edit3 size={13} />
            Correct finding
          </button>
        </div>

        {/* Corrected Finding Field */}
        {decision === "correct" && (
          <div className="space-y-2">
            <div>
              <label
                htmlFor={`corrected-finding-${reviewKey}`}
                className="block text-xs font-medium text-foreground mb-1"
              >
                Corrected finding <span className="text-red-500">*</span>
              </label>
              <select
                id={`corrected-finding-${reviewKey}`}
                data-testid="pulmonology-corrected-select"
                value={correctedChoice}
                onChange={(e) => {
                  setCorrectedChoice(e.target.value);
                  setFormError(null);
                }}
                disabled={isSubmitting}
                className="clinical-input"
              >
                <option value="">Select corrected finding...</option>
                {alternativeFindings.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
                <option value={NO_ACUTE_FINDING_LABEL}>{NO_ACUTE_FINDING_LABEL}</option>
                <option value={OTHER_FINDING_VALUE}>Other radiographic finding (specify)</option>
              </select>
            </div>

            {correctedChoice === OTHER_FINDING_VALUE && (
              <div>
                <label
                  htmlFor={`corrected-other-${reviewKey}`}
                  className="block text-xs font-medium text-foreground mb-1"
                >
                  Specify corrected finding <span className="text-red-500">*</span>
                </label>
                <input
                  id={`corrected-other-${reviewKey}`}
                  type="text"
                  data-testid="pulmonology-corrected-other-input"
                  value={customCorrected}
                  onChange={(e) => {
                    setCustomCorrected(e.target.value);
                    setFormError(null);
                  }}
                  maxLength={120}
                  disabled={isSubmitting}
                  placeholder="Enter concise chest X-ray finding..."
                  className="clinical-input"
                />
              </div>
            )}
          </div>
        )}

        {/* Comments Field + PHI Warning */}
        <div>
          <label
            htmlFor={`review-comments-${reviewKey}`}
            className="block text-xs font-medium text-foreground mb-1"
          >
            Comments{" "}
            {decision === "reject" ? (
              <span className="text-red-600 dark:text-red-400">
                * (Reason required for rejection)
              </span>
            ) : (
              <span className="text-muted-foreground font-normal">(Optional)</span>
            )}
          </label>
          <textarea
            id={`review-comments-${reviewKey}`}
            data-testid="pulmonology-review-comments"
            value={comments}
            onChange={(e) => {
              setComments(e.target.value);
              setFormError(null);
            }}
            rows={2}
            maxLength={2000}
            disabled={isSubmitting}
            placeholder={
              decision === "reject"
                ? "Provide clinical rationale for rejecting this finding..."
                : "Clinical notes on this finding..."
            }
            className="clinical-input min-h-[72px] resize-y"
          />
          <p
            data-testid="pulmonology-review-privacy-note"
            className="mt-1 text-[11px] text-muted-foreground"
          >
            Please leave patient names, medical record numbers, dates, and other identifiers out
            of comments.
          </p>
        </div>

        {formError && (
          <div
            role="alert"
            data-testid="pulmonology-review-error"
            className="flex items-start gap-2 rounded-lg border border-red-500/35 bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300"
          >
            <AlertCircle size={14} className="shrink-0 mt-0.5" />
            <span>{formError}</span>
          </div>
        )}

        <button
          type="submit"
          data-testid="pulmonology-review-submit"
          disabled={isSubmitting || !prediction.review_id}
          className="btn-primary w-full py-2"
        >
          {isSubmitting ? (
            <>
              <Loader2 size={14} className="animate-spin" />
              Submitting review...
            </>
          ) : (
            "Submit Review"
          )}
        </button>
      </form>
    </section>
  );
}
