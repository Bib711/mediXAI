import { Link, useParams } from "react-router-dom";
import { Activity, ArrowLeft, FileText, Loader2, Printer, User } from "lucide-react";
import { useAssessment, useGenerateReport } from "../hooks/useApi";
import { useAuth } from "../contexts/AuthContext";
import { PageHeader } from "../components/common/PageHeader";
import { LoadingState } from "../components/common/LoadingState";
import { ErrorState } from "../components/common/ErrorState";
import { PredictionResultCard } from "../components/prediction/PredictionResultCard";
import { ExplanationView } from "../components/prediction/ExplanationView";
import { FeedbackForm } from "../components/prediction/FeedbackForm";
import { ClinicalExplanationPanel } from "../components/explanation/ClinicalExplanationPanel";
import { normalizeUnitProbability } from "../lib/utils";
import type { PredictionData } from "../api/types";

export function PredictionResultsPage() {
  const { assessmentId = "" } = useParams<{ assessmentId: string }>();
  const { user } = useAuth();
  const { data: assessment, isLoading, isError, error, refetch } = useAssessment(assessmentId);
  const generateReport = useGenerateReport();

  if (isLoading) {
    return <LoadingState text="Loading persisted assessment record..." />;
  }

  if (isError || !assessment) {
    return (
      <div className="space-y-4">
        <ErrorState
          title="Assessment Not Found"
          message={error?.message || `Could not load assessment '${assessmentId}'.`}
          onRetry={() => refetch()}
        />
        <Link
          to="/history"
          className="inline-flex items-center gap-1.5 text-xs font-medium text-muted-foreground hover:text-foreground transition-colors"
        >
          <ArrowLeft size={14} /> Back to Assessment History
        </Link>
      </div>
    );
  }

  const normalizedPrediction: PredictionData = {
    label: assessment.prediction,
    prediction_class: assessment.prediction_class,
    probabilities: assessment.class_probabilities ?? {},
    probability_display: normalizeUnitProbability(assessment.probability),
    low_confidence_flag: assessment.low_confidence_flag,
    flag_threshold: assessment.flag_threshold ?? 0.65,
  };

  const reportInfo = assessment.report ?? generateReport.data?.data;

  return (
    <div className="space-y-5 print:space-y-3">
      {/* Print-only clinical masthead */}
      <div className="hidden print:flex items-center justify-between border-b-2 border-slate-800 pb-2.5 mb-2">
        <div className="flex items-center gap-2.5">
          <Activity size={18} className="text-emerald-700" />
          <div>
            <p className="font-display text-sm font-bold text-slate-900">
              MediXAI Clinical Decision Support Report
            </p>
            <p className="text-[10px] text-slate-600">
              Experimental AI Summary — Physician Review Required
            </p>
          </div>
        </div>
        <div className="text-right text-[10px] text-slate-600 font-mono">
          <p>Clinician: {user?.name ?? assessment.doctor_id ?? "Authenticated Clinician"}</p>
          {reportInfo && <p>Report ID: {reportInfo.report_id.slice(0, 12)}</p>}
        </div>
      </div>

      <div className="no-print">
        <Link
          to="/history"
          className="inline-flex items-center gap-1.5 text-xs font-medium text-muted-foreground hover:text-foreground transition-colors"
        >
          <ArrowLeft size={14} /> Back to Assessment History
        </Link>
      </div>

      <div className="no-print">
        <PageHeader
          eyebrow="Persisted Clinical Assessment"
          title={assessment.prediction}
          description={`Recorded ${
            assessment.created_at
              ? new Date(assessment.created_at).toLocaleString()
              : "recently"
          }`}
          action={
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => generateReport.mutate(assessment.assessment_id)}
                disabled={generateReport.isPending || Boolean(reportInfo)}
                className="btn-secondary"
              >
                {generateReport.isPending ? (
                  <Loader2 size={14} className="animate-spin" />
                ) : (
                  <FileText size={14} />
                )}
                {reportInfo ? "Report Record Created" : "Create Report Record"}
              </button>
              <button
                type="button"
                onClick={() => window.print()}
                className="btn-primary"
              >
                <Printer size={14} />
                Print / Download PDF
              </button>
            </div>
          }
        />
      </div>

      {/* Patient Context Strip */}
      {assessment.patient && (
        <div className="surface-card px-5 py-3.5 flex flex-wrap items-center justify-between gap-3 print:break-inside-avoid">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-border bg-muted text-foreground print:text-blue-700">
              <User size={15} />
            </div>
            <div>
              <p className="text-sm font-semibold text-foreground print:text-slate-900">
                {assessment.patient.name}
              </p>
              <p className="text-xs font-mono text-muted-foreground print:text-slate-700">
                {assessment.patient.patient_code}
                {assessment.patient.gender ? ` · ${assessment.patient.gender}` : ""}
              </p>
            </div>
          </div>

          {reportInfo && (
            <span className="text-xs font-mono text-muted-foreground print:text-slate-700">
              Report Ref: {reportInfo.report_path}
            </span>
          )}
        </div>
      )}

      <PredictionResultCard
        prediction={normalizedPrediction}
        specialty={assessment.specialty}
        assessmentId={assessment.assessment_id}
        modelVersion={assessment.model_version}
        inputSummary={assessment.input_summary}
        timestamp={assessment.created_at}
      />

      <ExplanationView explanation={assessment.explanation} />

      <ClinicalExplanationPanel
        assessmentId={assessment.assessment_id}
        resetKey={assessment.assessment_id}
        autoLoad
        reviewStatusLabel={
          assessment.feedback
            ? `Clinician Review: ${assessment.feedback.review_status}`
            : "Pending Physician Review"
        }
      />

      <div className={assessment.feedback ? "print:break-inside-avoid" : "no-print"}>
        <FeedbackForm
          assessmentId={assessment.assessment_id}
          existingFeedback={
            assessment.feedback
              ? {
                  ...assessment.feedback,
                  assessment_id: assessment.assessment_id,
                }
              : null
          }
        />
      </div>
    </div>
  );
}
