import { fireEvent, render, screen } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { describe, expect, it, vi } from "vitest";
import { EcgAnalysisPanel } from "./EcgAnalysisPanel";
import { ReconciliationPanel } from "./ReconciliationPanel";
import type { EcgPredictionData, ReconciliationResult } from "../../api/types";

vi.mock("../../api/client", () => ({
  submitFeedback: vi.fn(),
  createCardiologyReview: vi.fn(() =>
    Promise.resolve({
      status: "success",
      data: {
        review_id: "rev-1234567890",
        patient_id: "p1",
        doctor_id: "d1",
        rule_version: "0.1.0-pending-cardiologist-review",
        reconciliation_state: "D",
        reconciliation_snapshot: {},
        clinician_first_mode: false,
        resolution: "ecg_consistent",
        review_status: "pending",
      },
    })
  ),
}));

const MOCK_ECG_RESULT: EcgPredictionData = {
  assessment_id: "ecg-assess-1",
  specialty: "cardiology",
  model_key: "cardiology_ecg",
  input_type: "ecg",
  model_version: "1.0.0-resnet1d18-cardio14",
  artifact_hash_sha256: "2ee0e4c137594034319a78d45babf9fcbbf489df8bde548b3d941acab34ae735",
  calibration_method: "platt",
  release_status: "research_only",
  is_clinically_releasable: false,
  device: "cpu",
  source_format: "wfdb",
  sampling_rate_hz_input: 100,
  sampling_rate_hz_model: 100,
  duration_s: 10,
  window_duration_s: 10,
  quality_warnings: [],
  max_abs_mv: 1.4,
  lead_names: ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"],
  display_waveform_mv: Array.from({ length: 12 }, () => Array.from({ length: 100 }, () => 0.1)),
  findings: [
    {
      label_id: "MI",
      display_name: "Myocardial Infarction Pattern",
      category: "superclass",
      score: 0.72,
      threshold: 0.36,
      flagged: true,
      description_draft: "Draft (pending cardiologist review).",
    },
    {
      label_id: "NORM",
      display_name: "Normal ECG",
      category: "superclass",
      score: 0.12,
      threshold: 0.36,
      flagged: false,
      description_draft: "Draft (pending cardiologist review).",
    },
  ],
  ranked_findings: [
    {
      label_id: "MI",
      display_name: "Myocardial Infarction Pattern",
      category: "superclass",
      score: 0.72,
      threshold: 0.36,
      flagged: true,
      description_draft: "Draft (pending cardiologist review).",
    },
    {
      label_id: "NORM",
      display_name: "Normal ECG",
      category: "superclass",
      score: 0.12,
      threshold: 0.36,
      flagged: false,
      description_draft: "Draft (pending cardiologist review).",
    },
  ],
  flagged_labels: ["MI"],
  explanation: {
    method: "integrated_gradients",
    label_id: "MI",
    per_lead_importance: { II: 0.25, III: 0.2, AVF: 0.15 },
    time_attribution: Array.from({ length: 20 }, () => 0.3),
    lead_time_attribution: Array.from({ length: 12 }, () => Array.from({ length: 20 }, () => 0.3)),
    bins: 20,
    disclaimer: "Model sensitivity only.",
  },
  processing_time_ms: 195,
  disclaimers: ["RESEARCH ONLY"],
};

const MOCK_RECONCILIATION: ReconciliationResult = {
  rule_version: "0.1.0-pending-cardiologist-review",
  wording_status: "pending_cardiologist_review",
  state: "D",
  title: "Discordant: ECG Ischemia Flagged, Clinical Lower",
  severity: "high_attention",
  message: "Prioritize manual strip review (pending cardiologist review).",
  no_combined_score_notice:
    "No combined probability, score, or unified diagnosis is produced. Both pathways remain independent decision-support signals for clinician review.",
  rf_pathway: {
    assessment_id: "rf-1",
    status: "lower",
    prediction_class: 0,
    probability_disease: 0.18,
    probability_display: 0.82,
    low_confidence_flag: false,
    flag_threshold: 0.65,
    restecg: 0,
  },
  ecg_pathway: {
    assessment_id: "ecg-assess-1",
    ischemia_status: "ischemia_flagged",
    ischemia_flagged_labels: ["MI"],
    other_flagged_labels: ["AFIB"],
    norm_flagged: false,
    all_flagged_labels: ["AFIB", "MI"],
  },
  temporal_window_hours: 24,
  temporal_gap_hours: 30.5,
  temporal_gap_warning: true,
  warnings: [
    {
      code: "restecg_normal_vs_ecg_flagged",
      severity: "warning",
      message: "Clinician-entered restecg is 0 (Normal), whereas the ECG model flagged: AFIB, MI.",
    },
    {
      code: "temporal_gap_exceeded",
      severity: "warning",
      message: "Clinical parameters and ECG timestamps are 30.5 hours apart.",
    },
  ],
};

describe("Cardiology ECG and Reconciliation UI", () => {
  it("renders non-color-only threshold flags, research badge, IG overlay, and rejects PDF waveforms", async () => {
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const onRunEcg = vi.fn(() => Promise.resolve());
    render(
      <QueryClientProvider client={qc}>
        <EcgAnalysisPanel
          selectedPatient={null}
          result={MOCK_ECG_RESULT}
          isSubmitting={false}
          onRunEcg={onRunEcg}
          onClear={vi.fn()}
        />
      </QueryClientProvider>
    );

    expect(screen.getAllByText(/research_only/i).length).toBeGreaterThan(0);
    expect(screen.getByText("FLAGGED ≥ 0.36")).toBeInTheDocument();
    expect(screen.getByText("Below 0.36")).toBeInTheDocument();
    expect(screen.getByText(/IG Overlay \(MI\)/i)).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /12-lead ECG waveform strip/i })).toBeInTheDocument();

    // Reject PDF upload client-side with clear guidance
    const fileInput = document.querySelector('input[type="file"]') as HTMLInputElement;
    const pdf = new File(["%PDF"], "report.pdf", { type: "application/pdf" });
    fireEvent.change(fileInput, { target: { files: [pdf] } });
    fireEvent.click(screen.getByRole("button", { name: /Analyze 12-Lead ECG/i }));
    expect(await screen.findByText(/digitization is not supported/i)).toBeInTheDocument();
    expect(onRunEcg).not.toHaveBeenCalled();
  });

  it("renders side-by-side reconciliation with State D, warnings, and zero combined score", () => {
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={qc}>
        <ReconciliationPanel
          patientId="p1"
          rfAssessmentId="rf-1"
          ecgAssessmentId="ecg-assess-1"
          reconciliation={MOCK_RECONCILIATION}
        />
      </QueryClientProvider>
    );

    expect(screen.getByText("State D")).toBeInTheDocument();
    expect(screen.getByText(/No combined probability, score, or unified diagnosis/i)).toBeInTheDocument();
    expect(screen.getByText(/restecg is 0 \(Normal\)/i)).toBeInTheDocument();
    expect(screen.getByText(/30.5 hours apart/i)).toBeInTheDocument();
    expect(screen.getByText("AFIB")).toBeInTheDocument();
    expect(screen.queryByText(/Combined Risk/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Overall Score/i)).not.toBeInTheDocument();

    // Toggle clinician-first mode hides comparison until revealed
    fireEvent.click(screen.getByLabelText(/Clinician-first mode/i));
    expect(screen.getByText(/Reveal Side-by-Side Comparison/i)).toBeInTheDocument();
    fireEvent.click(screen.getByText(/Reveal Side-by-Side Comparison/i));
    expect(screen.getByText("State D")).toBeInTheDocument();
  });
});
