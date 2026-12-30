import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ClinicalExplanationPanel } from "./ClinicalExplanationPanel";
import * as api from "../../api/client";
import type { ClinicalExplanationData, ClinicalExplanationRequest } from "../../api/types";

vi.mock("../../api/client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../../api/client")>();
  return {
    ...actual,
    generateClinicalExplanation: vi.fn(),
    generateAssessmentExplanation: vi.fn(),
  };
});

const SAMPLE_REQUEST: ClinicalExplanationRequest = {
  specialty: "pulmonology",
  modality: "chest_xray",
  model_name: "Pulmonology DenseNet121",
  model_version: "joint15-tbx11k",
  primary_prediction: "Pneumonia",
  probability_display: 0.78,
  is_calibrated: true,
  score_type: "calibrated_probability",
  threshold: 0.5,
  findings: [
    {
      label_id: "pneumonia",
      display_name: "Pneumonia",
      score: 0.78,
      threshold: 0.5,
      above_threshold: true,
      is_calibrated: true,
      score_type: "calibrated_probability",
    },
  ],
};

const SAMPLE_RESPONSE: ClinicalExplanationData = {
  explanation_id: "exp-1",
  specialty: "pulmonology",
  modality: "chest_xray",
  model_name: "Pulmonology DenseNet121",
  model_version: "joint15-tbx11k",
  primary_prediction: "Pneumonia",
  probability_display: 0.78,
  is_calibrated: true,
  score_type: "calibrated_probability",
  threshold: 0.5,
  clinical_summary:
    "Possible finding of Pneumonia at 78.0% (calibrated probability) [S1]. Pending physician review.",
  finding_explanations: [
    {
      label_id: "pneumonia",
      display_name: "Pneumonia",
      score: 0.78,
      score_type: "calibrated_probability",
      is_calibrated: true,
      threshold: 0.5,
      above_threshold: true,
      summary: "Pneumonia is an infection in one or both lungs [S1].",
      clinical_significance: "Correlate clinically with symptoms and testing [S1].",
      citation_ids: ["S1"],
      evidence_status: "supported",
    },
  ],
  overall_clinical_significance: "Single-modality scores require clinician review [S1].",
  explainability_interpretation: "Grad-CAM shows model focus, not medical causation.",
  uncertainty_and_limitations: [
    "Generated via deterministic knowledge-base synthesis (no external LLM invoked).",
  ],
  supporting_references: [
    {
      citation_id: "S1",
      chunk_id: "mlp_pneumonia__s00_c00",
      doc_id: "mlp_pneumonia",
      title: "Pneumonia",
      source_org: "National Library of Medicine (MedlinePlus)",
      source_url: "https://medlineplus.gov/pneumonia.html",
      license: "Public Domain (U.S. Government / NLM)",
      publication_date: "Living Health Topic (NLM)",
      section: "Overview",
      specialty: "pulmonology",
      condition_tags: ["pneumonia"],
      modality: "chest_xray",
      snippet: "Pneumonia is an infection in one or both of your lungs.",
      rrf_score: 0.0328,
      rerank_score: 0.912,
    },
  ],
  physician_review_status: "pending_physician_review",
  generation_mode: "deterministic_kb",
  abstained: false,
  llm_provider: "none",
  cache_hit: false,
  kb_version: "1.0.0",
  safety_notices: ["Model outputs are possible findings requiring physician review."],
  citation_validation: {
    total_citations_emitted: 3,
    valid_citations: 3,
    stripped_invalid_citations: [],
    citation_accuracy: 1.0,
    flagged_unsupported_claims: [],
    unsupported_claim_rate: 0.0,
  },
  retrieval_trace: {
    queries: ["pneumonia chest x-ray"],
    filters_applied: { specialty: "pulmonology", modality: "chest_xray" },
    retrieval_mode: "hybrid_rrf_rerank",
    sparse_backend: "rank_bm25_okapi",
    dense_backend: "faiss_flat_ip:sentence_transformers",
    reranker_backend: "cross_encoder:BAAI/bge-reranker-base",
    embedding_model: "BAAI/bge-small-en-v1.5",
    reranker_model: "BAAI/bge-reranker-base",
    bm25_hits: 6,
    dense_hits: 6,
    rrf_candidates: 8,
    reranked_count: 1,
    top_evidence_score: 0.912,
    latency_ms: 42.5,
  },
  created_at: "2026-12-30T04:00:00Z",
};

function renderWithQuery(ui: React.ReactElement) {
  const qc = new QueryClient({ defaultOptions: { mutations: { retry: false } } });
  return render(<QueryClientProvider client={qc}>{ui}</QueryClientProvider>);
}

describe("ClinicalExplanationPanel", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("generates grounded explanation, expands references, and shows physician review status", async () => {
    vi.mocked(api.generateClinicalExplanation).mockResolvedValue({
      status: "success",
      data: SAMPLE_RESPONSE,
    });
    const user = userEvent.setup();

    renderWithQuery(
      <ClinicalExplanationPanel request={SAMPLE_REQUEST} resetKey="run-1" />
    );

    await user.click(screen.getByRole("button", { name: /Generate Clinical Explanation/i }));

    await waitFor(() => {
      expect(screen.getByTestId("rag-clinical-summary")).toHaveTextContent("78.0%");
    });

    expect(screen.getByText(/Evidence Supported/i)).toBeInTheDocument();
    expect(screen.getAllByText(/Pending Physician Review/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/1\/1 valid|3\/3 valid/i)).toBeInTheDocument();

    // Expand reference citation details
    await user.click(screen.getByRole("button", { name: /Pneumonia.*National Library of Medicine/i }));
    expect(
      screen.getByText(/Pneumonia is an infection in one or both of your lungs/i)
    ).toBeInTheDocument();
  });

  it("renders abstention state clearly when evidence is insufficient", async () => {
    vi.mocked(api.generateClinicalExplanation).mockResolvedValue({
      status: "success",
      data: {
        ...SAMPLE_RESPONSE,
        abstained: true,
        generation_mode: "abstained_insufficient_evidence",
        supporting_references: [],
        finding_explanations: [
          {
            ...SAMPLE_RESPONSE.finding_explanations[0],
            citation_ids: [],
            evidence_status: "abstained",
          },
        ],
      },
    });
    const user = userEvent.setup();

    renderWithQuery(
      <ClinicalExplanationPanel request={SAMPLE_REQUEST} resetKey="run-2" />
    );
    await user.click(screen.getByRole("button", { name: /Generate Clinical Explanation/i }));

    await waitFor(() => {
      expect(screen.getByText(/Evidence Insufficient · Abstained/i)).toBeInTheDocument();
    });
  });
});
