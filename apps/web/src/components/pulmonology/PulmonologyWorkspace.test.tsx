import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ThemeProvider } from "../../contexts/ThemeContext";
import { PulmonologyUploadPanel } from "./PulmonologyUploadPanel";
import { PulmonologyResultsPanel } from "./PulmonologyResultsPanel";
import type {
  PulmonologyFeedbackData,
  PulmonologyPredictionData,
  PulmonologyScoreItem,
  ReviewerSession,
} from "../../api/types";

const ORDERED_14_LABELS = [
  "atelectasis",
  "cardiomegaly",
  "consolidation",
  "pulmonary_edema",
  "pleural_effusion",
  "pneumonia",
  "pneumothorax",
  "infiltration",
  "emphysema",
  "pulmonary_fibrosis",
  "pleural_thickening",
  "lung_nodule",
  "lung_mass",
  "hernia",
];

function makeMockResult(
  mode: "threshold_met" | "below_threshold",
  reviewId = "prvw_test_review_01"
): PulmonologyPredictionData {
  const calibrated_scores: Record<string, number> = {};
  const scores: PulmonologyScoreItem[] = ORDERED_14_LABELS.map((label, idx) => {
    let val = Number((0.02 + idx * 0.01).toFixed(4));
    let thr = 0.25;
    if (mode === "threshold_met") {
      if (label === "pleural_effusion") {
        val = 0.78;
        thr = 0.31;
      } else if (label === "pulmonary_fibrosis") {
        val = 0.61;
        thr = 0.2;
      }
    }
    calibrated_scores[label] = val;
    return {
      label_id: label,
      display_name: label.replace(/_/g, " ").replace(/\b\w/g, (m) => m.toUpperCase()),
      calibrated_score: val,
      raw_logit: -0.5,
      temperature: 1.1,
      bias: -2.0,
      frozen_threshold: thr,
      above_frozen_threshold: val >= thr,
      clinical_release_status: "withheld",
      clinical_release_reasons: ["exploratory_val_only_mode: held-out test set not evaluated"],
    };
  });

  const ranked_scores = [...scores].sort((a, b) => b.calibrated_score - a.calibrated_score);
  return {
    specialty: "pulmonology",
    mode: "research_demo",
    demo_banner: "Research demo · Not for clinical use",
    clinical_release_approved: false,
    release_status: "withheld",
    release_note: "Research demo checkpoint · clinical release withheld until all targets pass.",
    model_version: "joint15-tbx11k-tb-only",
    backbone: "densenet121",
    device: "cpu",
    artifact_hash: "4c8b3bdb60d0c9da930492d3359d19fc856f13454df44843d9d55ea7b14e88b2",
    preprocessing: {
      resolution: 224,
      normalization: "imagenet",
      preserve_aspect_ratio: true,
      pad_value: 0,
      mask_border_fraction: 0.0,
    },
    ordered_labels: ORDERED_14_LABELS,
    scores,
    ranked_scores,
    summary: {
      headline_status: mode,
      headline_label: "Highest research score",
      cutoff_label: mode === "threshold_met" ? "Above research cutoff" : "Below research cutoff",
      top_finding_above_cutoff: mode === "threshold_met",
      top_finding: ranked_scores[0],
      cleared_findings: ranked_scores.filter((s) => s.above_frozen_threshold),
      other_cleared_findings: ranked_scores.slice(1).filter((s) => s.above_frozen_threshold),
      cleared_count: ranked_scores.filter((s) => s.above_frozen_threshold).length,
      total_findings: 14,
    },
    calibrated_scores,
    review_id: reviewId,
    disclaimers: ["Research demo · Not for clinical use."],
  };
}

const DEMO_SESSION: ReviewerSession = {
  token: "demo-token-demo-doctor",
  user: {
    user_id: "demo-doctor",
    name: "Dr. Demo",
    email: "demo@medixai.local",
    role: "doctor",
  },
};

describe("Pulmonology Workspace UI", () => {
  it("shows upload guidance without demo banners or cautionary warnings, rejects unsupported files, and resets optional symptoms on replace/clear", async () => {
    const user = userEvent.setup({ applyAccept: false });
    const onSubmitFile = vi.fn().mockResolvedValue(undefined);
    const onClearAll = vi.fn();

    render(
      <ThemeProvider>
        <PulmonologyUploadPanel
          modelVersion="joint15-tbx11k-tb-only"
          labelCount={14}
          releaseNote="Checkpoint joint15-tbx11k-tb-only (14 findings, densenet121) was calibrated on development validation data with clinical release withheld pending held-out test evaluation. All scores are unapproved research outputs only."
          isSubmitting={false}
          onSubmitFile={onSubmitFile}
          onClearAll={onClearAll}
        />
      </ThemeProvider>
    );

    expect(screen.getByText("Chest X-Ray Upload")).toBeInTheDocument();
    expect(screen.queryByText(/Research demo/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Release Withheld/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Not for clinical use/i)).not.toBeInTheDocument();
    expect(screen.getByText(/original frontal X-ray export/i)).toBeInTheDocument();
    expect(screen.getByText(/Include both lungs/i)).toBeInTheDocument();

    const fileInput = screen.getByTestId("pulmonology-file-input") as HTMLInputElement;
    const unsupportedFile = new File(["%PDF-1.4"], "notes.pdf", { type: "application/pdf" });
    await user.upload(fileInput, unsupportedFile);

    expect(await screen.findByRole("alert")).toHaveTextContent(/Unsupported file format/i);
    expect(onSubmitFile).not.toHaveBeenCalled();

    const validPng = new File(["\x89PNG\r\n\x1a\n"], "chest_xray_1.png", { type: "image/png" });
    await user.upload(fileInput, validPng);

    const symptomNames = ["Cough", "Fever", "Shortness of breath", "Chest pain", "Sputum"];
    for (const name of symptomNames) {
      const sel = screen.getByLabelText(name) as HTMLSelectElement;
      expect(sel.value).toBe("");
      expect(Array.from(sel.options).map((o) => o.text)).toEqual(["Unspecified", "Present", "Absent"]);
    }

    await user.selectOptions(screen.getByLabelText("Cough"), "present");
    await user.selectOptions(screen.getByLabelText("Fever"), "absent");
    expect((screen.getByLabelText("Cough") as HTMLSelectElement).value).toBe("present");
    expect((screen.getByLabelText("Fever") as HTMLSelectElement).value).toBe("absent");

    await user.click(screen.getByRole("button", { name: /Analyze Chest X-Ray/i }));
    await waitFor(() => {
      expect(onSubmitFile).toHaveBeenCalledTimes(1);
    });
    expect(onSubmitFile.mock.calls[0][0].name).toBe("chest_xray_1.png");

    // Replacing the image resets symptoms
    const secondPng = new File(["\x89PNG\r\n\x1a\n"], "chest_xray_2.png", { type: "image/png" });
    await user.upload(fileInput, secondPng);
    expect((screen.getByLabelText("Cough") as HTMLSelectElement).value).toBe("");
    expect((screen.getByLabelText("Fever") as HTMLSelectElement).value).toBe("");

    // Setting and clearing also resets symptoms
    await user.selectOptions(screen.getByLabelText("Sputum"), "present");
    expect((screen.getByLabelText("Sputum") as HTMLSelectElement).value).toBe("present");
    await user.click(screen.getByRole("button", { name: /Clear/i }));
    expect(screen.queryByLabelText("Sputum")).not.toBeInTheDocument();

    // Re-uploading shows fresh Unspecified defaults
    await user.upload(fileInput, validPng);
    expect((screen.getByLabelText("Sputum") as HTMLSelectElement).value).toBe("");
  });

  it("ranks all 14 scores highest-to-lowest without demo banners or cautionary release warnings", () => {
    const resultData = makeMockResult("threshold_met");

    render(
      <ThemeProvider>
        <PulmonologyResultsPanel
          result={{ data: resultData, processingTime: 84 }}
          modelVersion={resultData.model_version}
          modelType="PyTorch densenet121"
          labelCount={14}
        />
      </ThemeProvider>
    );

    expect(screen.getByText("Chest X-Ray Analysis")).toBeInTheDocument();
    expect(screen.queryByText(/Research demo/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Not for clinical use/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Clinical Release Status/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/^withheld$/i)).not.toBeInTheDocument();
    expect(screen.getByTestId("pulmonology-top-label")).toHaveTextContent("Highest predicted score");
    expect(screen.getByTestId("pulmonology-top-cutoff-badge")).toHaveTextContent(
      "Above cutoff"
    );
    expect(screen.getByTestId("pulmonology-top-headline")).toHaveTextContent("Pleural effusion · 78.0%");
    expect(screen.getByTestId("pulmonology-other-cleared")).toHaveTextContent("Pulmonary fibrosis · 61.0%");
    expect(screen.getByText(/All Calibrated Model Scores \(14\)/i)).toBeInTheDocument();

    const list = screen.getByTestId("pulmonology-scores-list");
    expect(list.children).toHaveLength(14);
    expect(screen.queryByTestId("pulmonology-score-tuberculosis")).not.toBeInTheDocument();
    const renderedIds = Array.from(list.children).map((el) => el.getAttribute("data-testid"));
    expect(renderedIds[0]).toBe("pulmonology-score-pleural_effusion");
    expect(renderedIds[1]).toBe("pulmonology-score-pulmonary_fibrosis");
  });

  it("shows Highest predicted score and Below cutoff when no score crosses cutoff", () => {
    const resultData = makeMockResult("below_threshold");

    render(
      <ThemeProvider>
        <PulmonologyResultsPanel
          result={{ data: resultData, processingTime: 79 }}
          modelVersion={resultData.model_version}
          modelType="PyTorch densenet121"
          labelCount={14}
        />
      </ThemeProvider>
    );

    expect(screen.getByTestId("pulmonology-top-label")).toHaveTextContent("Highest predicted score");
    expect(screen.getByTestId("pulmonology-top-cutoff-badge")).toHaveTextContent(
      "Below cutoff"
    );
    expect(screen.getByTestId("pulmonology-top-headline")).toHaveTextContent("Hernia · 15.0%");
    expect(screen.queryByTestId("pulmonology-other-cleared")).not.toBeInTheDocument();

    const list = screen.getByTestId("pulmonology-scores-list");
    expect(list.children).toHaveLength(14);
    const renderedIds = Array.from(list.children).map((el) => el.getAttribute("data-testid"));
    expect(renderedIds[0]).toBe("pulmonology-score-hernia");
  });

  it("renders Grad-CAM and LIME overlays below Highest predicted score for the same winning finding", () => {
    const resultData = makeMockResult("below_threshold");
    resultData.image_explanation = {
      label_id: "hernia",
      grad_cam: "iVBORw0KGgo=",
      lime: "iVBORw0KGgo=",
      lime_status: "ok",
      lime_fit_r2: 0.732,
      lime_score_range: 0.415,
    };

    render(
      <ThemeProvider>
        <PulmonologyResultsPanel
          result={{ data: resultData, processingTime: 79 }}
          modelVersion={resultData.model_version}
          modelType="PyTorch densenet121"
          labelCount={14}
        />
      </ThemeProvider>
    );

    expect(screen.getByText(/Image explanation for Hernia/i)).toBeInTheDocument();
    expect(screen.getByAltText("Grad-CAM overlay for Hernia")).toHaveAttribute(
      "src",
      "data:image/png;base64,iVBORw0KGgo="
    );
    expect(screen.getByAltText("LIME overlay for Hernia")).toHaveAttribute(
      "src",
      "data:image/png;base64,iVBORw0KGgo="
    );
    expect(screen.getByTestId("lime-legend")).toHaveTextContent(/Raises score when visible/i);
    expect(screen.getByTestId("lime-legend")).toHaveTextContent(/Lowers score when visible/i);
    expect(screen.getByTestId("lime-legend")).toHaveTextContent(/Unselected: grayscale/i);
    expect(screen.getByTestId("lime-surrogate-fit")).toHaveTextContent(/R²=0\.732/);
    expect(
      screen.queryByText(/Research overlays show model behavior/i)
    ).not.toBeInTheDocument();
  });

  it("shows LIME explanation unreliable notice while preserving scores and Grad-CAM", () => {
    const resultData = makeMockResult("threshold_met");
    resultData.image_explanation = {
      label_id: "pleural_effusion",
      grad_cam: "iVBORw0KGgo=",
      lime: null,
      lime_status: "unreliable",
      lime_fit_r2: 0.091,
      lime_score_range: 0.018,
      lime_message: "LIME explanation unreliable for this image",
    };

    render(
      <ThemeProvider>
        <PulmonologyResultsPanel
          result={{ data: resultData, processingTime: 84 }}
          modelVersion={resultData.model_version}
          modelType="PyTorch densenet121"
          labelCount={14}
        />
      </ThemeProvider>
    );

    expect(screen.getByTestId("pulmonology-scores-list").children).toHaveLength(14);
    expect(screen.getByTestId("lime-unreliable-notice")).toHaveTextContent(
      "LIME explanation unreliable for this image"
    );
    expect(screen.getByTestId("lime-surrogate-fit")).toHaveTextContent(/R²=0\.091/);
    expect(screen.getByAltText("Grad-CAM overlay for Pleural effusion")).toBeInTheDocument();
  });

  it("keeps all 14 scores visible and identifies unavailable overlays when an explanation fails", () => {
    const resultData = makeMockResult("threshold_met");
    resultData.image_explanation = {
      label_id: "pleural_effusion",
      grad_cam: null,
      lime: "iVBORw0KGgo=",
      lime_status: "ok",
    };

    render(
      <ThemeProvider>
        <PulmonologyResultsPanel
          result={{ data: resultData, processingTime: 84 }}
          modelVersion={resultData.model_version}
          modelType="PyTorch densenet121"
          labelCount={14}
        />
      </ThemeProvider>
    );

    expect(screen.getByTestId("pulmonology-scores-list").children).toHaveLength(14);
    expect(screen.getByText("Grad-CAM unavailable for this image.")).toBeInTheDocument();
    expect(screen.getByAltText("LIME overlay for Pleural effusion")).toBeInTheDocument();
  });

  it("renders Clinician Review below explanations, approves with pending status, and blocks double-clicks", async () => {
    const user = userEvent.setup();
    const resultData = makeMockResult("threshold_met", "prvw_approve_01");
    resultData.image_explanation = {
      label_id: "pleural_effusion",
      grad_cam: "iVBORw0KGgo=",
      lime: "iVBORw0KGgo=",
      lime_status: "ok",
    };

    let resolveSubmit!: (val: PulmonologyFeedbackData) => void;
    const onSubmitReview = vi.fn(
      () =>
        new Promise<PulmonologyFeedbackData>((resolve) => {
          resolveSubmit = resolve;
        })
    );

    render(
      <ThemeProvider>
        <PulmonologyResultsPanel
          result={{ data: resultData, processingTime: 80 }}
          modelVersion={resultData.model_version}
          modelType="PyTorch densenet121"
          labelCount={14}
          reviewerSession={DEMO_SESSION}
          onSubmitReview={onSubmitReview}
        />
      </ThemeProvider>
    );

    const explanationEl = screen.getByTestId("pulmonology-image-explanation");
    const reviewEl = screen.getByTestId("pulmonology-clinician-review");
    expect(
      Boolean(
        explanationEl.compareDocumentPosition(reviewEl) & Node.DOCUMENT_POSITION_FOLLOWING
      )
    ).toBe(true);
    expect(screen.getByTestId("pulmonology-review-target")).toHaveTextContent(
      /Reviewing:\s*Pleural effusion · 78\.0%/i
    );
    expect(screen.getByTestId("pulmonology-review-privacy-note")).toHaveTextContent(
      /leave patient names/i
    );

    await user.click(screen.getByTestId("pulmonology-review-accept"));
    await user.type(
      screen.getByTestId("pulmonology-review-comments"),
      "Matches lateral sulcus blunting"
    );

    const submitBtn = screen.getByTestId("pulmonology-review-submit");
    await user.click(submitBtn);
    expect(submitBtn).toBeDisabled();
    await user.click(submitBtn);
    expect(onSubmitReview).toHaveBeenCalledTimes(1);
    expect(onSubmitReview).toHaveBeenCalledWith({
      review_id: "prvw_approve_01",
      decision: "accept",
      corrected_finding: null,
      comments: "Matches lateral sulcus blunting",
    });

    resolveSubmit({
      feedback_id: "pfb_001",
      review_id: "prvw_approve_01",
      finding_label_id: "pleural_effusion",
      finding_display_name: "Pleural Effusion",
      score: 0.78,
      model_version: "joint15-tbx11k-tb-only",
      artifact_hash: resultData.artifact_hash,
      decision: "accept",
      corrected_finding: null,
      comments: "Matches lateral sulcus blunting",
      reviewer_id: "demo-doctor",
      review_status: "pending",
      created_at: "2026-12-13T09:15:00Z",
    });

    await waitFor(() => {
      expect(screen.getByTestId("pulmonology-review-recorded")).toBeInTheDocument();
    });
    expect(screen.getByTestId("pulmonology-review-status-badge")).toHaveTextContent(
      "Pending verification"
    );
    expect(screen.getByTestId("pulmonology-review-recorded-decision")).toHaveTextContent(
      "Approved finding"
    );
    expect(screen.getByTestId("pulmonology-review-recorded-comments")).toHaveTextContent(
      "Matches lateral sulcus blunting"
    );
  });

  it("requires a reason for rejection and a corrected finding for correction", async () => {
    const user = userEvent.setup();
    const resultData = makeMockResult("threshold_met", "prvw_validate_01");
    const onSubmitReview = vi.fn().mockResolvedValue({
      feedback_id: "pfb_002",
      review_id: "prvw_validate_01",
      finding_label_id: "pleural_effusion",
      finding_display_name: "Pleural Effusion",
      score: 0.78,
      model_version: "joint15-tbx11k-tb-only",
      artifact_hash: resultData.artifact_hash,
      decision: "correct",
      corrected_finding: "Atelectasis",
      comments: "Basal subsegmental collapse",
      reviewer_id: "demo-doctor",
      review_status: "pending",
      created_at: "2026-12-13T09:16:00Z",
    } satisfies PulmonologyFeedbackData);

    render(
      <ThemeProvider>
        <PulmonologyResultsPanel
          result={{ data: resultData, processingTime: 80 }}
          reviewerSession={DEMO_SESSION}
          onSubmitReview={onSubmitReview}
        />
      </ThemeProvider>
    );

    await user.click(screen.getByTestId("pulmonology-review-reject"));
    await user.click(screen.getByTestId("pulmonology-review-submit"));
    expect(screen.getByTestId("pulmonology-review-error")).toHaveTextContent(
      /reason in comments is required/i
    );
    expect(onSubmitReview).not.toHaveBeenCalled();

    await user.click(screen.getByTestId("pulmonology-review-correct"));
    await user.click(screen.getByTestId("pulmonology-review-submit"));
    expect(screen.getByTestId("pulmonology-review-error")).toHaveTextContent(
      /Select a corrected finding/i
    );
    expect(onSubmitReview).not.toHaveBeenCalled();

    await user.selectOptions(screen.getByTestId("pulmonology-corrected-select"), "Atelectasis");
    await user.type(
      screen.getByTestId("pulmonology-review-comments"),
      "Basal subsegmental collapse"
    );
    await user.click(screen.getByTestId("pulmonology-review-submit"));

    await waitFor(() => {
      expect(screen.getByTestId("pulmonology-review-recorded")).toBeInTheDocument();
    });
    expect(onSubmitReview).toHaveBeenCalledWith({
      review_id: "prvw_validate_01",
      decision: "correct",
      corrected_finding: "Atelectasis",
      comments: "Basal subsegmental collapse",
    });
    expect(screen.getByTestId("pulmonology-review-recorded-correction")).toHaveTextContent(
      "Atelectasis"
    );
  });

  it("preserves draft inputs when submission fails and resets when cleared or replaced by a new X-ray", async () => {
    const user = userEvent.setup();
    const scan1 = makeMockResult("threshold_met", "prvw_scan_1");
    const scan2 = makeMockResult("below_threshold", "prvw_scan_2");

    const onSubmitReview = vi
      .fn()
      .mockRejectedValueOnce(new Error("Clinician authentication is required."));

    const { rerender } = render(
      <ThemeProvider>
        <PulmonologyResultsPanel
          result={{ data: scan1, processingTime: 75 }}
          reviewerSession={null}
          onSubmitReview={onSubmitReview}
        />
      </ThemeProvider>
    );

    await user.click(screen.getByTestId("pulmonology-review-reject"));
    await user.type(screen.getByTestId("pulmonology-review-comments"), "Draft note kept on 401");
    await user.click(screen.getByTestId("pulmonology-review-submit"));

    await waitFor(() => {
      expect(screen.getByTestId("pulmonology-review-error")).toHaveTextContent(
        "Clinician authentication is required."
      );
    });
    expect(screen.getByTestId("pulmonology-review-reject")).toHaveAttribute(
      "aria-pressed",
      "true"
    );
    expect(screen.getByTestId("pulmonology-review-comments")).toHaveValue(
      "Draft note kept on 401"
    );

    // Clearing the result removes the card
    rerender(
      <ThemeProvider>
        <PulmonologyResultsPanel result={null} reviewerSession={DEMO_SESSION} />
      </ThemeProvider>
    );
    expect(screen.queryByTestId("pulmonology-clinician-review")).not.toBeInTheDocument();

    // Replacing with a new X-ray resets the card to a fresh state
    rerender(
      <ThemeProvider>
        <PulmonologyResultsPanel
          result={{ data: scan2, processingTime: 72 }}
          reviewerSession={DEMO_SESSION}
          onSubmitReview={onSubmitReview}
        />
      </ThemeProvider>
    );
    expect(screen.getByTestId("pulmonology-review-target")).toHaveTextContent(/Hernia · 15\.0%/i);
    expect(screen.getByTestId("pulmonology-review-reject")).toHaveAttribute(
      "aria-pressed",
      "false"
    );
    expect(screen.getByTestId("pulmonology-review-comments")).toHaveValue("");
    expect(screen.queryByTestId("pulmonology-review-error")).not.toBeInTheDocument();
  });
});
