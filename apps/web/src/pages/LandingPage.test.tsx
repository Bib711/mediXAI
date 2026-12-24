import { render, screen } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { ThemeProvider } from "../contexts/ThemeContext";
import { LandingPage } from "./LandingPage";

vi.mock("../api/client", () => ({
  getSpecialties: vi.fn(() =>
    Promise.resolve({
      status: "success",
      data: [
        { name: "cardiology", display_name: "Cardiology", status: "active" },
        { name: "neurology", display_name: "Neurology", status: "planned" },
        { name: "pulmonology", display_name: "Pulmonology", status: "planned" },
        { name: "osteology", display_name: "Osteology", status: "not_configured" },
      ],
    })
  ),
  getSpecialtyMetadata: vi.fn(() =>
    Promise.resolve({
      status: "success",
      data: {
        specialty: "cardiology",
        model_version: "1.0.0",
        model_type: "RandomForestClassifier",
        training_date: "2026-12-04T00:00:00Z",
        dataset_name: "Cleveland-Only",
        dataset_source: "https://archive.ics.uci.edu/ml/datasets/heart+disease",
        dataset_size: 303,
        class_distribution: { no_disease: 164, disease: 139 },
        metrics: { accuracy: 0.918, roc_auc: 0.9578 },
        supported_conditions: ["Heart Disease"],
        known_limitations: [],
        xai_method: "shap",
        preprocessing_steps: [],
        artifact_hash: "abc",
        status: "candidate",
      },
    })
  ),
  getCardiologyEcgMetadata: vi.fn(() =>
    Promise.resolve({
      status: "success",
      data: {
        specialty: "cardiology",
        model_key: "cardiology_ecg",
        input_type: "ecg",
        model_version: "1.0.0-resnet1d18-cardio14",
        ordered_labels: ["NORM", "MI", "STTC", "CD", "HYP", "AFIB", "STACH", "SBRAD", "LAFB", "1AVB", "CRBBB", "CLBBB", "LVH", "PVC"],
        labels: [],
        thresholds: {},
        artifact_hash_sha256: "abc123",
        known_limitations: [],
        xai_method: "integrated_gradients",
        release_status: "research_only",
        is_clinically_releasable: false,
        device: "cpu",
        loaded: false,
        available_plots: [],
        disclaimers: [],
        evaluation: {
          test_fold: 10,
          test_records: 2198,
          test_excluded_count: 0,
          test_unique_patients: 1904,
          calibration_method: "platt",
          release_status: "research_only",
          macro_metrics: { auroc: 0.9491, ece: 0.0123 },
          per_label_metrics: {},
        },
      },
    })
  ),
}));

describe("LandingPage", () => {
  it("renders clinical positioning, four specialties, and live cardiology metrics without hardcoded previews", async () => {
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <ThemeProvider>
        <QueryClientProvider client={qc}>
          <MemoryRouter>
            <LandingPage />
          </MemoryRouter>
        </QueryClientProvider>
      </ThemeProvider>
    );

    expect(screen.getByText("Clinical AI that explains every signal.")).toBeInTheDocument();
    expect(await screen.findByText("91.8%")).toBeInTheDocument();
    expect(screen.getByText("0.9578")).toBeInTheDocument();
    expect(await screen.findByText("0.9491")).toBeInTheDocument();
    expect(screen.getByText("Neurology")).toBeInTheDocument();
    expect(screen.getByText("Pulmonology")).toBeInTheDocument();
    expect(screen.getByText("Osteology")).toBeInTheDocument();
    expect(screen.getByTestId("hero-pulmonology-card")).toHaveTextContent("—");
    expect(screen.queryByText(/Pulmonary Fibrosis/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Launch Cardiology/i)).not.toBeInTheDocument();
  });
});
