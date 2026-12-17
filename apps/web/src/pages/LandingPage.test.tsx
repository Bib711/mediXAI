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
}));

describe("LandingPage", () => {
  it("renders clinical positioning, four specialties, and real cardiology metrics", async () => {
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
    expect(screen.getByText("Neurology")).toBeInTheDocument();
    expect(screen.getByText("Pulmonology")).toBeInTheDocument();
    expect(screen.getByText("Osteology")).toBeInTheDocument();
    expect(screen.getByTestId("hero-pulmonology-card")).toHaveTextContent("0.8409");
    expect(screen.getByTestId("hero-pulmonology-card")).toHaveTextContent("0.8699");
    expect(screen.getByTestId("hero-pulmonology-card")).toHaveTextContent("Pulmonary Fibrosis");
    expect(screen.queryByText(/Launch Cardiology/i)).not.toBeInTheDocument();
  });
});
