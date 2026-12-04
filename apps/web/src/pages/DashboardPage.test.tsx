import { render, screen } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { ThemeProvider } from "../contexts/ThemeContext";
import { DashboardPage } from "./DashboardPage";

vi.mock("../api/client", () => ({
  getHealth: vi.fn(() =>
    Promise.resolve({
      service: "medixai-api",
      status: "ok",
      api_version: "v1",
      environment: "test",
    })
  ),
  getSpecialties: vi.fn(() =>
    Promise.resolve({
      status: "success",
      data: [
        { name: "cardiology", status: "active", model_version: "1.0.0", model_type: "RandomForestClassifier" },
        { name: "neurology", status: "planned" },
        { name: "pulmonology", status: "planned" },
        { name: "osteology", status: "not_configured" },
      ],
    })
  ),
  getPatients: vi.fn(() => Promise.resolve({ status: "success", data: [], total: 0 })),
  getAssessments: vi.fn(() => Promise.resolve({ status: "success", data: [], total: 0 })),
  getEvaluationPlotUrl: vi.fn((s: string, p: string) => `/api/v1/specialties/${s}/evaluation/${p}`),
}));

function renderWithProviders(ui: React.ReactNode) {
  const qc = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <ThemeProvider>
      <QueryClientProvider client={qc}>
        <MemoryRouter>{ui}</MemoryRouter>
      </QueryClientProvider>
    </ThemeProvider>
  );
}

describe("DashboardPage", () => {
  it("shows live infrastructure status and honest empty clinical activity without fake data", async () => {
    renderWithProviders(<DashboardPage />);
    expect(await screen.findByText("API connected")).toBeInTheDocument();
    expect(screen.getByText("No clinical activity yet")).toBeInTheDocument();
    expect(screen.getByText("medixai-api")).toBeInTheDocument();
  });
});
