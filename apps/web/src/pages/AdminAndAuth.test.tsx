import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { ThemeProvider } from "../contexts/ThemeContext";
import { AdminPage } from "./AdminPage";
import { LoginPage } from "./LoginPage";

const mockVerifyAdminReview = vi.fn(() =>
  Promise.resolve({
    status: "success",
    data: { specialty: "pulmonology", feedback_id: "pfb_1", review_status: "verified" },
  })
);
const mockUpdateAdminPatient = vi.fn(() => Promise.resolve({ status: "success", data: {} }));
const mockDeleteAdminPatient = vi.fn(() =>
  Promise.resolve({
    status: "success",
    data: { patient_id: "pat_1", deleted_assessments: 1, deleted_feedback: 0 },
  })
);

vi.mock("../hooks/useApi", () => ({
  useAdminReviews: () => ({
    data: {
      status: "success",
      data: [
        {
          specialty: "pulmonology",
          feedback_id: "pfb_1",
          source_ref: "prvw_abc",
          decision: "correct",
          predicted_label: "Consolidation",
          predicted_score: 72.4,
          corrected_label: "Tuberculosis",
          comments: "Apical lesion corroborated clinically.",
          review_status: "pending",
          doctor_ref: "demo-doctor",
          model_version: "joint15-tbx11k-tb-only",
          clinical_snapshot: { finding_label_id: "consolidation" },
          created_at: "2026-12-14T10:00:00Z",
        },
      ],
      total: 1,
    },
    isLoading: false,
    isError: false,
    refetch: vi.fn(),
  }),
  useAdminTrainingData: () => ({
    data: {
      items: [
        {
          data_id: "ptd_1",
          specialty: "cardiology",
          feedback_id: "cfb_1",
          data_type: "clinical",
          target_label: "Heart Disease Detected",
          original_prediction: "Heart Disease Detected",
          predicted_score: 92.5,
          decision: "accept",
          comments: "Confirmed by angiography.",
          model_version: "1.0.0",
          clinical_snapshot: { Age: 61 },
          added_at: "2026-12-14T10:05:00Z",
        },
      ],
      summary: { total: 1, cardiology_count: 1, pulmonology_count: 0 },
    },
    isLoading: false,
  }),
  useVerifyAdminReview: () => ({
    mutate: mockVerifyAdminReview,
    isPending: false,
  }),
  useAdminPatients: () => ({
    data: {
      status: "success",
      data: [
        {
          patient_id: "pat_1",
          patient_code: "PAT-001",
          name: "Rajesh Kumar",
          gender: "male",
          date_of_birth: "1965-03-18T00:00:00",
          phone: "555-0144",
          address: "Ward 2",
          medical_history: "Routine cardiac checkup",
        },
      ],
      total: 1,
    },
    isLoading: false,
    isError: false,
    refetch: vi.fn(),
  }),
  useUpdateAdminPatient: () => ({
    mutateAsync: mockUpdateAdminPatient,
    isPending: false,
    isError: false,
    error: null,
  }),
  useDeleteAdminPatient: () => ({
    mutateAsync: mockDeleteAdminPatient,
    isPending: false,
    isError: false,
    error: null,
  }),
  useSpecialties: () => ({
    data: [
      { name: "cardiology", status: "active" },
      { name: "pulmonology", status: "active" },
    ],
  }),
  useSpecialtyMetadata: (name: string) => ({
    data:
      name === "cardiology"
        ? {
            specialty: "cardiology",
            model_version: "1.0.0",
            model_type: "RandomForestClassifier",
            training_date: "2026-12-01",
            dataset_name: "UCI Cleveland",
            dataset_source: "UCI",
            dataset_size: 303,
            class_distribution: {},
            metrics: { accuracy: 0.918 },
            supported_conditions: ["Coronary Artery Disease"],
            known_limitations: ["Research dataset only."],
            xai_method: "shap",
            preprocessing_steps: [],
            artifact_hash: "hash1",
            status: "deployed",
          }
        : {
            specialty: "pulmonology",
            model_version: "joint15-tbx11k",
            model_type: "DenseNet121",
            training_date: "2026-12-14",
            dataset_name: "TBX11K + NIH",
            dataset_source: "Public",
            dataset_size: 112000,
            class_distribution: {},
            metrics: { macro_auroc: 0.84 },
            supported_conditions: ["Tuberculosis", "Pneumonia"],
            known_limitations: ["Research demo thresholds apply."],
            xai_method: "gradcam_lime",
            preprocessing_steps: [],
            artifact_hash: "hash2",
            status: "draft",
          },
  }),
}));

function wrap(ui: React.ReactNode) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return (
    <ThemeProvider>
      <QueryClientProvider client={qc}>
        <MemoryRouter>{ui}</MemoryRouter>
      </QueryClientProvider>
    </ThemeProvider>
  );
}

describe("Admin Governance & Login Pages", () => {
  it("renders de-identified reviews, training queue, and model conditions without patient PII", async () => {
    const user = userEvent.setup();
    render(wrap(<AdminPage />));

    expect(
      screen.getByText(/Patient Privacy Protection Active — Zero Patient PII Exposed/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/Apical lesion corroborated clinically/i)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Approve for Training/i }));
    expect(mockVerifyAdminReview).toHaveBeenCalledWith({
      specialty: "pulmonology",
      feedbackId: "pfb_1",
      reviewStatus: "verified",
    });

    await user.click(screen.getByRole("button", { name: /Future Training Queue/i }));
    expect(screen.getByText(/Confirmed by angiography/i)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Model Conditions & Evidence/i }));
    expect(screen.getByText("Coronary Artery Disease")).toBeInTheDocument();
    expect(screen.getByText("Tuberculosis")).toBeInTheDocument();

    // Patient Directory tab: edit & cascade-delete actions
    await user.click(screen.getByRole("button", { name: /Patient Directory/i }));
    expect(screen.getByText("Rajesh Kumar")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Edit patient Rajesh Kumar/i }));
    const nameInput = screen.getByLabelText(/Full Name \*/i);
    await user.clear(nameInput);
    await user.type(nameInput, "Rajesh K Updated");
    await user.click(screen.getByRole("button", { name: /Save Changes/i }));
    expect(mockUpdateAdminPatient).toHaveBeenCalledWith({
      patientId: "pat_1",
      body: expect.objectContaining({ name: "Rajesh K Updated" }),
    });

    await user.click(screen.getByRole("button", { name: /Delete patient Rajesh Kumar/i }));
    await user.click(screen.getByRole("button", { name: /Confirm Delete/i }));
    expect(mockDeleteAdminPatient).toHaveBeenCalledWith("pat_1");
  });

  it("renders Doctor Portal & Admin credentials login controls cleanly", async () => {
    const user = userEvent.setup();
    render(wrap(<LoginPage />));

    expect(screen.getByText("Doctor Portal Sign In")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Admin Governance/i }));
    expect(screen.getByText("Admin Portal Sign In")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Fill Admin Demo/i }));
    expect((screen.getByLabelText(/Email Address/i) as HTMLInputElement).value).toBe(
      "admin@medixai.local"
    );
  });
});
