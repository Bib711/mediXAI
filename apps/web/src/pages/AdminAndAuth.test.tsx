import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { ThemeProvider } from "../contexts/ThemeContext";
import { AuthProvider } from "../contexts/AuthContext";
import { AdminPage } from "./AdminPage";
import { DepartmentSetupPage } from "./DepartmentSetupPage";
import { LoginPage } from "./LoginPage";
import { PatientIntakePage } from "./PatientIntakePage";

let mockDemoModeEnabled = true;

const mockCreateAdminAssistant = vi.fn((body: Record<string, unknown>) =>
  Promise.resolve({
    status: "success",
    data: {
      user_id: "asst_new",
      name: body.name,
      email: body.email,
      role: "assistant",
      department: body.department,
      authorized_departments: [body.department],
      department_confirmed: true,
      registration_number: body.registration_number ?? null,
      is_active: true,
    },
  })
);
const mockAssignAssistantDepartment = vi.fn(
  ({ userId, department }: { userId: string; department: string }) =>
    Promise.resolve({
      status: "success",
      data: {
        user_id: userId,
        name: "Maya Intake",
        email: "maya.intake@medixai.local",
        role: "assistant",
        department,
        authorized_departments: [department],
        department_confirmed: true,
        is_active: true,
      },
    })
);
const mockResetAdminUserPassword = vi.fn(() =>
  Promise.resolve({
    status: "success",
    data: {
      user_id: "demo-cardiology",
      role: "doctor",
      password_updated: true,
      sessions_invalidated: true,
      password_changed_at: "2026-12-28T13:50:00Z",
    },
  })
);
const mockCreateIntakePatient = vi.fn((body: Record<string, unknown>) =>
  Promise.resolve({
    status: "success",
    data: {
      patient_id: "pat_intake_1",
      patient_code: body.patient_code ?? "PAT-FICT-01",
      name: body.name,
      department: "pulmonology",
      gender: body.gender ?? null,
      date_of_birth: body.date_of_birth ?? null,
      medical_history: body.medical_history ?? null,
    },
  })
);
const mockExtractDocuments = vi.fn();
const mockSavePatientExtractedReports = vi.fn();
const mockUploadPatientIntakeReport = vi.fn();
const mockDeletePatientReport = vi.fn();
let mockSavedReportsList: Array<Record<string, unknown>> = [];
let mockPatientsList: Array<Record<string, unknown>> = [
  {
    patient_id: "pat_pulm_1",
    patient_code: "PAT-FICT-PULM",
    name: "Fictional Pulm Patient",
    gender: "female",
    department: "pulmonology",
    medical_history: "Initial dry cough intake",
  },
];
const mockUpdateIntakePatient = vi.fn(
  ({ id, body }: { id: string; body: Record<string, unknown> }) =>
    Promise.resolve({
      status: "success",
      data: {
        patient_id: id,
        patient_code: "PAT-FICT-PULM",
        name: body.name ?? "Fictional Pulm Patient",
        department: "pulmonology",
        medical_history: body.medical_history ?? null,
      },
    })
);

const mockVerifyAdminReview = vi.fn(() =>
  Promise.resolve({
    status: "success",
    data: { specialty: "pulmonology", feedback_id: "pfb_1", review_status: "verified" },
  })
);
const mockCreateAdminDoctor = vi.fn((body: Record<string, unknown>) =>
  Promise.resolve({
    status: "success",
    data: {
      user_id: "doc_new",
      name: body.name,
      email: body.email,
      role: "doctor",
      department: body.department,
      authorized_departments: body.authorized_departments ?? [body.department],
      department_confirmed: false,
      registration_number: body.registration_number ?? null,
      is_active: true,
    },
  })
);

let mockSessionProfile: Record<string, unknown> = {
  user_id: "doc-1",
  name: "Dr. Kavya Iyer",
  email: "kavya.iyer@medixai.local",
  role: "doctor",
  department: "cardiology",
  authorized_departments: ["cardiology", "pulmonology"],
  department_confirmed: false,
  is_active: true,
};

const mockConfirmDepartment = vi.fn((body: { department: string }) =>
  Promise.resolve({
    status: "success",
    data: {
      ...mockSessionProfile,
      department: body.department,
      department_confirmed: true,
    },
  })
);

vi.mock("../api/client", () => ({
  REVIEWER_TOKEN_STORAGE_KEY: "medixai.reviewer.token",
  login: vi.fn(),
  confirmDepartment: (body: { department: string }) => mockConfirmDepartment(body),
  getDemoAccounts: vi.fn(),
  getCurrentUserProfile: () =>
    Promise.resolve({ status: "success", data: mockSessionProfile }),
  getAdminReviews: vi.fn(),
  verifyAdminReview: vi.fn(),
  getAdminTrainingData: vi.fn(),
  getAdminPatients: vi.fn(),
  updateAdminPatient: vi.fn(),
  deleteAdminPatient: vi.fn(),
  getAdminDoctors: vi.fn(),
  createAdminDoctor: vi.fn(),
  getSpecialties: vi.fn(),
  getSpecialtyMetadata: vi.fn(),
}));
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
  useAdminDoctors: () => ({
    data: {
      status: "success",
      data: [
        {
          user_id: "demo-cardiology",
          name: "Dr. Maya Rao (Cardiology)",
          email: "cardiology.demo@medixai.local",
          role: "doctor",
          department: "cardiology",
          authorized_departments: ["cardiology"],
          department_confirmed: true,
          registration_number: "DEMO-CARD-001",
          is_active: true,
        },
        {
          user_id: "demo-pulmonology",
          name: "Dr. Aarav Menon (Pulmonology)",
          email: "pulmonology.demo@medixai.local",
          role: "doctor",
          department: "pulmonology",
          authorized_departments: ["pulmonology"],
          department_confirmed: true,
          registration_number: "DEMO-PULM-001",
          is_active: true,
        },
      ],
      enabled_departments: ["cardiology", "pulmonology"],
      total: 2,
    },
    isLoading: false,
    isError: false,
    refetch: vi.fn(),
  }),
  useCreateAdminDoctor: () => ({
    mutateAsync: mockCreateAdminDoctor,
    isPending: false,
    isError: false,
    error: null,
  }),
  useAdminAssistants: () => ({
    data: {
      status: "success",
      data: [
        {
          user_id: "asst-1",
          name: "Maya Intake",
          email: "maya.intake@medixai.local",
          role: "assistant",
          department: "pulmonology",
          authorized_departments: ["pulmonology"],
          department_confirmed: true,
          registration_number: "AST-PULM-01",
          is_active: true,
        },
      ],
      enabled_departments: ["cardiology", "pulmonology"],
      total: 1,
    },
    isLoading: false,
    isError: false,
    refetch: vi.fn(),
  }),
  useCreateAdminAssistant: () => ({
    mutateAsync: mockCreateAdminAssistant,
    isPending: false,
    isError: false,
    error: null,
  }),
  useAssignAssistantDepartment: () => ({
    mutateAsync: mockAssignAssistantDepartment,
    isPending: false,
    isError: false,
    error: null,
  }),
  useResetAdminUserPassword: () => ({
    mutateAsync: mockResetAdminUserPassword,
    isPending: false,
    isError: false,
    error: null,
  }),
  usePatients: () => ({
    data: {
      patients: mockPatientsList,
      total: mockPatientsList.length,
    },
    isLoading: false,
    isError: false,
    refetch: vi.fn(),
  }),
  useDocumentProfile: (dept: string) => ({
    data:
      dept === "cardiology"
        ? {
            specialty: "cardiology",
            version: "1.0.0",
            supported_mime_types: ["application/pdf", "image/jpeg", "image/png"],
            supported_categories: [
              { category_id: "lipid_profile", label: "Lipid Profile", description: "Lipids" },
            ],
            extractable_fields: [],
          }
        : undefined,
  }),
  useSpecialtySchema: () => ({
    data: {
      title: "CardiologyInput",
      type: "object",
      required: ["chol"],
      properties: {
        chol: { title: "Total Cholesterol", type: "number", minimum: 50, maximum: 700 },
      },
    },
  }),
  useExtractDocuments: () => ({
    mutateAsync: mockExtractDocuments,
    reset: vi.fn(),
    isPending: false,
    isError: false,
    error: null,
  }),
  usePatientReports: () => ({
    data: { status: "success", data: mockSavedReportsList, total: mockSavedReportsList.length },
    isLoading: false,
  }),
  useSavePatientExtractedReports: () => ({
    mutateAsync: mockSavePatientExtractedReports,
    isPending: false,
  }),
  useUploadPatientIntakeReport: () => ({
    mutateAsync: mockUploadPatientIntakeReport,
    isPending: false,
  }),
  useDeletePatientReport: () => ({
    mutate: mockDeletePatientReport,
    isPending: false,
  }),
  useCreatePatient: () => ({
    mutateAsync: mockCreateIntakePatient,
    isPending: false,
    isError: false,
    error: null,
  }),
  useUpdatePatient: () => ({
    mutateAsync: mockUpdateIntakePatient,
    isPending: false,
    isError: false,
    error: null,
  }),
  useDemoAccounts: () => ({
    data: mockDemoModeEnabled
      ? {
          demo_mode: true,
          accounts: [
            {
              label: "Cardiology Doctor Demo",
              role: "doctor",
              department: "cardiology",
              department_label: "Cardiology",
              email: "cardiology.demo@medixai.local",
              password: "cardio123",
              description: "Accesses Cardiology only.",
            },
            {
              label: "Pulmonology Doctor Demo",
              role: "doctor",
              department: "pulmonology",
              department_label: "Pulmonology",
              email: "pulmonology.demo@medixai.local",
              password: "pulm123",
              description: "Accesses Pulmonology only.",
            },
            {
              label: "Platform Administrator Demo",
              role: "admin",
              department: null,
              department_label: "Governance & Administration",
              email: "admin@medixai.local",
              password: "admin123",
              description: "Admin governance.",
            },
          ],
        }
      : { demo_mode: false, accounts: [] },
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

function wrap(ui: React.ReactNode, initialEntries?: string[]) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return (
    <ThemeProvider>
      <QueryClientProvider client={qc}>
        <AuthProvider>
          <MemoryRouter initialEntries={initialEntries}>{ui}</MemoryRouter>
        </AuthProvider>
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
  }, 15_000);

  it("manages doctor and department assistant creation and reassignment in AdminPage", async () => {
    const user = userEvent.setup();
    render(wrap(<AdminPage />));

    // Doctors tab: list existing doctors & submit Add Doctor form
    await user.click(screen.getByRole("button", { name: /Doctors \(2\)/i }));
    expect(screen.getByText("Dr. Maya Rao (Cardiology)")).toBeInTheDocument();
    expect(screen.getByText("Dr. Aarav Menon (Pulmonology)")).toBeInTheDocument();

    // Change Password button opens modal for a registered doctor
    await user.click(
      screen.getByRole("button", { name: /Change password for Dr\. Maya Rao \(Cardiology\)/i })
    );
    expect(screen.getByTestId("reset-password-modal")).toBeInTheDocument();
    await user.type(screen.getByLabelText("New Password"), "copper lantern river birch");
    await user.type(screen.getByLabelText("Confirm New Password"), "copper lantern river birch");
    await user.click(screen.getByRole("button", { name: /^Save Changes$/i }));
    await user.click(screen.getByRole("button", { name: /Confirm & Save Changes/i }));
    expect(mockResetAdminUserPassword).toHaveBeenCalledWith({
      userId: "demo-cardiology",
      body: {
        new_password: "copper lantern river birch",
        confirm_password: "copper lantern river birch",
      },
    });
    expect(
      await screen.findByText(/Password updated for Dr\. Maya Rao \(Cardiology\)/i)
    ).toBeInTheDocument();

    await user.type(screen.getByLabelText(/Full Name/i), "Dr. Kavya Iyer");
    await user.type(screen.getByLabelText(/Email Address/i), "kavya.iyer@medixai.local");
    await user.selectOptions(screen.getByLabelText(/Assigned Department/i), "pulmonology");
    await user.type(screen.getByLabelText(/Registration Number/i), "MCI-88412");

    const docPwd = screen.getByLabelText(/Initial Password/i) as HTMLInputElement;
    const docConfirm = screen.getByLabelText(/Confirm Password/i) as HTMLInputElement;
    expect(docPwd.type).toBe("password");
    expect(docConfirm.type).toBe("password");

    await user.type(docPwd, "doctorpass123");
    await user.type(docConfirm, "wrongpass999");

    // Toggle visibility using Show/Hide password buttons without clearing values
    const docToggles = screen.getAllByRole("button", { name: "Show password" });
    await user.click(docToggles[0]);
    expect(docPwd.type).toBe("text");
    expect(docPwd.value).toBe("doctorpass123");
    expect(screen.getByRole("button", { name: "Hide password" })).toBeInTheDocument();

    // Verify mismatch validation blocks creation before matching confirmation
    await user.click(screen.getByRole("button", { name: /Add Doctor Account/i }));
    expect(screen.getByText("Passwords do not match.")).toBeInTheDocument();
    expect(mockCreateAdminDoctor).not.toHaveBeenCalled();

    await user.clear(docConfirm);
    await user.type(docConfirm, "doctorpass123");
    await user.click(screen.getByRole("button", { name: /Add Doctor Account/i }));

    expect(mockCreateAdminDoctor).toHaveBeenCalledWith({
      name: "Dr. Kavya Iyer",
      email: "kavya.iyer@medixai.local",
      password: "doctorpass123",
      department: "pulmonology",
      authorized_departments: ["pulmonology"],
      registration_number: "MCI-88412",
    });

    // Assistants tab: list existing assistants, create a new assistant, and reassign department
    await user.click(screen.getByRole("button", { name: /Assistants \(1\)/i }));
    expect(screen.getByText("Maya Intake")).toBeInTheDocument();

    await user.type(screen.getByLabelText(/Full Name/i), "Arjun Intake");
    await user.type(screen.getByLabelText(/Email Address/i), "arjun.intake@medixai.local");
    await user.selectOptions(screen.getByLabelText(/Assigned Department/i), "cardiology");
    await user.type(screen.getByLabelText(/Staff \/ ID Number/i), "AST-CARD-09");
    const asstPwd = screen.getByLabelText(/Initial Password/i) as HTMLInputElement;
    const asstConfirm = screen.getByLabelText(/Confirm Password/i) as HTMLInputElement;
    await user.type(asstPwd, "assistant123");
    await user.type(asstConfirm, "assistant123");
    const asstToggles = screen.getAllByRole("button", { name: "Show password" });
    await user.click(asstToggles[1]);
    expect(asstConfirm.type).toBe("text");
    expect(asstConfirm.value).toBe("assistant123");
    await user.click(screen.getByRole("button", { name: /Add Assistant Account/i }));

    expect(mockCreateAdminAssistant).toHaveBeenCalledWith({
      name: "Arjun Intake",
      email: "arjun.intake@medixai.local",
      password: "assistant123",
      department: "cardiology",
      registration_number: "AST-CARD-09",
    });

    await user.selectOptions(
      screen.getByLabelText(/Department assignment for Maya Intake/i),
      "cardiology"
    );
    await user.click(screen.getByRole("button", { name: /Reassign Department/i }));
    expect(mockAssignAssistantDepartment).toHaveBeenCalledWith({
      userId: "asst-1",
      department: "cardiology",
    });

    // Change Password button also appears on assistant rows
    expect(
      screen.getByRole("button", { name: /Change password for Maya Intake/i })
    ).toBeInTheDocument();
  }, 15_000);

  it("removes public doctor signup from login and shows per-department demo accounts only in demo mode", async () => {
    mockDemoModeEnabled = true;
    const user = userEvent.setup();
    render(wrap(<LoginPage />));

    expect(screen.getByText("Doctor Portal Sign In")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Create Account/i })).not.toBeInTheDocument();
    expect(screen.queryByText(/Register & Sign In/i)).not.toBeInTheDocument();

    expect(screen.getByText("Cardiology Doctor Demo")).toBeInTheDocument();
    expect(screen.getByText("Pulmonology Doctor Demo")).toBeInTheDocument();
    expect(screen.getByText("Platform Administrator Demo")).toBeInTheDocument();

    const useButtons = screen.getAllByRole("button", { name: /Use Account/i });
    await user.click(useButtons[1]); // Pulmonology Demo
    expect((screen.getByLabelText(/Email Address/i) as HTMLInputElement).value).toBe(
      "pulmonology.demo@medixai.local"
    );

    const loginPwd = screen.getByLabelText(/^Password$/i) as HTMLInputElement;
    expect(loginPwd.type).toBe("password");
    expect(loginPwd.value).toBe("pulm123");
    const showBtn = screen.getByRole("button", { name: "Show password" });
    expect(showBtn.getAttribute("type")).toBe("button");
    showBtn.focus();
    await user.keyboard("{Enter}");
    expect(loginPwd.type).toBe("text");
    expect(loginPwd.value).toBe("pulm123");
    const hideBtn = screen.getByRole("button", { name: "Hide password" });
    expect(document.activeElement).toBe(hideBtn);
    await user.keyboard(" ");
    expect(loginPwd.type).toBe("password");

    mockDemoModeEnabled = false;
  });

  it("renders department confirmation setup for newly provisioned doctors cleanly", async () => {
    const user = userEvent.setup();
    mockSessionProfile = {
      user_id: "doc-1",
      name: "Dr. Kavya Iyer",
      email: "kavya.iyer@medixai.local",
      role: "doctor",
      department: "cardiology",
      authorized_departments: ["cardiology", "pulmonology"],
      department_confirmed: false,
      is_active: true,
    };
    window.sessionStorage.setItem("medixai.reviewer.token", "demo-token-doc-1");
    window.sessionStorage.setItem(
      "medixai.reviewer.user",
      JSON.stringify(mockSessionProfile)
    );
    render(wrap(<DepartmentSetupPage />));
    expect(
      await screen.findByText("Select Your Active Clinical Department")
    ).toBeInTheDocument();
    expect(screen.getByLabelText(/Cardiology/i)).toBeChecked();
    expect(screen.getByLabelText(/Pulmonology/i)).not.toBeChecked();

    await user.click(screen.getByLabelText(/Pulmonology/i));
    await user.click(screen.getByRole("button", { name: /Confirm & Open Pulmonology Workspace/i }));
    expect(mockConfirmDepartment).toHaveBeenCalledWith({ department: "pulmonology" });
    window.sessionStorage.clear();
  });

  it("preselects single authorized department during first sign-in setup", async () => {
    mockSessionProfile = {
      user_id: "doc-2",
      name: "Dr. Rohan Mehta",
      email: "rohan@medixai.local",
      role: "doctor",
      department: "pulmonology",
      authorized_departments: ["pulmonology"],
      department_confirmed: false,
      is_active: true,
    };
    window.sessionStorage.setItem("medixai.reviewer.token", "demo-token-doc-2");
    window.sessionStorage.setItem(
      "medixai.reviewer.user",
      JSON.stringify(mockSessionProfile)
    );
    render(wrap(<DepartmentSetupPage />));
    expect(await screen.findByText("Confirm Your Assigned Department")).toBeInTheDocument();
    expect(screen.getByLabelText(/Pulmonology/i)).toBeChecked();
    window.sessionStorage.clear();
  });

  it("renders department Patient Intake workspace without assessment controls and saves/updates records", async () => {
    const user = userEvent.setup();
    mockSessionProfile = {
      user_id: "asst-1",
      name: "Maya Intake",
      email: "maya.intake@medixai.local",
      role: "assistant",
      department: "pulmonology",
      authorized_departments: ["pulmonology"],
      department_confirmed: true,
      is_active: true,
    };
    window.sessionStorage.setItem("medixai.reviewer.token", "demo-token-asst-1");
    window.sessionStorage.setItem(
      "medixai.reviewer.user",
      JSON.stringify(mockSessionProfile)
    );

    render(
      wrap(
        <Routes>
          <Route path="/intake/:specialty" element={<PatientIntakePage />} />
        </Routes>,
        ["/intake/pulmonology"]
      )
    );
    expect(await screen.findByText("Pulmonology Patient Intake")).toBeInTheDocument();
    expect(screen.queryByText(/Run AI Assessment/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Analyze Chest X-Ray/i)).not.toBeInTheDocument();
    expect(screen.getByText("Fictional Pulm Patient")).toBeInTheDocument();

    await user.type(screen.getByLabelText(/Patient Name \/ Alias \*/i), "Fictional New Patient");
    await user.type(screen.getByLabelText(/Intake Notes \/ Brief Medical History/i), "Shortness of breath triage");
    await user.click(screen.getByRole("button", { name: /Save Patient Intake Record/i }));
    expect(mockCreateIntakePatient).toHaveBeenCalledWith(
      expect.objectContaining({
        name: "Fictional New Patient",
        medical_history: "Shortness of breath triage",
      })
    );

    await user.click(screen.getByRole("button", { name: /Update intake Fictional Pulm Patient/i }));
    const notesInput = screen.getByLabelText(/Intake Notes \/ Medical History/i, {
      selector: "#edit-history-pat_pulm_1",
    });
    await user.clear(notesInput);
    await user.type(notesInput, "Updated cough duration: 4 weeks");
    await user.click(screen.getByRole("button", { name: /Save Intake Changes/i }));
    expect(mockUpdateIntakePatient).toHaveBeenCalledWith({
      id: "pat_pulm_1",
      body: expect.objectContaining({
        medical_history: "Updated cough duration: 4 weeks",
      }),
    });

    // Pulmonology assistant intake CXR upload does not run assessment
    mockUploadPatientIntakeReport.mockResolvedValueOnce({
      status: "success",
      data: {
        reports: [
          {
            report_id: "rep_cxr_1",
            patient_id: "pat_intake_1",
            department: "pulmonology",
            report_kind: "chest_xray",
            filename: "sample_cxr.png",
            mime_type: "image/png",
            size_bytes: 2048,
            page_count: 1,
            has_file: true,
          },
        ],
        batch: null,
      },
    });
    const pulmInput = screen.getByTestId("pulmonology-file-input") as HTMLInputElement;
    const validPng = new File(["pngbytes"], "sample_cxr.png", { type: "image/png" });
    await user.upload(pulmInput, validPng);
    await user.click(screen.getByRole("button", { name: /Save Chest X-Ray to Intake/i }));
    expect(mockUploadPatientIntakeReport).toHaveBeenCalledWith(
      expect.objectContaining({
        patientId: "pat_intake_1",
        file: validPng,
      })
    );
    window.sessionStorage.clear();
  });

  it("lets Cardiology assistants upload reports, review extracted fields, and save them to intake", async () => {
    const user = userEvent.setup();
    mockPatientsList = [
      {
        patient_id: "pat_cardio_1",
        patient_code: "PAT-FICT-CARD",
        name: "Fictional Cardio Patient",
        gender: "male",
        department: "cardiology",
        medical_history: "Routine lipid screening",
      },
    ];
    mockSessionProfile = {
      user_id: "asst-2",
      name: "Arjun Intake",
      email: "arjun.intake@medixai.local",
      role: "assistant",
      department: "cardiology",
      authorized_departments: ["cardiology"],
      department_confirmed: true,
      is_active: true,
    };
    window.sessionStorage.setItem("medixai.reviewer.token", "demo-token-asst-2");
    window.sessionStorage.setItem(
      "medixai.reviewer.user",
      JSON.stringify(mockSessionProfile)
    );

    mockExtractDocuments.mockResolvedValueOnce({
      status: "success",
      data: {
        batch_id: "batch-1",
        specialty: "cardiology",
        document_count: 1,
        documents: [
          {
            document_id: "doc-1",
            filename: "lipid_panel.pdf",
            mime_type: "application/pdf",
            size_bytes: 1200,
            page_count: 1,
            status: "processed",
            document_category: "lipid_profile",
            category_label: "Lipid Profile",
            classification_confidence: 0.94,
            is_relevant_to_specialty: true,
            extraction_method: "digital_text",
            warnings: [],
            extracted_fields: [
              {
                field_id: "doc-1:chol:1",
                field_name: "chol",
                display_name: "Total Cholesterol",
                raw_text: "Total Cholesterol: 245 mg/dL",
                extracted_value: 245,
                original_unit: "mg/dL",
                normalized_value: 245,
                normalized_unit: "mg/dl",
                source_document_id: "doc-1",
                source_filename: "lipid_panel.pdf",
                page: 1,
                extraction_method: "digital_text",
                confidence: 0.95,
                validation_status: "valid",
              },
            ],
            additional_findings: [],
          },
        ],
        extracted_fields: [],
        additional_findings: [],
        conflicts: [],
        suggested_values: { chol: 245 },
        warnings: [],
      },
    });
    mockSavePatientExtractedReports.mockResolvedValueOnce({
      status: "success",
      data: [{ report_id: "rep-1" }],
      total: 1,
    });

    render(
      wrap(
        <Routes>
          <Route path="/intake/:specialty" element={<PatientIntakePage />} />
        </Routes>,
        ["/intake/cardiology"]
      )
    );

    expect(await screen.findByText("Cardiology Patient Intake")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Select for reports Fictional Cardio Patient/i }));

    const fileInput = screen.getByTestId("report-file-input") as HTMLInputElement;
    const pdfFile = new File(["%PDF-1.4 lipid"], "lipid_panel.pdf", { type: "application/pdf" });
    await user.upload(fileInput, pdfFile);
    await user.click(screen.getByRole("button", { name: /Extract Parameters/i }));

    expect(await screen.findByText("Total Cholesterol")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Confirm Safe Fields/i }));
    await user.click(screen.getByRole("button", { name: /Save Reports & Fields to Intake/i }));

    expect(mockSavePatientExtractedReports).toHaveBeenCalledWith({
      patientId: "pat_cardio_1",
      body: expect.objectContaining({
        specialty: "cardiology",
        confirmed_fields: { chol: 245 },
      }),
    });
    window.sessionStorage.clear();
  });
});
