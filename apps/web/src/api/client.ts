/**
 * MediXAI API client — Axios-based with request IDs and error normalization.
 *
 * All requests carry X-Request-ID for end-to-end backend traceability.
 */
import axios, { type AxiosInstance, type AxiosError } from "axios";
import type {
  ApiResponse,
  ApiListResponse,
  HealthResponse,
  LoginRequest,
  LoginResponseData,
  RegisterRequest,
  Patient,
  PatientCreate,
  PatientUpdate,
  SpecialtyInfo,
  SpecialtySchema,
  ModelMetadata,
  AssessmentCreateRequest,
  SpecialtyDocumentProfile,
  DocumentExtractionBatch,
  PredictionResponseData,
  PulmonologyPredictionData,
  AssessmentListItem,
  AssessmentDetail,
  FeedbackRequest,
  FeedbackData,
  ReportData,
  AdminReviewItem,
  AdminTrainingQueueData,
} from "./types";

export const BASE_URL =
  import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000/api/v1";

let requestCounter = 0;

function generateRequestId(): string {
  requestCounter += 1;
  const ts = Date.now().toString(36);
  const rnd = Math.random().toString(36).slice(2, 8);
  return `web-${ts}-${rnd}-${requestCounter}`;
}

const api: AxiosInstance = axios.create({
  baseURL: BASE_URL,
  timeout: 30_000,
  headers: { "Content-Type": "application/json" },
});

api.interceptors.request.use((config) => {
  config.headers["X-Request-ID"] = generateRequestId();
  return config;
});

api.interceptors.response.use(
  (response) => response,
  (error: AxiosError) => {
    if (error.code === "ECONNABORTED") {
      return Promise.reject(new Error("Request timed out after 30 seconds. Please try again."));
    }
    const data = error.response?.data as Record<string, unknown> | undefined;
    const errObj = data?.error as Record<string, unknown> | undefined;
    const message =
      (errObj?.message as string) ??
      (typeof data?.detail === "string" ? data.detail : undefined) ??
      error.message ??
      "An unexpected error occurred";
    return Promise.reject(new Error(String(message)));
  }
);

export const REVIEWER_TOKEN_STORAGE_KEY = "medixai.reviewer.token";

api.interceptors.request.use((config) => {
  try {
    if (typeof window !== "undefined") {
      const token = window.sessionStorage.getItem(REVIEWER_TOKEN_STORAGE_KEY);
      if (token && config.headers) {
        const hasAuth =
          typeof config.headers.get === "function"
            ? Boolean(config.headers.get("Authorization"))
            : Boolean((config.headers as Record<string, unknown>).Authorization);
        if (!hasAuth) {
          if (typeof config.headers.set === "function") {
            config.headers.set("Authorization", `Bearer ${token}`);
          } else {
            (config.headers as Record<string, string>).Authorization = `Bearer ${token}`;
          }
        }
      }
    }
  } catch {
    // Ignore storage access errors in restricted environments
  }
  return config;
});

// ── Health ──────────────────────────────────────────
export async function getHealth(): Promise<HealthResponse> {
  const { data } = await api.get<HealthResponse>("/health");
  return data;
}

// ── Auth ────────────────────────────────────────────
export async function login(
  body: LoginRequest
): Promise<ApiResponse<LoginResponseData>> {
  const { data } = await api.post<ApiResponse<LoginResponseData>>("/auth/login", body);
  return data;
}

export async function register(
  body: RegisterRequest
): Promise<ApiResponse<{ user_id: string }>> {
  const { data } = await api.post<ApiResponse<{ user_id: string }>>("/auth/register", body);
  return data;
}

export async function getCurrentUserProfile(): Promise<
  ApiResponse<{
    user_id: string;
    name: string;
    email: string;
    role: string;
    department?: string;
    is_active: boolean;
  }>
> {
  const { data } = await api.get("/auth/me");
  return data;
}
export async function createPatient(body: PatientCreate): Promise<ApiResponse<Patient>> {
  const { data } = await api.post<ApiResponse<Patient>>("/patients", body);
  return data;
}

export async function getPatients(params?: {
  search?: string;
  limit?: number;
  offset?: number;
}): Promise<ApiListResponse<Patient> & { total: number }> {
  const { data } = await api.get<ApiListResponse<Patient> & { total: number }>("/patients", {
    params,
  });
  return data;
}

export async function getPatient(id: string): Promise<ApiResponse<Patient>> {
  const { data } = await api.get<ApiResponse<Patient>>(`/patients/${id}`);
  return data;
}

export async function updatePatient(
  id: string,
  body: PatientUpdate
): Promise<ApiResponse<Patient>> {
  const { data } = await api.put<ApiResponse<Patient>>(`/patients/${id}`, body);
  return data;
}

// ── Specialties ─────────────────────────────────────
export async function getSpecialties(): Promise<ApiResponse<SpecialtyInfo[]>> {
  const { data } = await api.get<ApiResponse<SpecialtyInfo[]>>("/specialties");
  return data;
}

export async function getSpecialtySchema(
  name: string
): Promise<ApiResponse<SpecialtySchema>> {
  const { data } = await api.get<ApiResponse<SpecialtySchema>>(
    `/specialties/${name}/schema`
  );
  return data;
}

export async function getSpecialtyMetadata(
  name: string
): Promise<ApiResponse<ModelMetadata>> {
  const { data } = await api.get<ApiResponse<ModelMetadata>>(
    `/specialties/${name}/metadata`
  );
  return data;
}

export function getEvaluationPlotUrl(
  specialty: string,
  plotName:
    | "confusion_matrix"
    | "roc_curve"
    | "pr_curve"
    | "calibration_curve"
    | "per_class_metrics"
    | "shap_summary"
    | "shap_bar"
): string {
  return `${BASE_URL}/specialties/${encodeURIComponent(specialty)}/evaluation/${plotName}`;
}

// ── Predictions / Assessments ───────────────────────
export async function createPrediction(
  specialty: string,
  body: AssessmentCreateRequest
): Promise<ApiResponse<PredictionResponseData>> {
  const { data } = await api.post<ApiResponse<PredictionResponseData>>(
    `/specialties/${specialty}/predict`,
    body
  );
  return data;
}

export async function getAssessments(params?: {
  specialty?: string;
  patient_id?: string;
  limit?: number;
  offset?: number;
}): Promise<ApiListResponse<AssessmentListItem> & { total: number }> {
  const { data } = await api.get<
    ApiListResponse<AssessmentListItem> & { total: number }
  >("/assessments", { params });
  return data;
}

export async function getAssessment(
  id: string
): Promise<ApiResponse<AssessmentDetail>> {
  const { data } = await api.get<ApiResponse<AssessmentDetail>>(`/assessments/${id}`);
  return data;
}

// ── Feedback ────────────────────────────────────────
export async function submitFeedback(
  assessmentId: string,
  body: FeedbackRequest
): Promise<ApiResponse<FeedbackData>> {
  const { data } = await api.post<ApiResponse<FeedbackData>>(
    `/assessments/${assessmentId}/feedback`,
    body
  );
  return data;
}

export async function getFeedback(
  assessmentId: string
): Promise<ApiResponse<FeedbackData>> {
  const { data } = await api.get<ApiResponse<FeedbackData>>(
    `/assessments/${assessmentId}/feedback`
  );
  return data;
}

// ── Reports ─────────────────────────────────────────
export async function generateReport(
  assessmentId: string
): Promise<ApiResponse<ReportData>> {
  const { data } = await api.post<ApiResponse<ReportData>>(
    `/assessments/${assessmentId}/report`
  );
  return data;
}

// ── Document Intelligence ─────────────────────────────────────────
export async function getDocumentProfile(
  specialty: string
): Promise<ApiResponse<SpecialtyDocumentProfile>> {
  const { data } = await api.get<ApiResponse<SpecialtyDocumentProfile>>(
    `/specialties/${specialty}/documents/profile`
  );
  return data;
}

export async function extractSpecialtyDocuments(
  specialty: string,
  files: File[]
): Promise<ApiResponse<DocumentExtractionBatch>> {
  const formData = new FormData();
  for (const file of files) {
    formData.append("files", file);
  }
  const { data } = await api.post<ApiResponse<DocumentExtractionBatch>>(
    `/specialties/${specialty}/documents/extract`,
    formData,
    {
      headers: { "Content-Type": undefined },
      timeout: 90_000,
    }
  );
  return data;
}

export async function predictPulmonologyImage(
  file: File,
  patientId?: string
): Promise<ApiResponse<PulmonologyPredictionData>> {
  const formData = new FormData();
  formData.append("file", file);
  const { data } = await api.post<ApiResponse<PulmonologyPredictionData>>(
    "/specialties/pulmonology/predict-image",
    formData,
    {
      params: {
        explain: true,
        ...(patientId ? { patient_id: patientId } : {}),
      },
      headers: { "Content-Type": undefined },
      timeout: 60_000,
    }
  );
  return data;
}

// ── Admin Governance (Requires Admin Role Bearer Token) ────────
export async function getAdminReviews(params?: {
  specialty?: string;
  review_status?: string;
}): Promise<ApiListResponse<AdminReviewItem> & { total: number }> {
  const { data } = await api.get<ApiListResponse<AdminReviewItem> & { total: number }>(
    "/admin/reviews",
    { params }
  );
  return data;
}

export async function verifyAdminReview(
  specialty: string,
  feedbackId: string,
  reviewStatus: "verified" | "rejected"
): Promise<
  ApiResponse<{ specialty: string; feedback_id: string; review_status: string }>
> {
  const { data } = await api.post(
    `/admin/reviews/${encodeURIComponent(specialty)}/${encodeURIComponent(feedbackId)}/verify`,
    { review_status: reviewStatus }
  );
  return data;
}

export async function getAdminTrainingData(): Promise<
  ApiResponse<AdminTrainingQueueData>
> {
  const { data } = await api.get<ApiResponse<AdminTrainingQueueData>>(
    "/admin/training-data"
  );
  return data;
}

export async function getAdminPatients(params?: {
  search?: string;
  limit?: number;
  offset?: number;
}): Promise<ApiListResponse<Patient> & { total: number }> {
  const { data } = await api.get<ApiListResponse<Patient> & { total: number }>(
    "/admin/patients",
    { params }
  );
  return data;
}

export async function updateAdminPatient(
  patientId: string,
  body: PatientUpdate
): Promise<ApiResponse<Patient>> {
  const { data } = await api.put<ApiResponse<Patient>>(
    `/admin/patients/${encodeURIComponent(patientId)}`,
    body
  );
  return data;
}

export async function deleteAdminPatient(
  patientId: string
): Promise<
  ApiResponse<{ patient_id: string; deleted_assessments: number; deleted_feedback: number }>
> {
  const { data } = await api.delete(
    `/admin/patients/${encodeURIComponent(patientId)}`
  );
  return data;
}

export { api };
