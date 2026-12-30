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
  UserData,
  AdminCreateAssistantRequest,
  AdminCreateDoctorRequest,
  AdminResetPasswordRequest,
  AdminResetPasswordResult,
  AssignAssistantDepartmentRequest,
  ConfirmDepartmentRequest,
  DemoAccountsPayload,
  Patient,
  PatientCreate,
  PatientReportRecord,
  PatientUpdate,
  SavePatientExtractedReportsRequest,
  UploadedPatientIntakeResult,
  SpecialtyInfo,
  SpecialtySchema,
  ModelMetadata,
  AssessmentCreateRequest,
  SpecialtyDocumentProfile,
  DocumentExtractionBatch,
  PredictionResponseData,
  OsteologyPredictionData,
  OsteologyTaskId,
  PulmonologyPredictionData,
  AssessmentListItem,
  AssessmentDetail,
  FeedbackRequest,
  FeedbackData,
  ReportData,
  AdminReviewItem,
  AdminTrainingQueueData,
  EcgMetadata,
  EcgPredictionData,
  ReconciliationResult,
  CreateCardiologyReviewRequest,
  CardiologyReviewRecord,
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

export const REVIEWER_TOKEN_STORAGE_KEY = "medixai.reviewer.token";

export function formatApiErrorMessage(error: AxiosError): string {
  if (error.code === "ECONNABORTED" || error.code === "ETIMEDOUT") {
    return "Request timed out after 30 seconds. Please try again.";
  }

  const status = error.response?.status;
  const data = error.response?.data as Record<string, unknown> | undefined;
  const errObj = data?.error as Record<string, unknown> | undefined;
  const serverCode = typeof errObj?.code === "string" ? errObj.code : undefined;
  const serverMessage =
    (typeof errObj?.message === "string" && errObj.message.trim()) ||
    (typeof data?.detail === "string" && data.detail.trim()) ||
    undefined;

  if (!error.response) {
    return "Unable to reach the server. Please check your connection, verify the backend service is running, and try again.";
  }

  if (status === 401) {
    return serverMessage ?? "Your session has expired. Please sign in again.";
  }
  if (status === 403) {
    return serverMessage ?? "Permission denied. You do not have access to perform this action.";
  }
  if (status === 404) {
    return serverMessage ?? "The requested account or resource could not be found.";
  }
  if (status === 422) {
    return serverMessage ?? "Invalid request details. Please check your entries and try again.";
  }
  if (status === 429) {
    return serverMessage ?? "Too many requests. Please wait a moment and try again.";
  }
  if (status !== undefined && status >= 500) {
    if (serverCode === "database_error" && serverMessage) {
      return serverMessage;
    }
    return "The server could not complete your request due to an internal error. Please try again.";
  }

  return serverMessage ?? "Unable to complete the request. Please try again.";
}

api.interceptors.response.use(
  (response) => response,
  (error: AxiosError) => {
    const status = error.response?.status;
    const reqUrl = String(error.config?.url ?? "");
    if (status === 401 && !reqUrl.includes("/auth/login")) {
      try {
        if (typeof window !== "undefined" && window.sessionStorage.getItem(REVIEWER_TOKEN_STORAGE_KEY)) {
          window.dispatchEvent(new CustomEvent("medixai:unauthorized"));
        }
      } catch {
        // Ignore storage errors
      }
    }
    return Promise.reject(new Error(formatApiErrorMessage(error)));
  }
);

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

export async function confirmDepartment(
  body: ConfirmDepartmentRequest
): Promise<ApiResponse<UserData>> {
  const { data } = await api.post<ApiResponse<UserData>>("/auth/confirm-department", body);
  return data;
}

export async function getDemoAccounts(): Promise<ApiResponse<DemoAccountsPayload>> {
  const { data } = await api.get<ApiResponse<DemoAccountsPayload>>("/auth/demo-accounts");
  return data;
}

export async function getCurrentUserProfile(): Promise<ApiResponse<UserData>> {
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
    | "osteology_examples"
    | "fracture_examples"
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

// ── Hybrid RAG Clinical Explanations ────────────────
export async function getExplanationEngineStatus(): Promise<
  ApiResponse<import("./types").ExplanationEngineStatus>
> {
  const { data } = await api.get<ApiResponse<import("./types").ExplanationEngineStatus>>(
    "/explanations/status"
  );
  return data;
}

export async function generateClinicalExplanation(
  body: import("./types").ClinicalExplanationRequest
): Promise<ApiResponse<import("./types").ClinicalExplanationData>> {
  const { data } = await api.post<ApiResponse<import("./types").ClinicalExplanationData>>(
    "/explanations/generate",
    body,
    { timeout: 60_000 }
  );
  return data;
}

export async function generateAssessmentExplanation(
  assessmentId: string,
  forceRefresh = false
): Promise<ApiResponse<import("./types").ClinicalExplanationData>> {
  const { data } = await api.post<ApiResponse<import("./types").ClinicalExplanationData>>(
    `/explanations/assessments/${encodeURIComponent(assessmentId)}`,
    null,
    {
      params: forceRefresh ? { force_refresh: true } : undefined,
      timeout: 60_000,
    }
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

export async function predictOsteologyImage(
  file: File,
  task: OsteologyTaskId,
  patientId?: string
): Promise<ApiResponse<OsteologyPredictionData>> {
  const formData = new FormData();
  formData.append("file", file);
  const { data } = await api.post<ApiResponse<OsteologyPredictionData>>(
    "/specialties/osteology/predict-image",
    formData,
    {
      params: {
        task,
        explain: true,
        ...(patientId ? { patient_id: patientId } : {}),
      },
      headers: { "Content-Type": undefined },
      timeout: 120_000,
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

export async function getAdminDoctors(): Promise<
  ApiListResponse<UserData> & { enabled_departments: string[]; total: number }
> {
  const { data } = await api.get<
    ApiListResponse<UserData> & { enabled_departments: string[]; total: number }
  >("/admin/doctors");
  return data;
}

export async function createAdminDoctor(
  body: AdminCreateDoctorRequest
): Promise<ApiResponse<UserData>> {
  const { data } = await api.post<ApiResponse<UserData>>("/admin/doctors", body);
  return data;
}

export async function getAdminAssistants(): Promise<
  ApiListResponse<UserData> & { enabled_departments: string[]; total: number }
> {
  const { data } = await api.get<
    ApiListResponse<UserData> & { enabled_departments: string[]; total: number }
  >("/admin/assistants");
  return data;
}

export async function createAdminAssistant(
  body: AdminCreateAssistantRequest
): Promise<ApiResponse<UserData>> {
  const { data } = await api.post<ApiResponse<UserData>>("/admin/assistants", body);
  return data;
}

export async function assignAssistantDepartment(
  userId: string,
  body: AssignAssistantDepartmentRequest
): Promise<ApiResponse<UserData>> {
  const { data } = await api.put<ApiResponse<UserData>>(
    `/admin/assistants/${encodeURIComponent(userId)}/department`,
    body
  );
  return data;
}

export async function resetAdminUserPassword(
  userId: string,
  body: AdminResetPasswordRequest
): Promise<ApiResponse<AdminResetPasswordResult>> {
  const { data } = await api.patch<ApiResponse<AdminResetPasswordResult>>(
    `/admin/users/${encodeURIComponent(userId)}/password`,
    body
  );
  return data;
}

// ── Patient Intake Reports ───────────────────────────────────────────
export async function getPatientReports(
  patientId: string
): Promise<ApiListResponse<PatientReportRecord> & { total: number }> {
  const { data } = await api.get<ApiListResponse<PatientReportRecord> & { total: number }>(
    `/patients/${encodeURIComponent(patientId)}/reports`
  );
  return data;
}

export async function savePatientExtractedReports(
  patientId: string,
  body: SavePatientExtractedReportsRequest
): Promise<ApiListResponse<PatientReportRecord> & { total: number }> {
  const { data } = await api.post<ApiListResponse<PatientReportRecord> & { total: number }>(
    `/patients/${encodeURIComponent(patientId)}/reports`,
    body
  );
  return data;
}

export async function uploadPatientIntakeReport(
  patientId: string,
  file: File,
  symptoms?: Record<string, string>
): Promise<ApiResponse<UploadedPatientIntakeResult>> {
  const formData = new FormData();
  formData.append("file", file);
  if (symptoms && Object.keys(symptoms).length > 0) {
    formData.append("symptoms", JSON.stringify(symptoms));
  }
  const { data } = await api.post<ApiResponse<UploadedPatientIntakeResult>>(
    `/patients/${encodeURIComponent(patientId)}/reports/upload`,
    formData,
    {
      headers: { "Content-Type": undefined },
      timeout: 60_000,
    }
  );
  return data;
}

export async function fetchPatientReportFileBlob(
  patientId: string,
  reportId: string
): Promise<Blob> {
  const { data } = await api.get<Blob>(
    `/patients/${encodeURIComponent(patientId)}/reports/${encodeURIComponent(reportId)}/file`,
    { responseType: "blob" }
  );
  return data;
}

export async function deletePatientReport(
  patientId: string,
  reportId: string
): Promise<ApiResponse<{ report_id: string; patient_id: string }>> {
  const { data } = await api.delete<ApiResponse<{ report_id: string; patient_id: string }>>(
    `/patients/${encodeURIComponent(patientId)}/reports/${encodeURIComponent(reportId)}`
  );
  return data;
}

// ── Cardiology 12-Lead Digital ECG & Reconciliation ──────────────────
export async function getCardiologyEcgMetadata(): Promise<ApiResponse<EcgMetadata>> {
  const { data } = await api.get<ApiResponse<EcgMetadata>>(
    "/specialties/cardiology/ecg/metadata"
  );
  return data;
}

export function getCardiologyEcgPlotUrl(
  plotName: "calibration_curve" | "per_class_metrics" | "pr_curve" | "robustness" | "roc_curve"
): string {
  return `${BASE_URL}/specialties/cardiology/ecg/evaluation/${plotName}`;
}

export async function predictCardiologyEcg(params: {
  files: File[];
  explain?: boolean;
  explainLabel?: string;
  patientId?: string;
  samplingRateHz?: number;
  amplitudeUnit?: "mv" | "uv" | "v";
  acquiredAt?: string;
}): Promise<ApiResponse<EcgPredictionData>> {
  const formData = new FormData();
  for (const file of params.files) {
    formData.append("files", file);
  }
  if (params.samplingRateHz !== undefined) {
    formData.append("sampling_rate_hz", String(params.samplingRateHz));
  }
  if (params.amplitudeUnit) {
    formData.append("amplitude_unit", params.amplitudeUnit);
  }
  if (params.acquiredAt) {
    formData.append("acquired_at", params.acquiredAt);
  }
  const { data } = await api.post<ApiResponse<EcgPredictionData>>(
    "/specialties/cardiology/predict-ecg",
    formData,
    {
      params: {
        explain: params.explain ?? false,
        ...(params.explainLabel ? { explain_label: params.explainLabel } : {}),
        ...(params.patientId ? { patient_id: params.patientId } : {}),
      },
      headers: { "Content-Type": undefined },
      timeout: 60_000,
    }
  );
  return data;
}

export async function reconcileCardiology(body: {
  rf_assessment_id?: string | null;
  ecg_assessment_id?: string | null;
}): Promise<ApiResponse<ReconciliationResult>> {
  const { data } = await api.post<ApiResponse<ReconciliationResult>>(
    "/specialties/cardiology/reconcile",
    body
  );
  return data;
}

export async function createCardiologyReview(
  body: CreateCardiologyReviewRequest
): Promise<ApiResponse<CardiologyReviewRecord>> {
  const { data } = await api.post<ApiResponse<CardiologyReviewRecord>>(
    "/specialties/cardiology/reviews",
    body
  );
  return data;
}

export async function getCardiologyReviews(
  patientId?: string
): Promise<ApiListResponse<CardiologyReviewRecord> & { total: number }> {
  const { data } = await api.get<
    ApiListResponse<CardiologyReviewRecord> & { total: number }
  >("/specialties/cardiology/reviews", {
    params: patientId ? { patient_id: patientId } : undefined,
  });
  return data;
}

export { api };
