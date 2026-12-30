/**
 * TanStack Query hooks for MediXAI API.
 */
import {
  useQuery,
  useMutation,
  useQueryClient,
  type UseQueryOptions,
} from "@tanstack/react-query";
import * as api from "../api/client";
import * as osteologyReviewApi from "../api/osteologyReview";
import * as pulmonologyReviewApi from "../api/pulmonologyReview";
import type {
  HealthResponse,
  PatientCreate,
  PatientUpdate,
  SavePatientExtractedReportsRequest,
  AssessmentCreateRequest,
  FeedbackRequest,
  OsteologyFeedbackRequest,
  OsteologyTaskId,
  PulmonologyFeedbackRequest,
  AdminCreateDoctorRequest,
  AdminCreateAssistantRequest,
  AdminResetPasswordRequest,
  CreateCardiologyReviewRequest,
} from "../api/types";

export const queryKeys = {
  health: ["health"] as const,
  demoAccounts: ["auth", "demo-accounts"] as const,
  specialties: ["specialties"] as const,
  specialtySchema: (name: string) => ["specialties", name, "schema"] as const,
  specialtyMetadata: (name: string) => ["specialties", name, "metadata"] as const,
  documentProfile: (name: string) => ["specialties", name, "document-profile"] as const,
  patients: (search?: string) => ["patients", { search }] as const,
  patient: (id: string) => ["patients", id] as const,
  patientReports: (id: string) => ["patients", id, "reports"] as const,
  assessments: (specialty?: string, patientId?: string) =>
    ["assessments", { specialty, patientId }] as const,
  assessment: (id: string) => ["assessments", id] as const,
  feedback: (assessmentId: string) => ["assessments", assessmentId, "feedback"] as const,
  adminReviews: (specialty?: string, reviewStatus?: string) =>
    ["admin", "reviews", { specialty, reviewStatus }] as const,
  adminTrainingData: ["admin", "training-data"] as const,
  adminPatients: (search?: string) => ["admin", "patients", { search }] as const,
  adminDoctors: ["admin", "doctors"] as const,
  adminAssistants: ["admin", "assistants"] as const,
  cardiologyEcgMetadata: ["specialties", "cardiology", "ecg", "metadata"] as const,
  cardiologyReviews: (patientId?: string) =>
    ["specialties", "cardiology", "reviews", { patientId }] as const,
};

export function useHealth(options?: Partial<UseQueryOptions<HealthResponse>>) {
  return useQuery({
    queryKey: queryKeys.health,
    queryFn: api.getHealth,
    staleTime: 30_000,
    ...options,
  });
}

export function useSpecialties() {
  return useQuery({
    queryKey: queryKeys.specialties,
    queryFn: async () => {
      const res = await api.getSpecialties();
      return res.data;
    },
    staleTime: 60_000,
  });
}

export function useSpecialtySchema(name: string, enabled = true) {
  return useQuery({
    queryKey: queryKeys.specialtySchema(name),
    queryFn: async () => {
      const res = await api.getSpecialtySchema(name);
      return res.data;
    },
    enabled: !!name && enabled,
    staleTime: 5 * 60_000,
  });
}

export function useSpecialtyMetadata(name: string, enabled = true) {
  return useQuery({
    queryKey: queryKeys.specialtyMetadata(name),
    queryFn: async () => {
      const res = await api.getSpecialtyMetadata(name);
      return res.data;
    },
    enabled: !!name && enabled,
    staleTime: 5 * 60_000,
    retry: false,
  });
}

export function usePatients(search?: string) {
  return useQuery({
    queryKey: queryKeys.patients(search),
    queryFn: async () => {
      const res = await api.getPatients({ search: search || undefined });
      return { patients: res.data, total: res.total ?? res.data.length };
    },
    staleTime: 10_000,
  });
}

export function usePatient(id: string) {
  return useQuery({
    queryKey: queryKeys.patient(id),
    queryFn: async () => {
      const res = await api.getPatient(id);
      return res.data;
    },
    enabled: !!id,
  });
}

export function useCreatePatient() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (body: PatientCreate) => api.createPatient(body),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["patients"] });
    },
  });
}

export function useUpdatePatient() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({ id, body }: { id: string; body: PatientUpdate }) =>
      api.updatePatient(id, body),
    onSuccess: (_data, variables) => {
      queryClient.invalidateQueries({ queryKey: ["patients"] });
      queryClient.invalidateQueries({ queryKey: queryKeys.patient(variables.id) });
    },
  });
}

export function useAssessments(specialty?: string, patientId?: string) {
  return useQuery({
    queryKey: queryKeys.assessments(specialty, patientId),
    queryFn: async () => {
      const res = await api.getAssessments({
        specialty: specialty || undefined,
        patient_id: patientId || undefined,
      });
      return { assessments: res.data, total: res.total ?? res.data.length };
    },
    staleTime: 5_000,
  });
}

export function useAssessment(id: string) {
  return useQuery({
    queryKey: queryKeys.assessment(id),
    queryFn: async () => {
      const res = await api.getAssessment(id);
      return res.data;
    },
    enabled: !!id,
  });
}

export function useCreatePrediction() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({
      specialty,
      body,
    }: {
      specialty: string;
      body: AssessmentCreateRequest;
    }) => api.createPrediction(specialty, body),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["assessments"] });
    },
  });
}

export function useFeedback(assessmentId: string) {
  return useQuery({
    queryKey: queryKeys.feedback(assessmentId),
    queryFn: async () => {
      const res = await api.getFeedback(assessmentId);
      return res.data;
    },
    enabled: !!assessmentId,
    retry: false,
  });
}

export function useSubmitFeedback() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({
      assessmentId,
      body,
    }: {
      assessmentId: string;
      body: FeedbackRequest;
    }) => api.submitFeedback(assessmentId, body),
    onSuccess: (_data, variables) => {
      queryClient.invalidateQueries({
        queryKey: queryKeys.feedback(variables.assessmentId),
      });
      queryClient.invalidateQueries({
        queryKey: queryKeys.assessment(variables.assessmentId),
      });
      queryClient.invalidateQueries({ queryKey: ["assessments"] });
    },
  });
}

export function useGenerateReport() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (assessmentId: string) => api.generateReport(assessmentId),
    onSuccess: (_data, assessmentId) => {
      queryClient.invalidateQueries({ queryKey: queryKeys.assessment(assessmentId) });
      queryClient.invalidateQueries({ queryKey: ["assessments"] });
    },
  });
}

export function useDocumentProfile(name: string, enabled = true) {
  return useQuery({
    queryKey: queryKeys.documentProfile(name),
    queryFn: async () => {
      const res = await api.getDocumentProfile(name);
      return res.data;
    },
    enabled: !!name && enabled,
    staleTime: 5 * 60_000,
    retry: false,
  });
}

export function useExtractDocuments(specialty: string) {
  return useMutation({
    mutationFn: (files: File[]) => api.extractSpecialtyDocuments(specialty, files),
  });
}

export function usePredictPulmonologyImage() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({ file, patientId }: { file: File; patientId?: string }) =>
      api.predictPulmonologyImage(file, patientId),
    onSuccess: (_res, vars) => {
      if (vars.patientId) {
        queryClient.invalidateQueries({ queryKey: ["assessments"] });
        queryClient.invalidateQueries({ queryKey: ["patients"] });
      }
    },
  });
}

export function usePredictOsteologyImage() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({
      file,
      task,
      patientId,
    }: {
      file: File;
      task: OsteologyTaskId;
      patientId?: string;
    }) => api.predictOsteologyImage(file, task, patientId),
    onSuccess: (_res, vars) => {
      if (vars.patientId) {
        queryClient.invalidateQueries({ queryKey: ["assessments"] });
        queryClient.invalidateQueries({ queryKey: ["patients"] });
      }
    },
  });
}

export function useSubmitOsteologyFeedback() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (body: OsteologyFeedbackRequest) =>
      osteologyReviewApi.submitOsteologyFeedback(body),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["admin", "reviews"] });
    },
  });
}

export function useSubmitPulmonologyFeedback() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (body: PulmonologyFeedbackRequest) =>
      pulmonologyReviewApi.submitPulmonologyFeedback(body),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["admin", "reviews"] });
    },
  });
}

export function useAdminReviews(specialty?: string, reviewStatus?: string) {
  return useQuery({
    queryKey: queryKeys.adminReviews(specialty, reviewStatus),
    queryFn: async () => api.getAdminReviews({ specialty, review_status: reviewStatus }),
  });
}

export function useVerifyAdminReview() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({
      specialty,
      feedbackId,
      reviewStatus,
    }: {
      specialty: string;
      feedbackId: string;
      reviewStatus: "verified" | "rejected";
    }) => api.verifyAdminReview(specialty, feedbackId, reviewStatus),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["admin", "reviews"] });
      queryClient.invalidateQueries({ queryKey: queryKeys.adminTrainingData });
      queryClient.invalidateQueries({ queryKey: ["assessments"] });
    },
  });
}

export function useAdminTrainingData() {
  return useQuery({
    queryKey: queryKeys.adminTrainingData,
    queryFn: async () => {
      const res = await api.getAdminTrainingData();
      return res.data;
    },
  });
}

export function useAdminPatients(search?: string) {
  return useQuery({
    queryKey: queryKeys.adminPatients(search),
    queryFn: async () => api.getAdminPatients({ search: search || undefined }),
  });
}

export function useUpdateAdminPatient() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({ patientId, body }: { patientId: string; body: PatientUpdate }) =>
      api.updateAdminPatient(patientId, body),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["admin", "patients"] });
      queryClient.invalidateQueries({ queryKey: ["patients"] });
      queryClient.invalidateQueries({ queryKey: ["assessments"] });
    },
  });
}

export function useDeleteAdminPatient() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (patientId: string) => api.deleteAdminPatient(patientId),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["admin", "patients"] });
      queryClient.invalidateQueries({ queryKey: ["admin", "reviews"] });
      queryClient.invalidateQueries({ queryKey: queryKeys.adminTrainingData });
      queryClient.invalidateQueries({ queryKey: ["patients"] });
      queryClient.invalidateQueries({ queryKey: ["assessments"] });
    },
  });
}

export function useDemoAccounts() {
  return useQuery({
    queryKey: queryKeys.demoAccounts,
    queryFn: async () => {
      const res = await api.getDemoAccounts();
      return res.data;
    },
    staleTime: 60_000,
  });
}

export function useAdminDoctors() {
  return useQuery({
    queryKey: queryKeys.adminDoctors,
    queryFn: async () => api.getAdminDoctors(),
  });
}

export function useCreateAdminDoctor() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (body: AdminCreateDoctorRequest) => api.createAdminDoctor(body),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: queryKeys.adminDoctors });
    },
  });
}

export function useAdminAssistants() {
  return useQuery({
    queryKey: queryKeys.adminAssistants,
    queryFn: async () => api.getAdminAssistants(),
  });
}

export function useCreateAdminAssistant() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (body: AdminCreateAssistantRequest) => api.createAdminAssistant(body),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: queryKeys.adminAssistants });
    },
  });
}

// ── Hybrid RAG Clinical Explanation Hooks ───────────
export function useGenerateClinicalExplanation() {
  return useMutation({
    mutationFn: (body: import("../api/types").ClinicalExplanationRequest) =>
      api.generateClinicalExplanation(body),
  });
}

export function useGenerateAssessmentExplanation() {
  return useMutation({
    mutationFn: ({
      assessmentId,
      forceRefresh = false,
    }: {
      assessmentId: string;
      forceRefresh?: boolean;
    }) => api.generateAssessmentExplanation(assessmentId, forceRefresh),
  });
}

export function useAssignAssistantDepartment() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({ userId, department }: { userId: string; department: string }) =>
      api.assignAssistantDepartment(userId, { department }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: queryKeys.adminAssistants });
    },
  });
}

export function useResetAdminUserPassword() {
  return useMutation({
    mutationFn: ({
      userId,
      body,
    }: {
      userId: string;
      body: AdminResetPasswordRequest;
    }) => api.resetAdminUserPassword(userId, body),
  });
}

export function usePatientReports(patientId?: string, enabled = true) {
  return useQuery({
    queryKey: queryKeys.patientReports(patientId ?? ""),
    queryFn: async () => api.getPatientReports(patientId ?? ""),
    enabled: Boolean(patientId && enabled),
    staleTime: 5_000,
    retry: false,
  });
}

export function useSavePatientExtractedReports() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({
      patientId,
      body,
    }: {
      patientId: string;
      body: SavePatientExtractedReportsRequest;
    }) => api.savePatientExtractedReports(patientId, body),
    onSuccess: (_res, vars) => {
      queryClient.invalidateQueries({ queryKey: queryKeys.patientReports(vars.patientId) });
    },
  });
}

export function useUploadPatientIntakeReport() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({
      patientId,
      file,
      symptoms,
    }: {
      patientId: string;
      file: File;
      symptoms?: Record<string, string>;
    }) => api.uploadPatientIntakeReport(patientId, file, symptoms),
    onSuccess: (_res, vars) => {
      queryClient.invalidateQueries({ queryKey: queryKeys.patientReports(vars.patientId) });
    },
  });
}

export function useDeletePatientReport() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({ patientId, reportId }: { patientId: string; reportId: string }) =>
      api.deletePatientReport(patientId, reportId),
    onSuccess: (_res, vars) => {
      queryClient.invalidateQueries({ queryKey: queryKeys.patientReports(vars.patientId) });
    },
  });
}

export function useCardiologyEcgMetadata(enabled = true) {
  return useQuery({
    queryKey: queryKeys.cardiologyEcgMetadata,
    queryFn: async () => {
      const res = await api.getCardiologyEcgMetadata();
      return res.data;
    },
    enabled,
    staleTime: 5 * 60_000,
    retry: false,
  });
}

export function usePredictCardiologyEcg() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (params: Parameters<typeof api.predictCardiologyEcg>[0]) =>
      api.predictCardiologyEcg(params),
    onSuccess: (_res, vars) => {
      if (vars.patientId) {
        queryClient.invalidateQueries({ queryKey: ["assessments"] });
      }
    },
  });
}

export function useReconcileCardiology() {
  return useMutation({
    mutationFn: (body: Parameters<typeof api.reconcileCardiology>[0]) =>
      api.reconcileCardiology(body),
  });
}

export function useCreateCardiologyReview() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (body: CreateCardiologyReviewRequest) => api.createCardiologyReview(body),
    onSuccess: (_res, vars) => {
      queryClient.invalidateQueries({
        queryKey: queryKeys.cardiologyReviews(vars.patient_id),
      });
    },
  });
}

export function useCardiologyReviews(patientId?: string, enabled = true) {
  return useQuery({
    queryKey: queryKeys.cardiologyReviews(patientId),
    queryFn: async () => {
      const res = await api.getCardiologyReviews(patientId);
      return res.data;
    },
    enabled,
    staleTime: 10_000,
  });
}
