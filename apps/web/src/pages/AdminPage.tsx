import { useState } from "react";
import {
  CheckCircle2,
  ClipboardCheck,
  ClipboardPlus,
  Database,
  Edit3,
  KeyRound,
  Layers,
  Loader2,
  Lock,
  Search,
  ShieldCheck,
  Stethoscope,
  Trash2,
  UserPlus,
  Users,
  XCircle,
} from "lucide-react";
import {
  useAdminAssistants,
  useAdminDoctors,
  useAdminPatients,
  useAdminReviews,
  useAdminTrainingData,
  useAssignAssistantDepartment,
  useCreateAdminAssistant,
  useCreateAdminDoctor,
  useDeleteAdminPatient,
  useResetAdminUserPassword,
  useSpecialties,
  useSpecialtyMetadata,
  useUpdateAdminPatient,
  useVerifyAdminReview,
} from "../hooks/useApi";
import { PageHeader } from "../components/common/PageHeader";
import { LoadingState } from "../components/common/LoadingState";
import { PasswordInput } from "../components/common/PasswordInput";
import { ErrorState } from "../components/common/ErrorState";
import { EmptyState } from "../components/common/EmptyState";
import { SpecialtyIcon } from "../components/common/SpecialtyIcon";
import { ResetPasswordModal } from "../components/admin/ResetPasswordModal";
import { getSpecialtyMeta } from "../lib/constants";
import type {
  AdminResetPasswordRequest,
  ModelMetadata,
  Patient,
  UserData,
} from "../api/types";

function AdminModelSummaryCard({
  specialtyName,
  metadata,
  researchLabels,
}: {
  specialtyName: string;
  metadata?: ModelMetadata;
  researchLabels?: string[];
}) {
  const uiMeta = getSpecialtyMeta(specialtyName);
  const accuracy = metadata?.metrics?.accuracy
    ? `${(metadata.metrics.accuracy * 100).toFixed(1)}%`
    : undefined;
  const rocAuc = metadata?.metrics?.roc_auc?.toFixed(4) ?? metadata?.metrics?.macro_auroc?.toFixed(4);
  const conditions =
    metadata?.supported_conditions && metadata.supported_conditions.length > 0
      ? metadata.supported_conditions
      : (researchLabels ?? []).map((lbl) =>
          lbl
            .split("_")
            .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
            .join(" ")
        );
  const isResearchOnly =
    (!metadata?.supported_conditions || metadata.supported_conditions.length === 0) &&
    conditions.length > 0;

  return (
    <div className="surface-card p-5 space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-2 pb-3 border-b border-border">
        <div className="flex items-center gap-2.5">
          <div
            className={`flex h-9 w-9 items-center justify-center rounded-lg border ${uiMeta.badgeBgClass} ${uiMeta.badgeTextClass}`}
          >
            <SpecialtyIcon name={uiMeta.iconName} size={16} />
          </div>
          <div>
            <h3 className="text-sm font-semibold text-foreground">{uiMeta.label}</h3>
            <p className="text-[11px] font-mono text-muted-foreground">
              {metadata ? `${metadata.model_type} · v${metadata.model_version}` : "Loading metadata..."}
            </p>
          </div>
        </div>
        {metadata && (
          <span className="rounded border border-border bg-background px-2 py-0.5 text-[10px] font-mono text-muted-foreground uppercase">
            {metadata.xai_method}
          </span>
        )}
      </div>

      {metadata ? (
        <>
          <div className="grid grid-cols-3 gap-2 rounded-lg border border-border bg-background p-3 text-xs">
            <div>
              <span className="text-[10px] font-mono text-muted-foreground block">DATASET</span>
              <span className="font-mono font-semibold text-foreground">
                {metadata.dataset_size.toLocaleString()}
              </span>
            </div>
            <div>
              <span className="text-[10px] font-mono text-muted-foreground block">
                {accuracy ? "ACCURACY" : "ROC AUC"}
              </span>
              <span className="font-mono font-semibold text-foreground">
                {accuracy ?? rocAuc ?? "—"}
              </span>
            </div>
            <div>
              <span className="text-[10px] font-mono text-muted-foreground block">STATUS</span>
              <span className="font-mono font-semibold text-foreground">{metadata.status}</span>
            </div>
          </div>

          <div className="space-y-1.5">
            <p className="text-[10px] font-mono uppercase tracking-wider text-muted-foreground">
              {isResearchOnly
                ? `Evaluated Conditions (${conditions.length})`
                : `Supported Conditions (${conditions.length})`}
            </p>
            <div className="flex flex-wrap gap-1.5">
              {conditions.map((cond) => (
                <span
                  key={cond}
                  className="rounded-md border border-border bg-background px-2 py-0.5 text-[11px] text-foreground"
                >
                  {cond}
                </span>
              ))}
            </div>
          </div>

          {metadata.known_limitations.length > 0 && (
            <div className="space-y-1 pt-2 border-t border-border">
              <p className="text-[10px] font-mono uppercase tracking-wider text-muted-foreground">
                Known Limitations & Notes
              </p>
              <ul className="space-y-1 text-[11px] text-muted-foreground leading-relaxed">
                {metadata.known_limitations.slice(0, 3).map((lim, i) => (
                  <li key={i}>• {lim}</li>
                ))}
              </ul>
            </div>
          )}
        </>
      ) : (
        <p className="text-xs text-muted-foreground">Loading model conditions and evaluation evidence...</p>
      )}
    </div>
  );
}

export function AdminPage() {
  const [activeTab, setActiveTab] = useState<
    "reviews" | "doctors" | "assistants" | "training" | "models" | "patients"
  >("reviews");
  const [specialtyFilter, setSpecialtyFilter] = useState<string>("");
  const [statusFilter, setStatusFilter] = useState<string>("");
  const [patientSearch, setPatientSearch] = useState<string>("");
  const [doctorForm, setDoctorForm] = useState<{
    name: string;
    email: string;
    password: string;
    confirmPassword: string;
    department: string;
    additionalDepartments: string[];
    registration_number: string;
  }>({
    name: "",
    email: "",
    password: "",
    confirmPassword: "",
    department: "cardiology",
    additionalDepartments: [],
    registration_number: "",
  });
  const [doctorSuccessMsg, setDoctorSuccessMsg] = useState<string | null>(null);
  const [doctorValidationError, setDoctorValidationError] = useState<string | null>(null);
  const [assistantForm, setAssistantForm] = useState<{
    name: string;
    email: string;
    password: string;
    confirmPassword: string;
    department: string;
    registration_number: string;
  }>({
    name: "",
    email: "",
    password: "",
    confirmPassword: "",
    department: "pulmonology",
    registration_number: "",
  });
  const [assistantDeptDrafts, setAssistantDeptDrafts] = useState<Record<string, string>>({});
  const [assistantSuccessMsg, setAssistantSuccessMsg] = useState<string | null>(null);
  const [assistantErrorMsg, setAssistantErrorMsg] = useState<string | null>(null);
  const [resetTargetUser, setResetTargetUser] = useState<UserData | null>(null);
  const [resetApiError, setResetApiError] = useState<string | null>(null);
  const [editingPatientId, setEditingPatientId] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [editForm, setEditForm] = useState<{
    name: string;
    patient_code: string;
    gender: string;
    date_of_birth: string;
    phone: string;
    address: string;
    medical_history: string;
  }>({
    name: "",
    patient_code: "",
    gender: "",
    date_of_birth: "",
    phone: "",
    address: "",
    medical_history: "",
  });

  const { data: reviewsRes, isLoading: loadingReviews, isError: reviewsErr, error: reviewsErrObj, refetch } =
    useAdminReviews(specialtyFilter || undefined, statusFilter || undefined);
  const { data: trainingData, isLoading: loadingTraining } = useAdminTrainingData();
  const {
    data: patientsRes,
    isLoading: loadingPatients,
    isError: patientsErr,
    error: patientsErrObj,
    refetch: refetchPatients,
  } = useAdminPatients(patientSearch);
  const verifyReview = useVerifyAdminReview();
  const {
    data: doctorsRes,
    isLoading: loadingDoctors,
    isError: doctorsErr,
    error: doctorsErrObj,
    refetch: refetchDoctors,
  } = useAdminDoctors();
  const createDoctor = useCreateAdminDoctor();
  const {
    data: assistantsRes,
    isLoading: loadingAssistants,
    isError: assistantsErr,
    error: assistantsErrObj,
    refetch: refetchAssistants,
  } = useAdminAssistants();
  const createAssistant = useCreateAdminAssistant();
  const assignAssistantDept = useAssignAssistantDepartment();
  const resetUserPassword = useResetAdminUserPassword();
  const updatePatient = useUpdateAdminPatient();
  const deletePatient = useDeleteAdminPatient();

  const doctors = doctorsRes?.data ?? [];
  const assistants = assistantsRes?.data ?? [];
  const enabledDepartments =
    doctorsRes?.enabled_departments && doctorsRes.enabled_departments.length > 0
      ? doctorsRes.enabled_departments
      : assistantsRes?.enabled_departments && assistantsRes.enabled_departments.length > 0
      ? assistantsRes.enabled_departments
      : ["cardiology"];

  const handleCreateAssistant = async (e: React.FormEvent) => {
    e.preventDefault();
    setAssistantErrorMsg(null);
    setAssistantSuccessMsg(null);
    if (!assistantForm.name.trim()) {
      setAssistantErrorMsg("Assistant full name is required.");
      return;
    }
    if (!assistantForm.email.trim()) {
      setAssistantErrorMsg("Assistant email address is required.");
      return;
    }
    if (!assistantForm.department) {
      setAssistantErrorMsg("Please select an active department.");
      return;
    }
    if (assistantForm.password.length < 6) {
      setAssistantErrorMsg("Password must be at least 6 characters.");
      return;
    }
    if (assistantForm.password !== assistantForm.confirmPassword) {
      setAssistantErrorMsg("Passwords do not match.");
      return;
    }
    try {
      const res = await createAssistant.mutateAsync({
        name: assistantForm.name.trim(),
        email: assistantForm.email.trim(),
        password: assistantForm.password,
        department: assistantForm.department,
        registration_number: assistantForm.registration_number.trim() || undefined,
      });
      setAssistantSuccessMsg(
        `Added assistant ${res.data.name} (${res.data.email}) assigned to ${getSpecialtyMeta(res.data.department ?? assistantForm.department).label}.`
      );
      setAssistantForm({
        name: "",
        email: "",
        password: "",
        confirmPassword: "",
        department: enabledDepartments.includes("pulmonology")
          ? "pulmonology"
          : enabledDepartments[0] ?? "cardiology",
        registration_number: "",
      });
    } catch (err) {
      setAssistantErrorMsg(
        err instanceof Error ? err.message : "Failed to create department assistant account."
      );
    }
  };

  const handleReassignAssistant = async (userId: string, name: string, nextDept: string) => {
    setAssistantErrorMsg(null);
    setAssistantSuccessMsg(null);
    try {
      const res = await assignAssistantDept.mutateAsync({ userId, department: nextDept });
      const newLabel = getSpecialtyMeta(res.data.department ?? nextDept).label;
      setAssistantSuccessMsg(
        `Reassigned ${name} to ${newLabel}. Access to previous department is revoked.`
      );
    } catch (err) {
      setAssistantErrorMsg(
        err instanceof Error ? err.message : "Failed to reassign assistant department."
      );
    }
  };

  const openResetPasswordModal = (target: UserData) => {
    if (target.role !== "doctor" && target.role !== "assistant") {
      return;
    }
    setResetApiError(null);
    setResetTargetUser(target);
  };

  const closeResetPasswordModal = () => {
    setResetApiError(null);
    setResetTargetUser(null);
  };

  const handleConfirmPasswordReset = async (
    userId: string,
    payload: AdminResetPasswordRequest
  ) => {
    if (!resetTargetUser) return;
    setResetApiError(null);
    try {
      await resetUserPassword.mutateAsync({ userId, body: payload });
      const msg = `Password updated for ${resetTargetUser.name} (${resetTargetUser.email}). Existing login sessions have been invalidated; the user must sign in again.`;
      if (resetTargetUser.role === "assistant") {
        setAssistantErrorMsg(null);
        setAssistantSuccessMsg(msg);
      } else {
        setDoctorValidationError(null);
        setDoctorSuccessMsg(msg);
      }
      setResetTargetUser(null);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Failed to reset user password.";
      setResetApiError(message);
      throw err;
    }
  };

  const toggleAdditionalDepartment = (dept: string) => {
    setDoctorForm((prev) => ({
      ...prev,
      additionalDepartments: prev.additionalDepartments.includes(dept)
        ? prev.additionalDepartments.filter((d) => d !== dept)
        : [...prev.additionalDepartments, dept],
    }));
  };

  const handleCreateDoctor = async (e: React.FormEvent) => {
    e.preventDefault();
    setDoctorValidationError(null);
    setDoctorSuccessMsg(null);
    if (!doctorForm.name.trim()) {
      setDoctorValidationError("Doctor full name is required.");
      return;
    }
    if (!doctorForm.email.trim()) {
      setDoctorValidationError("Doctor email address is required.");
      return;
    }
    if (!doctorForm.department) {
      setDoctorValidationError("Please assign a valid clinical department.");
      return;
    }
    if (doctorForm.password.length < 6) {
      setDoctorValidationError("Password must be at least 6 characters.");
      return;
    }
    if (doctorForm.password !== doctorForm.confirmPassword) {
      setDoctorValidationError("Passwords do not match.");
      return;
    }
    const authList = Array.from(
      new Set([doctorForm.department, ...doctorForm.additionalDepartments])
    );
    try {
      const res = await createDoctor.mutateAsync({
        name: doctorForm.name.trim(),
        email: doctorForm.email.trim(),
        password: doctorForm.password,
        department: doctorForm.department,
        authorized_departments: authList,
        registration_number: doctorForm.registration_number.trim() || undefined,
      });
      setDoctorSuccessMsg(
        `Added ${res.data.name} (${res.data.email}) to ${res.data.department}. First sign-in confirmation required.`
      );
      setDoctorForm({
        name: "",
        email: "",
        password: "",
        confirmPassword: "",
        department: enabledDepartments[0] ?? "cardiology",
        additionalDepartments: [],
        registration_number: "",
      });
    } catch (err) {
      setDoctorValidationError(
        err instanceof Error ? err.message : "Failed to create doctor account."
      );
    }
  };

  const startEditingPatient = (p: Patient) => {
    setConfirmDeleteId(null);
    setEditingPatientId(p.patient_id);
    setEditForm({
      name: p.name ?? "",
      patient_code: p.patient_code ?? "",
      gender: p.gender ?? "",
      date_of_birth: p.date_of_birth ? p.date_of_birth.slice(0, 10) : "",
      phone: p.phone ?? "",
      address: p.address ?? "",
      medical_history: p.medical_history ?? "",
    });
  };

  const handleSavePatient = async (e: React.FormEvent, patientId: string) => {
    e.preventDefault();
    if (!editForm.name.trim()) return;
    try {
      await updatePatient.mutateAsync({
        patientId,
        body: {
          name: editForm.name.trim(),
          patient_code: editForm.patient_code.trim() || undefined,
          gender: (editForm.gender || null) as "male" | "female" | "other" | null,
          date_of_birth: editForm.date_of_birth.trim() || null,
          phone: editForm.phone.trim() || null,
          address: editForm.address.trim() || null,
          medical_history: editForm.medical_history.trim() || null,
        },
      });
      setEditingPatientId(null);
    } catch {
      // Displayed via updatePatient.error
    }
  };

  const handleConfirmDeletePatient = async (patientId: string) => {
    try {
      await deletePatient.mutateAsync(patientId);
      setConfirmDeleteId(null);
      if (editingPatientId === patientId) {
        setEditingPatientId(null);
      }
    } catch {
      // Displayed via deletePatient.error
    }
  };

  const patients = patientsRes?.data ?? [];
  const totalPatients = patientsRes?.total ?? patients.length;

  const { data: specialties } = useSpecialties();
  const activeSpecs = (specialties ?? []).filter((s) => s.status === "active");
  const hasCardio = activeSpecs.some((s) => s.name === "cardiology") || activeSpecs.length === 0;
  const hasPulm = activeSpecs.some((s) => s.name === "pulmonology");

  const { data: cardioMeta } = useSpecialtyMetadata("cardiology");
  const { data: pulmMeta } = useSpecialtyMetadata("pulmonology");

  const reviews = reviewsRes?.data ?? [];
  const pendingCount = reviews.filter((r) => r.review_status === "pending").length;
  const trainingItems = trainingData?.items ?? [];

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Admin Governance · Patient Privacy Preserved"
        title="Admin Review & Training Governance"
        description="Inspect de-identified clinician reviews across Cardiology and Pulmonology, verify feedback for future model retraining, and audit active model conditions."
      />

      {/* Explicit Privacy Shield Notice */}
      <div className="flex items-start gap-3 rounded-xl border border-emerald-500/30 bg-emerald-950/20 px-4 py-3 text-xs">
        <Lock size={16} className="mt-0.5 shrink-0 text-emerald-400" />
        <div>
          <p className="font-semibold text-foreground">
            Patient Privacy Protection Active — Zero Patient PII Exposed
          </p>
          <p className="mt-0.5 text-muted-foreground leading-relaxed">
            AI Reviews & Future Training Queue endpoints strictly omit patient names, patient IDs,
            MRN codes, dates of birth, phone numbers, and uploaded X-ray filenames. Patient
            Directory maintenance is isolated to its own Admin tab.
          </p>
        </div>
      </div>

      {/* KPI Summary Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-4 gap-3">
        <div className="surface-card p-4">
          <p className="text-[11px] font-mono uppercase tracking-wider text-muted-foreground">
            Visible Reviews
          </p>
          <p className="mt-1 font-display text-2xl font-semibold text-foreground tabular-nums">
            {reviews.length}
          </p>
        </div>
        <div className="surface-card p-4">
          <p className="text-[11px] font-mono uppercase tracking-wider text-muted-foreground">
            Pending Review
          </p>
          <p className="mt-1 font-display text-2xl font-semibold text-amber-400 tabular-nums">
            {pendingCount}
          </p>
        </div>
        <div className="surface-card p-4">
          <p className="text-[11px] font-mono uppercase tracking-wider text-muted-foreground">
            Stored for Training
          </p>
          <p className="mt-1 font-display text-2xl font-semibold text-emerald-400 tabular-nums">
            {trainingData?.summary.total ?? 0}
          </p>
        </div>
        <div className="surface-card p-4">
          <p className="text-[11px] font-mono uppercase tracking-wider text-muted-foreground">
            By Specialty
          </p>
          <p className="mt-1 text-xs font-mono text-foreground">
            Cardiology: {trainingData?.summary.cardiology_count ?? 0} · Pulmonology:{" "}
            {trainingData?.summary.pulmonology_count ?? 0} · Osteology:{" "}
            {trainingData?.summary.osteology_count ?? 0}
          </p>
        </div>
      </div>

      {/* Portal Tabs */}
      <div className="flex flex-wrap items-center gap-1.5 rounded-xl border border-border bg-card p-1 w-fit">
        <button
          type="button"
          onClick={() => setActiveTab("reviews")}
          className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-medium transition-colors ${
            activeTab === "reviews"
              ? "bg-muted text-foreground border border-border"
              : "text-muted-foreground hover:text-foreground"
          }`}
        >
          <ClipboardCheck size={14} />
          <span>Doctor Reviews ({reviews.length})</span>
        </button>
        <button
          type="button"
          onClick={() => setActiveTab("doctors")}
          className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-medium transition-colors ${
            activeTab === "doctors"
              ? "bg-muted text-foreground border border-border"
              : "text-muted-foreground hover:text-foreground"
          }`}
        >
          <Stethoscope size={14} />
          <span>Doctors ({doctors.length})</span>
        </button>
        <button
          type="button"
          onClick={() => setActiveTab("assistants")}
          className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-medium transition-colors ${
            activeTab === "assistants"
              ? "bg-muted text-foreground border border-border"
              : "text-muted-foreground hover:text-foreground"
          }`}
        >
          <ClipboardPlus size={14} />
          <span>Assistants ({assistants.length})</span>
        </button>
        <button
          type="button"
          onClick={() => setActiveTab("training")}
          className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-medium transition-colors ${
            activeTab === "training"
              ? "bg-muted text-foreground border border-border"
              : "text-muted-foreground hover:text-foreground"
          }`}
        >
          <Database size={14} />
          <span>Future Training Queue ({trainingData?.summary.total ?? 0})</span>
        </button>
        <button
          type="button"
          onClick={() => setActiveTab("models")}
          className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-medium transition-colors ${
            activeTab === "models"
              ? "bg-muted text-foreground border border-border"
              : "text-muted-foreground hover:text-foreground"
          }`}
        >
          <Layers size={14} />
          <span>Model Conditions & Evidence</span>
        </button>
        <button
          type="button"
          onClick={() => setActiveTab("patients")}
          className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-medium transition-colors ${
            activeTab === "patients"
              ? "bg-muted text-foreground border border-border"
              : "text-muted-foreground hover:text-foreground"
          }`}
        >
          <Users size={14} />
          <span>Patient Directory ({totalPatients})</span>
        </button>
      </div>

      {activeTab === "reviews" && (
        <div className="space-y-4">
          {/* Filters */}
          <div className="flex flex-wrap items-center gap-3">
            <select
              aria-label="Filter reviews by specialty"
              value={specialtyFilter}
              onChange={(e) => setSpecialtyFilter(e.target.value)}
              className="clinical-input w-44 text-xs py-1.5"
            >
              <option value="">All Specialties</option>
              <option value="cardiology">Cardiology</option>
              <option value="pulmonology">Pulmonology</option>
              <option value="osteology">Osteology</option>
            </select>
            <select
              aria-label="Filter reviews by status"
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              className="clinical-input w-44 text-xs py-1.5"
            >
              <option value="">All Statuses</option>
              <option value="pending">Pending</option>
              <option value="verified">Verified</option>
              <option value="rejected">Rejected</option>
            </select>
          </div>

          {loadingReviews ? (
            <LoadingState text="Loading de-identified clinician reviews..." />
          ) : reviewsErr ? (
            <ErrorState
              title="Unable to load Admin reviews"
              message={reviewsErrObj?.message || "Admin review request failed."}
              onRetry={() => refetch()}
            />
          ) : reviews.length === 0 ? (
            <EmptyState title="No clinician reviews recorded yet">
              Reviews submitted by clinicians in Cardiology, Pulmonology, or Osteology will appear
              here without patient identifiers.
            </EmptyState>
          ) : (
            <div className="space-y-3">
              {reviews.map((rev) => {
                const isVerified = rev.review_status === "verified";
                const isRejected = rev.review_status === "rejected";
                return (
                  <div
                    key={`${rev.specialty}-${rev.feedback_id}`}
                    className="surface-card p-4 space-y-3"
                  >
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div className="space-y-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="rounded border border-border bg-background px-2 py-0.5 text-[10px] font-mono uppercase text-foreground">
                            {rev.specialty}
                          </span>
                          <span className="text-xs font-semibold text-foreground">
                            {rev.predicted_label}
                            {rev.predicted_score !== null && rev.predicted_score !== undefined
                              ? ` (${rev.predicted_score}%)`
                              : ""}
                          </span>
                          <span
                            className={`rounded px-2 py-0.5 text-[10px] font-mono uppercase ${
                              isVerified
                                ? "border border-emerald-500/40 bg-emerald-950/30 text-emerald-300"
                                : isRejected
                                ? "border border-red-500/40 bg-red-950/30 text-red-300"
                                : "border border-amber-500/40 bg-amber-950/30 text-amber-300"
                            }`}
                          >
                            {rev.review_status}
                          </span>
                        </div>
                        <p className="text-[11px] font-mono text-muted-foreground">
                          Doctor: {rev.doctor_ref} · Decision: {rev.decision.toUpperCase()}
                          {rev.corrected_label ? ` → Corrected: ${rev.corrected_label}` : ""}
                          {rev.model_version ? ` · Model ${rev.model_version}` : ""}
                        </p>
                      </div>

                      <div className="flex items-center gap-2 shrink-0">
                        <button
                          type="button"
                          disabled={verifyReview.isPending || isVerified}
                          onClick={() =>
                            verifyReview.mutate({
                              specialty: rev.specialty,
                              feedbackId: rev.feedback_id,
                              reviewStatus: "verified",
                            })
                          }
                          className="inline-flex items-center gap-1 rounded-md border border-emerald-500/40 bg-emerald-950/30 px-2.5 py-1.5 text-xs font-medium text-emerald-300 hover:bg-emerald-900/40 disabled:opacity-50"
                        >
                          <CheckCircle2 size={13} />
                          {isVerified ? "Verified" : "Approve for Training"}
                        </button>
                        <button
                          type="button"
                          disabled={verifyReview.isPending || isRejected}
                          onClick={() =>
                            verifyReview.mutate({
                              specialty: rev.specialty,
                              feedbackId: rev.feedback_id,
                              reviewStatus: "rejected",
                            })
                          }
                          className="inline-flex items-center gap-1 rounded-md border border-border bg-card px-2.5 py-1.5 text-xs text-muted-foreground hover:text-red-400 hover:border-red-500/40 disabled:opacity-50"
                        >
                          <XCircle size={13} />
                          Reject
                        </button>
                      </div>
                    </div>

                    {rev.comments && (
                      <p className="rounded border border-border bg-background px-3 py-2 text-xs text-foreground">
                        &ldquo;{rev.comments}&rdquo;
                      </p>
                    )}

                    {Object.keys(rev.clinical_snapshot ?? {}).length > 0 && (
                      <div className="flex flex-wrap gap-1.5 pt-1">
                        {Object.entries(rev.clinical_snapshot).map(([k, v]) => (
                          <span
                            key={k}
                            className="rounded border border-border bg-background px-2 py-0.5 text-[10px] font-mono text-muted-foreground"
                          >
                            {k}: {String(v)}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {activeTab === "training" && (
        <div className="space-y-4">
          {loadingTraining ? (
            <LoadingState text="Loading verified future training queue..." />
          ) : trainingItems.length === 0 ? (
            <EmptyState title="No verified training records queued yet">
              Approve clinician reviews under the Doctor Reviews tab to store verified
              de-identified records for future offline model retraining.
            </EmptyState>
          ) : (
            <div className="surface-card overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-border bg-background text-[11px] font-mono uppercase text-muted-foreground">
                  <tr>
                    <th className="px-4 py-3">Specialty</th>
                    <th className="px-4 py-3">Model Prediction</th>
                    <th className="px-4 py-3">Verified Target Label</th>
                    <th className="px-4 py-3">Decision</th>
                    <th className="px-4 py-3">Notes</th>
                    <th className="px-4 py-3">Queued At</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border">
                  {trainingItems.map((item) => (
                    <tr key={item.data_id} className="hover:bg-muted/20">
                      <td className="px-4 py-3 font-mono uppercase text-foreground">
                        {item.specialty}
                      </td>
                      <td className="px-4 py-3 text-muted-foreground">
                        {item.original_prediction ?? "—"}
                        {item.predicted_score !== null && item.predicted_score !== undefined
                          ? ` (${item.predicted_score}%)`
                          : ""}
                      </td>
                      <td className="px-4 py-3 font-semibold text-emerald-400">
                        {item.target_label ?? "—"}
                      </td>
                      <td className="px-4 py-3 font-mono text-foreground">
                        {item.decision ?? "—"}
                      </td>
                      <td className="px-4 py-3 text-muted-foreground max-w-xs truncate">
                        {item.comments ?? "—"}
                      </td>
                      <td className="px-4 py-3 font-mono text-muted-foreground">
                        {item.added_at ? new Date(item.added_at).toLocaleString() : "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {activeTab === "models" && (
        <div className="space-y-4">
          <div className="flex items-center gap-2 text-xs text-muted-foreground">
            <ShieldCheck size={14} className="text-accent-500" />
            <span>
              Live serialized model conditions, datasets, metrics, and limitations matching Landing
              Page provenance.
            </span>
          </div>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            {hasCardio && (
              <AdminModelSummaryCard
                specialtyName="cardiology"
                metadata={cardioMeta}
                researchLabels={activeSpecs.find((s) => s.name === "cardiology")?.research_labels}
              />
            )}
            {hasPulm && (
              <AdminModelSummaryCard
                specialtyName="pulmonology"
                metadata={pulmMeta}
                researchLabels={activeSpecs.find((s) => s.name === "pulmonology")?.research_labels}
              />
            )}
          </div>
        </div>
      )}

      {activeTab === "patients" && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="relative w-full sm:w-80">
              <Search
                size={14}
                className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-muted-foreground"
              />
              <input
                type="search"
                aria-label="Search patients"
                value={patientSearch}
                onChange={(e) => setPatientSearch(e.target.value)}
                placeholder="Search by patient name or PAT-code..."
                className="clinical-input pl-9 text-xs py-2"
              />
            </div>
            <span className="text-[11px] font-mono text-muted-foreground">
              Showing {patients.length} of {totalPatients} registered records
            </span>
          </div>

          {updatePatient.isError && (
            <ErrorState
              title="Failed to update patient"
              message={updatePatient.error.message}
            />
          )}
          {deletePatient.isError && (
            <ErrorState
              title="Failed to delete patient"
              message={deletePatient.error.message}
            />
          )}

          {loadingPatients ? (
            <LoadingState text="Loading patient directory..." />
          ) : patientsErr ? (
            <ErrorState
              title="Unable to load patient directory"
              message={patientsErrObj?.message || "Admin patient request failed."}
              onRetry={() => refetchPatients()}
            />
          ) : patients.length === 0 ? (
            <EmptyState title="No matching patient records">
              Patients created inside the Doctor Portal will appear here for Admin maintenance.
            </EmptyState>
          ) : (
            <div className="space-y-3">
              {patients.map((p) => {
                const isEditing = editingPatientId === p.patient_id;
                const isConfirmingDelete = confirmDeleteId === p.patient_id;

                return (
                  <div key={p.patient_id} className="surface-card p-4 space-y-3">
                    {isEditing ? (
                      <form
                        onSubmit={(e) => handleSavePatient(e, p.patient_id)}
                        className="space-y-3"
                      >
                        <div className="flex items-center justify-between border-b border-border pb-2">
                          <span className="text-xs font-semibold text-foreground">
                            Edit Patient Record · {p.patient_code}
                          </span>
                          <span className="text-[10px] font-mono text-muted-foreground">
                            ID: {p.patient_id.slice(0, 8)}
                          </span>
                        </div>
                        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                          <div>
                            <label
                              htmlFor={`edit-name-${p.patient_id}`}
                              className="block text-[11px] font-medium text-muted-foreground mb-1"
                            >
                              Full Name *
                            </label>
                            <input
                              id={`edit-name-${p.patient_id}`}
                              type="text"
                              required
                              value={editForm.name}
                              onChange={(e) =>
                                setEditForm((f) => ({ ...f, name: e.target.value }))
                              }
                              className="clinical-input text-xs py-1.5"
                            />
                          </div>
                          <div>
                            <label
                              htmlFor={`edit-code-${p.patient_id}`}
                              className="block text-[11px] font-medium text-muted-foreground mb-1"
                            >
                              Patient Code
                            </label>
                            <input
                              id={`edit-code-${p.patient_id}`}
                              type="text"
                              value={editForm.patient_code}
                              onChange={(e) =>
                                setEditForm((f) => ({ ...f, patient_code: e.target.value }))
                              }
                              className="clinical-input text-xs py-1.5 font-mono"
                            />
                          </div>
                          <div>
                            <label
                              htmlFor={`edit-gender-${p.patient_id}`}
                              className="block text-[11px] font-medium text-muted-foreground mb-1"
                            >
                              Gender
                            </label>
                            <select
                              id={`edit-gender-${p.patient_id}`}
                              value={editForm.gender}
                              onChange={(e) =>
                                setEditForm((f) => ({ ...f, gender: e.target.value }))
                              }
                              className="clinical-input text-xs py-1.5"
                            >
                              <option value="">Unspecified</option>
                              <option value="male">Male</option>
                              <option value="female">Female</option>
                              <option value="other">Other</option>
                            </select>
                          </div>
                          <div>
                            <label
                              htmlFor={`edit-dob-${p.patient_id}`}
                              className="block text-[11px] font-medium text-muted-foreground mb-1"
                            >
                              Date of Birth
                            </label>
                            <input
                              id={`edit-dob-${p.patient_id}`}
                              type="date"
                              value={editForm.date_of_birth}
                              onChange={(e) =>
                                setEditForm((f) => ({ ...f, date_of_birth: e.target.value }))
                              }
                              className="clinical-input text-xs py-1.5 font-mono"
                            />
                          </div>
                          <div>
                            <label
                              htmlFor={`edit-phone-${p.patient_id}`}
                              className="block text-[11px] font-medium text-muted-foreground mb-1"
                            >
                              Phone
                            </label>
                            <input
                              id={`edit-phone-${p.patient_id}`}
                              type="text"
                              value={editForm.phone}
                              onChange={(e) =>
                                setEditForm((f) => ({ ...f, phone: e.target.value }))
                              }
                              className="clinical-input text-xs py-1.5"
                            />
                          </div>
                          <div>
                            <label
                              htmlFor={`edit-addr-${p.patient_id}`}
                              className="block text-[11px] font-medium text-muted-foreground mb-1"
                            >
                              Address
                            </label>
                            <input
                              id={`edit-addr-${p.patient_id}`}
                              type="text"
                              value={editForm.address}
                              onChange={(e) =>
                                setEditForm((f) => ({ ...f, address: e.target.value }))
                              }
                              className="clinical-input text-xs py-1.5"
                            />
                          </div>
                        </div>
                        <div>
                          <label
                            htmlFor={`edit-hist-${p.patient_id}`}
                            className="block text-[11px] font-medium text-muted-foreground mb-1"
                          >
                            Medical History Notes
                          </label>
                          <textarea
                            id={`edit-hist-${p.patient_id}`}
                            rows={2}
                            value={editForm.medical_history}
                            onChange={(e) =>
                              setEditForm((f) => ({ ...f, medical_history: e.target.value }))
                            }
                            className="clinical-input text-xs py-1.5"
                          />
                        </div>
                        <div className="flex items-center justify-end gap-2">
                          <button
                            type="button"
                            onClick={() => setEditingPatientId(null)}
                            className="btn-secondary text-xs py-1.5 px-3"
                          >
                            Cancel
                          </button>
                          <button
                            type="submit"
                            disabled={updatePatient.isPending}
                            className="btn-primary text-xs py-1.5 px-3.5"
                          >
                            {updatePatient.isPending ? (
                              <>
                                <Loader2 size={13} className="animate-spin" /> Saving...
                              </>
                            ) : (
                              "Save Changes"
                            )}
                          </button>
                        </div>
                      </form>
                    ) : (
                      <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3">
                        <div className="space-y-1">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="text-sm font-semibold text-foreground">{p.name}</span>
                            <span className="rounded border border-border bg-background px-1.5 py-0.5 text-[10px] font-mono text-muted-foreground">
                              {p.patient_code}
                            </span>
                            {p.gender && (
                              <span className="rounded border border-border bg-background px-1.5 py-0.5 text-[10px] font-mono uppercase text-muted-foreground">
                                {p.gender}
                              </span>
                            )}
                          </div>
                          <p className="text-[11px] font-mono text-muted-foreground">
                            {[
                              p.date_of_birth ? `DOB: ${p.date_of_birth.slice(0, 10)}` : null,
                              p.phone ? `Phone: ${p.phone}` : null,
                              p.address ? `Address: ${p.address}` : null,
                            ]
                              .filter(Boolean)
                              .join(" · ") || "No additional contact metadata recorded"}
                          </p>
                          {p.medical_history && (
                            <p className="text-xs text-muted-foreground">
                              History: {p.medical_history}
                            </p>
                          )}
                        </div>

                        <div className="flex flex-wrap items-center gap-2 shrink-0">
                          {isConfirmingDelete ? (
                            <div className="flex items-center gap-2 rounded-lg border border-red-500/40 bg-red-950/25 px-3 py-1.5">
                              <span className="text-[11px] text-red-200">
                                Delete patient & linked assessments?
                              </span>
                              <button
                                type="button"
                                disabled={deletePatient.isPending}
                                onClick={() => handleConfirmDeletePatient(p.patient_id)}
                                className="rounded bg-red-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-red-500 disabled:opacity-50"
                              >
                                {deletePatient.isPending ? "Deleting..." : "Confirm Delete"}
                              </button>
                              <button
                                type="button"
                                onClick={() => setConfirmDeleteId(null)}
                                className="rounded border border-border bg-card px-2 py-1 text-[11px] text-muted-foreground hover:text-foreground"
                              >
                                Cancel
                              </button>
                            </div>
                          ) : (
                            <>
                              <button
                                type="button"
                                aria-label={`Edit patient ${p.name}`}
                                onClick={() => startEditingPatient(p)}
                                className="inline-flex items-center gap-1 rounded-md border border-border bg-card px-2.5 py-1.5 text-xs text-foreground hover:border-zinc-500"
                              >
                                <Edit3 size={12} />
                                Edit
                              </button>
                              <button
                                type="button"
                                aria-label={`Delete patient ${p.name}`}
                                onClick={() => {
                                  setEditingPatientId(null);
                                  setConfirmDeleteId(p.patient_id);
                                }}
                                className="inline-flex items-center gap-1 rounded-md border border-border bg-card px-2.5 py-1.5 text-xs text-muted-foreground hover:text-red-400 hover:border-red-500/40"
                              >
                                <Trash2 size={12} />
                                Delete
                              </button>
                            </>
                          )}
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {activeTab === "doctors" && (
        <div className="space-y-6">
          {/* Add Doctor Form */}
          <div className="surface-card p-5 space-y-4">
            <div className="flex items-start justify-between gap-3 border-b border-border pb-3">
              <div>
                <h2 className="text-sm font-semibold text-foreground flex items-center gap-2">
                  <UserPlus size={15} />
                  Add Doctor
                </h2>
                <p className="mt-0.5 text-xs text-muted-foreground">
                  Provision clinician credentials and assign an active clinical department. New
                  doctors confirm or choose from authorized departments on first sign-in.
                </p>
              </div>
            </div>

            {doctorValidationError && (
              <div
                role="alert"
                className="rounded-lg border border-red-500/40 bg-red-950/30 px-3 py-2 text-xs text-red-200"
              >
                {doctorValidationError}
              </div>
            )}

            {doctorSuccessMsg && (
              <div className="rounded-lg border border-emerald-500/40 bg-emerald-950/25 px-3 py-2 text-xs text-emerald-200">
                {doctorSuccessMsg}
              </div>
            )}

            <form onSubmit={handleCreateDoctor} className="space-y-4">
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
                <div>
                  <label htmlFor="doc-name" className="block text-xs font-medium mb-1">
                    Full Name
                  </label>
                  <input
                    id="doc-name"
                    type="text"
                    required
                    value={doctorForm.name}
                    onChange={(e) => setDoctorForm({ ...doctorForm, name: e.target.value })}
                    placeholder="Dr. Priya Nair"
                    className="clinical-input"
                  />
                </div>
                <div>
                  <label htmlFor="doc-email" className="block text-xs font-medium mb-1">
                    Email Address
                  </label>
                  <input
                    id="doc-email"
                    type="email"
                    required
                    value={doctorForm.email}
                    onChange={(e) => setDoctorForm({ ...doctorForm, email: e.target.value })}
                    placeholder="priya.nair@medixai.local"
                    className="clinical-input"
                  />
                </div>
                <div>
                  <label htmlFor="doc-dept" className="block text-xs font-medium mb-1">
                    Assigned Department
                  </label>
                  <select
                    id="doc-dept"
                    required
                    value={doctorForm.department}
                    onChange={(e) =>
                      setDoctorForm({ ...doctorForm, department: e.target.value })
                    }
                    className="clinical-input"
                  >
                    {enabledDepartments.map((dept) => (
                      <option key={dept} value={dept}>
                        {getSpecialtyMeta(dept).label}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label htmlFor="doc-reg" className="block text-xs font-medium mb-1">
                    Registration Number <span className="text-muted-foreground">(Optional)</span>
                  </label>
                  <input
                    id="doc-reg"
                    type="text"
                    value={doctorForm.registration_number}
                    onChange={(e) =>
                      setDoctorForm({ ...doctorForm, registration_number: e.target.value })
                    }
                    placeholder="MED-REG-1042"
                    className="clinical-input"
                  />
                </div>
                <div>
                  <label htmlFor="doc-password" className="block text-xs font-medium mb-1">
                    Initial Password
                  </label>
                  <PasswordInput
                    id="doc-password"
                    required
                    minLength={6}
                    value={doctorForm.password}
                    onChange={(e) =>
                      setDoctorForm({ ...doctorForm, password: e.target.value })
                    }
                    placeholder="Minimum 6 characters"
                    className="clinical-input"
                  />
                </div>
                <div>
                  <label htmlFor="doc-confirm-password" className="block text-xs font-medium mb-1">
                    Confirm Password
                  </label>
                  <PasswordInput
                    id="doc-confirm-password"
                    required
                    minLength={6}
                    value={doctorForm.confirmPassword}
                    onChange={(e) =>
                      setDoctorForm({ ...doctorForm, confirmPassword: e.target.value })
                    }
                    placeholder="Re-enter password"
                    className="clinical-input"
                  />
                </div>
                {enabledDepartments.length > 1 && (
                  <div>
                    <span className="block text-xs font-medium mb-1">
                      Additional Authorized Departments
                    </span>
                    <div className="flex flex-wrap gap-2 pt-1.5">
                      {enabledDepartments
                        .filter((d) => d !== doctorForm.department)
                        .map((dept) => (
                          <label
                            key={dept}
                            className="inline-flex items-center gap-1.5 rounded-md border border-border bg-background px-2.5 py-1 text-xs cursor-pointer"
                          >
                            <input
                              type="checkbox"
                              checked={doctorForm.additionalDepartments.includes(dept)}
                              onChange={() => toggleAdditionalDepartment(dept)}
                            />
                            <span>{getSpecialtyMeta(dept).label}</span>
                          </label>
                        ))}
                    </div>
                  </div>
                )}
              </div>

              <div className="flex items-center justify-end">
                <button
                  type="submit"
                  disabled={createDoctor.isPending}
                  className="btn-primary px-4 py-2 text-xs font-semibold"
                >
                  {createDoctor.isPending ? (
                    <>
                      <Loader2 size={14} className="animate-spin" />
                      Creating Doctor...
                    </>
                  ) : (
                    <>
                      <UserPlus size={14} />
                      Add Doctor Account
                    </>
                  )}
                </button>
              </div>
            </form>
          </div>

          {/* Doctor List */}
          <div className="space-y-3">
            <h3 className="text-xs font-mono uppercase tracking-wider text-muted-foreground">
              Registered Clinicians ({doctors.length})
            </h3>
            {loadingDoctors ? (
              <LoadingState text="Loading doctor accounts..." />
            ) : doctorsErr ? (
              <ErrorState
                title="Unable to load doctors"
                message={doctorsErrObj?.message || "Failed to load Admin doctors list."}
                onRetry={() => refetchDoctors()}
              />
            ) : doctors.length === 0 ? (
              <EmptyState title="No doctor accounts registered">
                Use the Add Doctor form above to create department-scoped doctor accounts.
              </EmptyState>
            ) : (
              <div className="space-y-2.5">
                {doctors.map((doc) => {
                  const deptLabel = doc.department
                    ? getSpecialtyMeta(doc.department).label
                    : "Unassigned";
                  const authList = doc.authorized_departments ?? [];
                  return (
                    <div
                      key={doc.user_id}
                      className="surface-card p-4 flex flex-wrap items-center justify-between gap-3"
                    >
                      <div className="space-y-1 min-w-0">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-sm font-semibold text-foreground">
                            {doc.name}
                          </span>
                          <span className="rounded border border-border bg-muted px-2 py-0.5 text-[10px] font-mono uppercase text-foreground">
                            {deptLabel}
                          </span>
                          <span
                            className={`rounded-full px-2 py-0.5 text-[10px] font-mono uppercase border ${
                              doc.is_active
                                ? "border-emerald-500/35 bg-emerald-950/30 text-emerald-300"
                                : "border-red-500/35 bg-red-950/30 text-red-300"
                            }`}
                          >
                            {doc.is_active ? "Active" : "Inactive"}
                          </span>
                          <span
                            className={`rounded-full px-2 py-0.5 text-[10px] font-mono border ${
                              doc.department_confirmed !== false
                                ? "border-border bg-card text-muted-foreground"
                                : "border-amber-500/40 bg-amber-950/30 text-amber-300"
                            }`}
                          >
                            {doc.department_confirmed !== false
                              ? "Department Confirmed"
                              : "Pending First Sign-In"}
                          </span>
                        </div>
                        <p className="text-xs font-mono text-muted-foreground">
                          {doc.email}
                          {doc.registration_number ? ` · Reg # ${doc.registration_number}` : ""}
                          {authList.length > 1
                            ? ` · Authorized: ${authList
                                .map((d) => getSpecialtyMeta(d).label)
                                .join(", ")}`
                            : ""}
                        </p>
                      </div>

                      <div className="flex items-center gap-2 shrink-0">
                        <button
                          type="button"
                          aria-label={`Change password for ${doc.name}`}
                          onClick={() => openResetPasswordModal(doc)}
                          className="btn-secondary px-3 py-1.5 text-xs"
                        >
                          <KeyRound size={12} />
                          Change Password
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      )}

      {activeTab === "assistants" && (
        <div className="space-y-6">
          {/* Add Assistant Form */}
          <div className="surface-card p-5 space-y-4">
            <div className="flex items-start justify-between gap-3 border-b border-border pb-3">
              <div>
                <h2 className="text-sm font-semibold text-foreground flex items-center gap-2">
                  <UserPlus size={15} />
                  Add Department Assistant
                </h2>
                <p className="mt-0.5 text-xs text-muted-foreground">
                  Create department-scoped assistant credentials for Patient Intake only. Assistants
                  cannot run clinical assessments or view other departments' patients.
                </p>
              </div>
            </div>

            {assistantErrorMsg && (
              <div
                role="alert"
                className="rounded-lg border border-red-500/40 bg-red-950/30 px-3 py-2 text-xs text-red-200"
              >
                {assistantErrorMsg}
              </div>
            )}

            {assistantSuccessMsg && (
              <div className="rounded-lg border border-emerald-500/40 bg-emerald-950/25 px-3 py-2 text-xs text-emerald-200">
                {assistantSuccessMsg}
              </div>
            )}

            <form onSubmit={handleCreateAssistant} className="space-y-4">
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
                <div>
                  <label htmlFor="asst-name" className="block text-xs font-medium mb-1">
                    Full Name
                  </label>
                  <input
                    id="asst-name"
                    type="text"
                    required
                    value={assistantForm.name}
                    onChange={(e) => setAssistantForm({ ...assistantForm, name: e.target.value })}
                    placeholder="Maya Intake"
                    className="clinical-input"
                  />
                </div>
                <div>
                  <label htmlFor="asst-email" className="block text-xs font-medium mb-1">
                    Email Address
                  </label>
                  <input
                    id="asst-email"
                    type="email"
                    required
                    value={assistantForm.email}
                    onChange={(e) => setAssistantForm({ ...assistantForm, email: e.target.value })}
                    placeholder="maya.intake@medixai.local"
                    className="clinical-input"
                  />
                </div>
                <div>
                  <label htmlFor="asst-dept" className="block text-xs font-medium mb-1">
                    Assigned Department
                  </label>
                  <select
                    id="asst-dept"
                    required
                    value={assistantForm.department}
                    onChange={(e) =>
                      setAssistantForm({ ...assistantForm, department: e.target.value })
                    }
                    className="clinical-input"
                  >
                    {enabledDepartments.map((dept) => (
                      <option key={dept} value={dept}>
                        {getSpecialtyMeta(dept).label}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label htmlFor="asst-reg" className="block text-xs font-medium mb-1">
                    Staff / ID Number <span className="text-muted-foreground">(Optional)</span>
                  </label>
                  <input
                    id="asst-reg"
                    type="text"
                    value={assistantForm.registration_number}
                    onChange={(e) =>
                      setAssistantForm({
                        ...assistantForm,
                        registration_number: e.target.value,
                      })
                    }
                    placeholder="AST-PULM-101"
                    className="clinical-input"
                  />
                </div>
                <div>
                  <label htmlFor="asst-password" className="block text-xs font-medium mb-1">
                    Initial Password
                  </label>
                  <PasswordInput
                    id="asst-password"
                    required
                    minLength={6}
                    value={assistantForm.password}
                    onChange={(e) =>
                      setAssistantForm({ ...assistantForm, password: e.target.value })
                    }
                    placeholder="Minimum 6 characters"
                    className="clinical-input"
                  />
                </div>
                <div>
                  <label htmlFor="asst-confirm-password" className="block text-xs font-medium mb-1">
                    Confirm Password
                  </label>
                  <PasswordInput
                    id="asst-confirm-password"
                    required
                    minLength={6}
                    value={assistantForm.confirmPassword}
                    onChange={(e) =>
                      setAssistantForm({ ...assistantForm, confirmPassword: e.target.value })
                    }
                    placeholder="Re-enter password"
                    className="clinical-input"
                  />
                </div>
              </div>

              <div className="flex items-center justify-end">
                <button
                  type="submit"
                  disabled={createAssistant.isPending}
                  className="btn-primary px-4 py-2 text-xs font-semibold"
                >
                  {createAssistant.isPending ? (
                    <>
                      <Loader2 size={14} className="animate-spin" />
                      Creating Assistant...
                    </>
                  ) : (
                    <>
                      <UserPlus size={14} />
                      Add Assistant Account
                    </>
                  )}
                </button>
              </div>
            </form>
          </div>

          {/* Existing Assistants & Department Reassignment */}
          <div className="space-y-3">
            <h3 className="text-xs font-mono uppercase tracking-wider text-muted-foreground">
              Registered Department Assistants ({assistants.length})
            </h3>
            {loadingAssistants ? (
              <LoadingState text="Loading department assistants..." />
            ) : assistantsErr ? (
              <ErrorState
                title="Unable to load assistants"
                message={assistantsErrObj?.message || "Failed to load Admin assistants list."}
                onRetry={() => refetchAssistants()}
              />
            ) : assistants.length === 0 ? (
              <EmptyState title="No department assistants registered yet">
                Use the Add Department Assistant form above to provision intake accounts and
                assign them to active departments.
              </EmptyState>
            ) : (
              <div className="space-y-2.5">
                {assistants.map((asst) => {
                  const currentDept = (asst.department ?? "cardiology").toLowerCase();
                  const deptLabel = getSpecialtyMeta(currentDept).label;
                  const draftDept = assistantDeptDrafts[asst.user_id] ?? currentDept;
                  return (
                    <div
                      key={asst.user_id}
                      data-testid={`assistant-row-${asst.email}`}
                      className="surface-card p-4 flex flex-wrap items-center justify-between gap-3"
                    >
                      <div className="space-y-1 min-w-0">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-sm font-semibold text-foreground">
                            {asst.name}
                          </span>
                          <span className="rounded border border-border bg-muted px-2 py-0.5 text-[10px] font-mono uppercase text-foreground">
                            {deptLabel}
                          </span>
                          <span
                            className={`rounded-full px-2 py-0.5 text-[10px] font-mono uppercase border ${
                              asst.is_active
                                ? "border-emerald-500/35 bg-emerald-950/30 text-emerald-300"
                                : "border-red-500/35 bg-red-950/30 text-red-300"
                            }`}
                          >
                            {asst.is_active ? "Active" : "Inactive"}
                          </span>
                        </div>
                        <p className="text-xs font-mono text-muted-foreground">
                          {asst.email}
                          {asst.registration_number ? ` · ID # ${asst.registration_number}` : ""}
                        </p>
                      </div>

                      <div className="flex items-center gap-2 shrink-0">
                        <select
                          aria-label={`Department assignment for ${asst.name}`}
                          value={draftDept}
                          onChange={(e) =>
                            setAssistantDeptDrafts((prev) => ({
                              ...prev,
                              [asst.user_id]: e.target.value,
                            }))
                          }
                          className="clinical-input w-40 py-1.5 text-xs"
                        >
                          {enabledDepartments.map((dept) => (
                            <option key={dept} value={dept}>
                              {getSpecialtyMeta(dept).label}
                            </option>
                          ))}
                        </select>
                        <button
                          type="button"
                          disabled={
                            assignAssistantDept.isPending || draftDept === currentDept
                          }
                          onClick={() =>
                            handleReassignAssistant(asst.user_id, asst.name, draftDept)
                          }
                          className="btn-secondary px-3 py-1.5 text-xs disabled:opacity-50"
                        >
                          {draftDept === currentDept ? "Assigned" : "Reassign Department"}
                        </button>
                        <button
                          type="button"
                          aria-label={`Change password for ${asst.name}`}
                          onClick={() => openResetPasswordModal(asst)}
                          className="btn-secondary px-3 py-1.5 text-xs"
                        >
                          <KeyRound size={12} />
                          Change Password
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      )}

      <ResetPasswordModal
        targetUser={resetTargetUser}
        isSubmitting={resetUserPassword.isPending}
        apiError={resetApiError}
        onClose={closeResetPasswordModal}
        onConfirmReset={handleConfirmPasswordReset}
      />
    </div>
  );
}
