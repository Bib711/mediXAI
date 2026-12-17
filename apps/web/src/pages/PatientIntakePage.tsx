import { useEffect, useMemo, useState } from "react";
import { Link, Navigate, useParams } from "react-router-dom";
import {
  CheckCircle2,
  ClipboardPlus,
  Edit3,
  FileCheck2,
  FileText,
  Loader2,
  Lock,
  Save,
  Search,
  Trash2,
  UserPlus,
  Users,
} from "lucide-react";
import { useAuth } from "../contexts/AuthContext";
import {
  useCreatePatient,
  useDeletePatientReport,
  useDocumentProfile,
  useExtractDocuments,
  usePatientReports,
  usePatients,
  useSavePatientExtractedReports,
  useSpecialtySchema,
  useUpdatePatient,
  useUploadPatientIntakeReport,
} from "../hooks/useApi";
import { getSpecialtyMeta } from "../lib/constants";
import { PageHeader } from "../components/common/PageHeader";
import { LoadingState } from "../components/common/LoadingState";
import { ErrorState } from "../components/common/ErrorState";
import { EmptyState } from "../components/common/EmptyState";
import { ReportUploadPanel } from "../components/prediction/ReportUploadPanel";
import { ExtractionReviewPanel } from "../components/prediction/ExtractionReviewPanel";
import { PulmonologyUploadPanel } from "../components/pulmonology/PulmonologyUploadPanel";
import {
  collectAdditionalFindings,
  collectAllExtractedFields,
  mergeProcessedBatches,
  recomputeConflicts,
  type FieldReviewDecision,
} from "../components/prediction/documentMerge";
import type { ExtractedField, Patient, ProcessedDocument } from "../api/types";

export function PatientIntakePage() {
  const { specialty: routeSpecialty } = useParams<{ specialty?: string }>();
  const { isAssistant, activeDepartment, refreshProfile } = useAuth();

  useEffect(() => {
    refreshProfile().catch(() => undefined);
  }, [refreshProfile]);

  const normalizedRoute = routeSpecialty?.trim().toLowerCase();
  const isDepartmentBlocked = Boolean(
    isAssistant && activeDepartment && normalizedRoute && normalizedRoute !== activeDepartment
  );

  const [search, setSearch] = useState("");
  const [saveBanner, setSaveBanner] = useState<string | null>(null);
  const [formError, setFormError] = useState<string | null>(null);
  const [intakeForm, setIntakeForm] = useState<{
    name: string;
    patient_code: string;
    gender: "male" | "female" | "other" | "";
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

  const [editingPatientId, setEditingPatientId] = useState<string | null>(null);
  const [editError, setEditError] = useState<string | null>(null);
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

  const [selectedPatient, setSelectedPatient] = useState<Patient | null>(null);
  const [uploadedDocuments, setUploadedDocuments] = useState<ProcessedDocument[]>([]);
  const [reviewDecisions, setReviewDecisions] = useState<Record<string, FieldReviewDecision>>({});
  const [reportSaveBanner, setReportSaveBanner] = useState<string | null>(null);
  const [reportError, setReportError] = useState<string | null>(null);

  const effectiveDept = activeDepartment ?? normalizedRoute ?? "";
  const isPulmonologyDept = effectiveDept === "pulmonology";

  const { data, isLoading, isError, error, refetch } = usePatients(search);
  const createPatient = useCreatePatient();
  const updatePatient = useUpdatePatient();
  const { data: documentProfile } = useDocumentProfile(
    effectiveDept,
    Boolean(effectiveDept && !isPulmonologyDept && !isDepartmentBlocked)
  );
  const { data: schema } = useSpecialtySchema(
    effectiveDept,
    Boolean(effectiveDept && !isPulmonologyDept && !isDepartmentBlocked)
  );
  const extractDocuments = useExtractDocuments(effectiveDept || "cardiology");
  const savePatientExtractedReports = useSavePatientExtractedReports();
  const uploadIntakeReport = useUploadPatientIntakeReport();
  const deletePatientReport = useDeletePatientReport();
  const {
    data: patientReportsRes,
    isLoading: loadingPatientReports,
  } = usePatientReports(
    selectedPatient?.patient_id,
    Boolean(selectedPatient && !isDepartmentBlocked)
  );

  const allExtractedFields = useMemo(
    () => collectAllExtractedFields(uploadedDocuments),
    [uploadedDocuments]
  );
  const additionalFindings = useMemo(
    () => collectAdditionalFindings(uploadedDocuments),
    [uploadedDocuments]
  );
  const docConflicts = useMemo(
    () => recomputeConflicts(uploadedDocuments),
    [uploadedDocuments]
  );

  const confirmedIntakeFields = useMemo(() => {
    const out: Record<string, unknown> = {};
    for (const field of allExtractedFields) {
      const dec = reviewDecisions[field.field_id];
      if (dec?.status === "accepted") {
        out[field.field_name] = field.normalized_value;
      } else if (dec?.status === "edited" && dec.editedValue !== undefined) {
        out[field.field_name] = dec.editedValue;
      }
    }
    return out;
  }, [allExtractedFields, reviewDecisions]);

  if (!normalizedRoute && isAssistant && activeDepartment) {
    return <Navigate to={`/intake/${activeDepartment}`} replace />;
  }

  const deptLabel = activeDepartment
    ? getSpecialtyMeta(activeDepartment).label
    : "Assigned Department";

  if (isDepartmentBlocked && activeDepartment) {
    const requestedLabel = getSpecialtyMeta(normalizedRoute ?? "").label;
    return (
      <div
        className="max-w-lg mx-auto surface-card p-6 space-y-3 my-8"
        data-testid="intake-department-blocked"
      >
        <div className="flex items-center gap-2.5 text-red-400">
          <Lock size={18} />
          <h2 className="text-sm font-semibold text-foreground">
            Department Access Restricted
          </h2>
        </div>
        <p className="text-xs text-muted-foreground leading-relaxed">
          Your assistant account is assigned exclusively to the{" "}
          <span className="font-semibold text-foreground">{deptLabel}</span> department and cannot
          manage patient intake for{" "}
          <span className="font-semibold text-foreground">{requestedLabel}</span>.
        </p>
        <div className="pt-1">
          <Link to={`/intake/${activeDepartment}`} className="btn-primary text-xs px-3.5 py-2">
            Open {deptLabel} Patient Intake
          </Link>
        </div>
      </div>
    );
  }

  const patients = data?.patients ?? [];
  const totalPatients = data?.total ?? patients.length;

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    setFormError(null);
    setSaveBanner(null);
    if (!intakeForm.name.trim()) {
      setFormError("Patient name or alias is required.");
      return;
    }
    try {
      const res = await createPatient.mutateAsync({
        name: intakeForm.name.trim(),
        patient_code: intakeForm.patient_code.trim() || undefined,
        gender: intakeForm.gender || undefined,
        date_of_birth: intakeForm.date_of_birth || undefined,
        phone: intakeForm.phone.trim() || undefined,
        address: intakeForm.address.trim() || undefined,
        medical_history: intakeForm.medical_history.trim() || undefined,
      });
      setSelectedPatient(res.data);
      setReportSaveBanner(null);
      setReportError(null);
      setSaveBanner(
        `Saved patient ${res.data.name} (${res.data.patient_code}) for ${deptLabel}. Selected for intake report upload below.`
      );
      setIntakeForm({
        name: "",
        patient_code: "",
        gender: "",
        date_of_birth: "",
        phone: "",
        address: "",
        medical_history: "",
      });
    } catch (err) {
      setFormError(err instanceof Error ? err.message : "Failed to save patient intake record.");
    }
  };

  const startEditing = (p: Patient) => {
    setEditError(null);
    setSaveBanner(null);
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

  const handleUpdate = async (e: React.FormEvent, patientId: string) => {
    e.preventDefault();
    setEditError(null);
    if (!editForm.name.trim()) {
      setEditError("Patient name is required.");
      return;
    }
    try {
      const res = await updatePatient.mutateAsync({
        id: patientId,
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
      if (selectedPatient?.patient_id === patientId) {
        setSelectedPatient(res.data);
      }
      setSaveBanner(
        `Updated intake record for ${res.data.name} (${res.data.patient_code}) in ${deptLabel}.`
      );
    } catch (err) {
      setEditError(err instanceof Error ? err.message : "Failed to update intake record.");
    }
  };

  const handleSelectPatient = (p: Patient) => {
    setSelectedPatient(p);
    setReportSaveBanner(null);
    setReportError(null);
  };

  const handleExtractFiles = async (files: File[]) => {
    setReportError(null);
    setReportSaveBanner(null);
    try {
      const res = await extractDocuments.mutateAsync(files);
      setUploadedDocuments((prev) => mergeProcessedBatches(prev, res.data));
    } catch {
      // Displayed via extractDocuments.error
    }
  };

  const handleAcceptField = (field: ExtractedField, overrideValue?: number | string) => {
    const isEdited = overrideValue !== undefined;
    setReviewDecisions((prev) => ({
      ...prev,
      [field.field_id]: {
        status: isEdited ? "edited" : "accepted",
        editedValue: overrideValue,
      },
    }));
  };

  const handleRejectField = (field: ExtractedField) => {
    setReviewDecisions((prev) => ({
      ...prev,
      [field.field_id]: { status: "rejected" },
    }));
  };

  const handleAcceptAllSafe = () => {
    const conflictNames = new Set(docConflicts.map((c) => c.field_name));
    const nextDecisions: Record<string, FieldReviewDecision> = { ...reviewDecisions };
    const claimedInPass = new Set<string>();

    for (const field of allExtractedFields) {
      if (field.validation_status === "out_of_range") continue;
      if (conflictNames.has(field.field_name)) continue;
      if (claimedInPass.has(field.field_name)) continue;
      const curStatus = nextDecisions[field.field_id]?.status ?? "pending";
      if (curStatus === "rejected" || curStatus === "accepted" || curStatus === "edited") {
        continue;
      }
      claimedInPass.add(field.field_name);
      nextDecisions[field.field_id] = { status: "accepted" };
    }
    setReviewDecisions(nextDecisions);
  };

  const handleResolveDocConflict = (fieldName: string, chosenFieldId: string) => {
    const conflict = docConflicts.find((c) => c.field_name === fieldName);
    if (!conflict) return;
    setReviewDecisions((prev) => {
      const next = { ...prev };
      for (const cand of conflict.candidates) {
        next[cand.field_id] = {
          status: cand.field_id === chosenFieldId ? "accepted" : "rejected",
        };
      }
      return next;
    });
  };

  const handleRemoveDocument = (documentId: string) => {
    const removedDoc = uploadedDocuments.find((d) => d.document_id === documentId);
    const remainingDocs = uploadedDocuments.filter((d) => d.document_id !== documentId);
    setUploadedDocuments(remainingDocs);
    if (removedDoc) {
      const remainingFieldIds = new Set(
        remainingDocs.flatMap((d) => d.extracted_fields.map((f) => f.field_id))
      );
      setReviewDecisions((prev) => {
        const next: Record<string, FieldReviewDecision> = {};
        for (const [k, v] of Object.entries(prev)) {
          if (remainingFieldIds.has(k)) {
            next[k] = v;
          }
        }
        return next;
      });
    }
  };

  const handleClearAllDocuments = () => {
    setUploadedDocuments([]);
    setReviewDecisions({});
    extractDocuments.reset();
    setReportError(null);
    setReportSaveBanner(null);
  };

  const handleRegisterDetectedPatient = async (details: {
    name: string;
    patientCode?: string;
    dateOfBirth?: string;
    gender?: "male" | "female";
  }) => {
    setReportError(null);
    try {
      const res = await createPatient.mutateAsync({
        name: details.name,
        patient_code: details.patientCode || undefined,
        date_of_birth: details.dateOfBirth || undefined,
        gender: details.gender || undefined,
      });
      setSelectedPatient(res.data);
      setSaveBanner(
        `Registered patient ${res.data.name} (${res.data.patient_code}) from uploaded report.`
      );
    } catch (err) {
      setReportError(err instanceof Error ? err.message : "Unable to register detected patient.");
    }
  };

  const handleSaveExtractedReportsToPatient = async () => {
    if (!selectedPatient || uploadedDocuments.length === 0) return;
    setReportError(null);
    setReportSaveBanner(null);
    try {
      await savePatientExtractedReports.mutateAsync({
        patientId: selectedPatient.patient_id,
        body: {
          specialty: effectiveDept || "cardiology",
          documents: uploadedDocuments,
          confirmed_fields: confirmedIntakeFields,
        },
      });
      const confirmedCount = Object.keys(confirmedIntakeFields).length;
      setReportSaveBanner(
        `Saved ${uploadedDocuments.length} report(s) and ${confirmedCount} reviewed field(s) to ${selectedPatient.name} (${selectedPatient.patient_code}). Available to ${deptLabel} doctors.`
      );
      setUploadedDocuments([]);
      setReviewDecisions({});
      extractDocuments.reset();
    } catch (err) {
      setReportError(
        err instanceof Error ? err.message : "Failed to save intake reports to patient."
      );
    }
  };

  const handleUploadPulmonologyIntakeScan = async (
    file: File,
    symptoms: Record<string, string> = {}
  ) => {
    if (!selectedPatient) {
      setReportError("Please select or register a patient before uploading a chest X-ray.");
      return;
    }
    setReportError(null);
    setReportSaveBanner(null);
    try {
      await uploadIntakeReport.mutateAsync({
        patientId: selectedPatient.patient_id,
        file,
        symptoms,
      });
      setReportSaveBanner(
        `Attached chest X-ray "${file.name}" to ${selectedPatient.name} (${selectedPatient.patient_code}) without running assessment. Ready for ${deptLabel} doctor.`
      );
    } catch (err) {
      setReportError(
        err instanceof Error ? err.message : "Failed to upload chest X-ray to patient intake."
      );
    }
  };

  const savedReports = patientReportsRes?.data ?? [];

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow={`${deptLabel} Department · Patient Intake Only`}
        title={`${deptLabel} Patient Intake`}
        description={`Register synthetic or de-identified patients and update intake details for ${deptLabel}. Records created here appear in ${deptLabel} doctors' patient selector; AI risk assessments and sign-off remain restricted to doctors.`}
      />

      {saveBanner && (
        <div
          role="status"
          className="flex items-center gap-2.5 rounded-xl border border-emerald-500/40 bg-emerald-950/25 px-4 py-3 text-xs text-emerald-200"
        >
          <CheckCircle2 size={15} className="shrink-0 text-emerald-400" />
          <span>{saveBanner}</span>
        </div>
      )}

      {/* New Patient Intake Form */}
      <div className="surface-card p-5 space-y-4">
        <div className="flex items-center justify-between gap-3 border-b border-border pb-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-border bg-muted text-foreground">
              <ClipboardPlus size={15} />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-foreground">
                New Patient Intake ({deptLabel})
              </h2>
              <p className="text-xs text-muted-foreground">
                Use fictional / de-identified patient identifiers only.
              </p>
            </div>
          </div>
          <span className="rounded-md border border-border bg-background px-2.5 py-1 text-[10px] font-mono uppercase text-muted-foreground">
            Department: {deptLabel}
          </span>
        </div>

        {formError && (
          <div
            role="alert"
            className="rounded-lg border border-red-500/40 bg-red-950/30 px-3 py-2 text-xs text-red-200"
          >
            {formError}
          </div>
        )}

        <form onSubmit={handleCreate} className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
            <div>
              <label htmlFor="intake-name" className="block text-xs font-medium mb-1">
                Patient Name / Alias *
              </label>
              <input
                id="intake-name"
                type="text"
                required
                value={intakeForm.name}
                onChange={(e) => setIntakeForm({ ...intakeForm, name: e.target.value })}
                placeholder="e.g., Fictional Intake Patient"
                className="clinical-input"
              />
            </div>

            <div>
              <label htmlFor="intake-code" className="block text-xs font-medium mb-1">
                Patient Code <span className="text-muted-foreground">(Optional)</span>
              </label>
              <input
                id="intake-code"
                type="text"
                value={intakeForm.patient_code}
                onChange={(e) => setIntakeForm({ ...intakeForm, patient_code: e.target.value })}
                placeholder="Auto-generated if blank"
                className="clinical-input"
              />
            </div>

            <div>
              <label htmlFor="intake-gender" className="block text-xs font-medium mb-1">
                Sex / Gender
              </label>
              <select
                id="intake-gender"
                value={intakeForm.gender}
                onChange={(e) =>
                  setIntakeForm({
                    ...intakeForm,
                    gender: e.target.value as "male" | "female" | "other" | "",
                  })
                }
                className="clinical-input"
              >
                <option value="">Unspecified</option>
                <option value="male">Male</option>
                <option value="female">Female</option>
                <option value="other">Other</option>
              </select>
            </div>

            <div>
              <label htmlFor="intake-dob" className="block text-xs font-medium mb-1">
                Date of Birth
              </label>
              <input
                id="intake-dob"
                type="date"
                value={intakeForm.date_of_birth}
                onChange={(e) => setIntakeForm({ ...intakeForm, date_of_birth: e.target.value })}
                className="clinical-input"
              />
            </div>

            <div>
              <label htmlFor="intake-phone" className="block text-xs font-medium mb-1">
                Phone <span className="text-muted-foreground">(Optional)</span>
              </label>
              <input
                id="intake-phone"
                type="text"
                value={intakeForm.phone}
                onChange={(e) => setIntakeForm({ ...intakeForm, phone: e.target.value })}
                placeholder="555-0100"
                className="clinical-input"
              />
            </div>

            <div>
              <label htmlFor="intake-address" className="block text-xs font-medium mb-1">
                Ward / Address <span className="text-muted-foreground">(Optional)</span>
              </label>
              <input
                id="intake-address"
                type="text"
                value={intakeForm.address}
                onChange={(e) => setIntakeForm({ ...intakeForm, address: e.target.value })}
                placeholder="Intake Desk B"
                className="clinical-input"
              />
            </div>
          </div>

          <div>
            <label htmlFor="intake-history" className="block text-xs font-medium mb-1">
              Intake Notes / Brief Medical History
            </label>
            <input
              id="intake-history"
              type="text"
              value={intakeForm.medical_history}
              onChange={(e) => setIntakeForm({ ...intakeForm, medical_history: e.target.value })}
              placeholder="e.g., Persistent dry cough for 2 weeks, routine screening referral"
              className="clinical-input"
            />
          </div>

          <div className="flex justify-end">
            <button
              type="submit"
              disabled={createPatient.isPending}
              className="btn-primary px-4 py-2 text-xs font-semibold"
            >
              {createPatient.isPending ? (
                <>
                  <Loader2 size={14} className="animate-spin" />
                  Saving Patient...
                </>
              ) : (
                <>
                  <UserPlus size={14} />
                  Save Patient Intake Record
                </>
              )}
            </button>
          </div>
        </form>
      </div>

      {/* Department Patient Directory & Edit Intake */}
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Users size={15} className="text-muted-foreground" />
            <h3 className="text-xs font-mono uppercase tracking-wider text-muted-foreground">
              {deptLabel} Patients ({totalPatients})
            </h3>
          </div>
          <div className="relative w-full sm:w-80">
            <Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2 text-muted-foreground" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder={`Search ${deptLabel} patients...`}
              aria-label="Search department patients"
              className="clinical-input pl-9"
            />
          </div>
        </div>

        {isLoading ? (
          <LoadingState text={`Loading ${deptLabel} patient intake records...`} />
        ) : isError ? (
          <ErrorState
            title="Unable to load department patients"
            message={error.message}
            onRetry={() => refetch()}
          />
        ) : patients.length === 0 ? (
          <EmptyState title={`No patients registered for ${deptLabel} yet`}>
            Use the New Patient Intake form above to register a patient record for {deptLabel}{" "}
            clinicians.
          </EmptyState>
        ) : (
          <div className="space-y-2.5" data-testid="intake-patients-list">
            {patients.map((p) => {
              const isEditing = editingPatientId === p.patient_id;
              return (
                <div key={p.patient_id} className="surface-card p-4 space-y-3">
                  {isEditing ? (
                    <form onSubmit={(e) => handleUpdate(e, p.patient_id)} className="space-y-3">
                      {editError && (
                        <div
                          role="alert"
                          className="rounded-lg border border-red-500/40 bg-red-950/30 px-3 py-2 text-xs text-red-200"
                        >
                          {editError}
                        </div>
                      )}
                      <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                        <div>
                          <label
                            htmlFor={`edit-name-${p.patient_id}`}
                            className="block text-[11px] text-muted-foreground mb-1"
                          >
                            Patient Name *
                          </label>
                          <input
                            id={`edit-name-${p.patient_id}`}
                            type="text"
                            required
                            value={editForm.name}
                            onChange={(e) => setEditForm({ ...editForm, name: e.target.value })}
                            className="clinical-input"
                          />
                        </div>
                        <div>
                          <label
                            htmlFor={`edit-code-${p.patient_id}`}
                            className="block text-[11px] text-muted-foreground mb-1"
                          >
                            Patient Code
                          </label>
                          <input
                            id={`edit-code-${p.patient_id}`}
                            type="text"
                            value={editForm.patient_code}
                            onChange={(e) =>
                              setEditForm({ ...editForm, patient_code: e.target.value })
                            }
                            className="clinical-input"
                          />
                        </div>
                        <div>
                          <label
                            htmlFor={`edit-gender-${p.patient_id}`}
                            className="block text-[11px] text-muted-foreground mb-1"
                          >
                            Sex / Gender
                          </label>
                          <select
                            id={`edit-gender-${p.patient_id}`}
                            value={editForm.gender}
                            onChange={(e) => setEditForm({ ...editForm, gender: e.target.value })}
                            className="clinical-input"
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
                            className="block text-[11px] text-muted-foreground mb-1"
                          >
                            Date of Birth
                          </label>
                          <input
                            id={`edit-dob-${p.patient_id}`}
                            type="date"
                            value={editForm.date_of_birth}
                            onChange={(e) =>
                              setEditForm({ ...editForm, date_of_birth: e.target.value })
                            }
                            className="clinical-input"
                          />
                        </div>
                        <div>
                          <label
                            htmlFor={`edit-phone-${p.patient_id}`}
                            className="block text-[11px] text-muted-foreground mb-1"
                          >
                            Phone
                          </label>
                          <input
                            id={`edit-phone-${p.patient_id}`}
                            type="text"
                            value={editForm.phone}
                            onChange={(e) => setEditForm({ ...editForm, phone: e.target.value })}
                            className="clinical-input"
                          />
                        </div>
                        <div>
                          <label
                            htmlFor={`edit-address-${p.patient_id}`}
                            className="block text-[11px] text-muted-foreground mb-1"
                          >
                            Ward / Address
                          </label>
                          <input
                            id={`edit-address-${p.patient_id}`}
                            type="text"
                            value={editForm.address}
                            onChange={(e) => setEditForm({ ...editForm, address: e.target.value })}
                            className="clinical-input"
                          />
                        </div>
                      </div>
                      <div>
                        <label
                          htmlFor={`edit-history-${p.patient_id}`}
                          className="block text-[11px] text-muted-foreground mb-1"
                        >
                          Intake Notes / Medical History
                        </label>
                        <input
                          id={`edit-history-${p.patient_id}`}
                          type="text"
                          value={editForm.medical_history}
                          onChange={(e) =>
                            setEditForm({ ...editForm, medical_history: e.target.value })
                          }
                          className="clinical-input"
                        />
                      </div>
                      <div className="flex items-center justify-end gap-2">
                        <button
                          type="button"
                          onClick={() => setEditingPatientId(null)}
                          className="btn-secondary px-3 py-1.5 text-xs"
                        >
                          Cancel
                        </button>
                        <button
                          type="submit"
                          disabled={updatePatient.isPending}
                          className="btn-primary px-3 py-1.5 text-xs"
                        >
                          {updatePatient.isPending ? "Saving..." : "Save Intake Changes"}
                        </button>
                      </div>
                    </form>
                  ) : (
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div className="space-y-1 min-w-0">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-sm font-semibold text-foreground">{p.name}</span>
                          <span className="rounded border border-border bg-muted px-2 py-0.5 text-[10px] font-mono text-foreground">
                            {p.patient_code}
                          </span>
                          <span className="rounded border border-border bg-background px-2 py-0.5 text-[10px] font-mono uppercase text-muted-foreground">
                            {p.department ?? activeDepartment}
                          </span>
                        </div>
                        <p className="text-xs font-mono text-muted-foreground">
                          {[
                            p.gender ? `Sex: ${p.gender}` : null,
                            p.date_of_birth ? `DOB: ${p.date_of_birth.slice(0, 10)}` : null,
                            p.phone ? `Tel: ${p.phone}` : null,
                            p.address ? `Ward: ${p.address}` : null,
                          ]
                            .filter(Boolean)
                            .join(" · ") || "Demographics not entered yet"}
                        </p>
                        {p.medical_history && (
                          <p className="text-xs text-muted-foreground">
                            Intake Notes: {p.medical_history}
                          </p>
                        )}
                      </div>
                      <div className="flex flex-wrap items-center gap-2 shrink-0">
                        <button
                          type="button"
                          aria-label={`Select for reports ${p.name}`}
                          onClick={() => handleSelectPatient(p)}
                          className={`px-3 py-1.5 text-xs rounded-lg border font-medium transition-colors ${
                            selectedPatient?.patient_id === p.patient_id
                              ? "border-emerald-500/60 bg-emerald-950/30 text-emerald-300"
                              : "border-border bg-card text-foreground hover:bg-muted"
                          }`}
                        >
                          {selectedPatient?.patient_id === p.patient_id
                            ? "Selected for Intake Reports"
                            : "Select for Reports"}
                        </button>
                        <button
                          type="button"
                          aria-label={`Update intake ${p.name}`}
                          onClick={() => startEditing(p)}
                          className="btn-secondary px-3 py-1.5 text-xs shrink-0"
                        >
                          <Edit3 size={12} />
                          Update Intake
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Patient Intake Report Upload & Extracted Field Review */}
      <div className="space-y-4 pt-2" data-testid="intake-reports-section">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border pb-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-border bg-muted text-foreground">
              <FileText size={15} />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-foreground">
                Intake Report Upload & Review ({deptLabel})
              </h2>
              <p className="text-xs text-muted-foreground">
                {selectedPatient
                  ? `Active intake patient: ${selectedPatient.name} (${selectedPatient.patient_code})`
                  : "Select an existing patient above or register a new patient to attach reports."}
              </p>
            </div>
          </div>
          {selectedPatient && (
            <span className="rounded-md border border-emerald-500/35 bg-emerald-950/25 px-2.5 py-1 text-[11px] font-mono text-emerald-300">
              Patient Selected: {selectedPatient.patient_code}
            </span>
          )}
        </div>

        {reportSaveBanner && (
          <div
            role="status"
            className="flex items-center gap-2.5 rounded-xl border border-emerald-500/40 bg-emerald-950/25 px-4 py-3 text-xs text-emerald-200"
          >
            <CheckCircle2 size={15} className="shrink-0 text-emerald-400" />
            <span>{reportSaveBanner}</span>
          </div>
        )}

        {reportError && (
          <div
            role="alert"
            className="rounded-lg border border-red-500/40 bg-red-950/30 px-3 py-2 text-xs text-red-200"
          >
            {reportError}
          </div>
        )}

        {isPulmonologyDept ? (
          <PulmonologyUploadPanel
            mode="intake"
            isSubmitting={uploadIntakeReport.isPending}
            isSavingIntake={uploadIntakeReport.isPending}
            serverError={reportError}
            intakeSuccessMessage={null}
            onSubmitFile={handleUploadPulmonologyIntakeScan}
            onSaveToIntake={handleUploadPulmonologyIntakeScan}
            onClearAll={() => {
              setReportError(null);
            }}
          />
        ) : (
          <>
            <ReportUploadPanel
              specialtyLabel={deptLabel}
              profile={documentProfile}
              documents={uploadedDocuments}
              isExtracting={extractDocuments.isPending}
              extractError={extractDocuments.isError ? extractDocuments.error.message : null}
              onExtractFiles={handleExtractFiles}
              onRemoveDocument={handleRemoveDocument}
              onClearAllDocuments={handleClearAllDocuments}
            />

            <ExtractionReviewPanel
              schema={schema}
              extractedFields={allExtractedFields}
              additionalFindings={additionalFindings}
              conflicts={docConflicts}
              manualConflicts={[]}
              decisions={reviewDecisions}
              onAcceptField={handleAcceptField}
              onRejectField={handleRejectField}
              onAcceptAllSafe={handleAcceptAllSafe}
              onResolveDocConflict={handleResolveDocConflict}
              onKeepManualConflict={() => undefined}
              onUseExtractedForManualConflict={handleAcceptField}
              hasSelectedPatient={!!selectedPatient}
              isRegisteringPatient={createPatient.isPending}
              onRegisterDetectedPatient={handleRegisterDetectedPatient}
            />

            {uploadedDocuments.length > 0 && (
              <div className="surface-card p-4 flex flex-wrap items-center justify-between gap-3">
                <div className="text-xs text-muted-foreground">
                  {selectedPatient ? (
                    <span>
                      Ready to save{" "}
                      <span className="font-semibold text-foreground">
                        {uploadedDocuments.length} report(s)
                      </span>{" "}
                      and{" "}
                      <span className="font-semibold text-foreground">
                        {Object.keys(confirmedIntakeFields).length} confirmed field(s)
                      </span>{" "}
                      to <span className="font-semibold text-foreground">{selectedPatient.name}</span>.
                    </span>
                  ) : (
                    <span>
                      Select a patient in the directory above (or click Register & Select Patient) to save these reports.
                    </span>
                  )}
                </div>
                <button
                  type="button"
                  disabled={!selectedPatient || savePatientExtractedReports.isPending}
                  onClick={handleSaveExtractedReportsToPatient}
                  className="btn-primary px-4 py-2 text-xs font-semibold"
                >
                  {savePatientExtractedReports.isPending ? (
                    <>
                      <Loader2 size={14} className="animate-spin" />
                      Saving to Patient...
                    </>
                  ) : (
                    <>
                      <Save size={14} />
                      Save Reports & Fields to Intake
                    </>
                  )}
                </button>
              </div>
            )}
          </>
        )}

        {selectedPatient && (
          <div className="surface-card p-4 space-y-3" data-testid="saved-intake-reports">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <FileCheck2 size={15} className="text-emerald-400" />
                <h3 className="text-xs font-semibold uppercase tracking-wider text-foreground">
                  Saved Intake Reports for {selectedPatient.name} ({savedReports.length})
                </h3>
              </div>
              <span className="text-[11px] font-mono text-muted-foreground">
                Shared with {deptLabel} Doctors
              </span>
            </div>

            {loadingPatientReports ? (
              <LoadingState text="Loading attached intake reports..." />
            ) : savedReports.length === 0 ? (
              <p className="text-xs text-muted-foreground">
                No intake reports saved for this patient yet.
              </p>
            ) : (
              <div className="space-y-2">
                {savedReports.map((rep) => {
                  const fieldEntries = Object.entries(rep.confirmed_fields ?? {}).filter(
                    ([k]) => k !== "symptoms"
                  );
                  const savedSymptoms =
                    (rep.confirmed_fields?.symptoms as Record<string, string> | undefined) ?? {};
                  const symptomEntries = Object.entries(savedSymptoms);
                  return (
                    <div
                      key={rep.report_id}
                      className="rounded-lg border border-border bg-background p-3 flex flex-wrap items-start justify-between gap-3"
                    >
                      <div className="space-y-1 min-w-0">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-xs font-semibold text-foreground">
                            {rep.filename}
                          </span>
                          <span className="rounded border border-emerald-500/35 bg-emerald-950/30 px-1.5 py-0.5 text-[10px] font-mono text-emerald-300">
                            {rep.category_label ?? rep.report_kind}
                          </span>
                          <span className="rounded border border-border bg-card px-1.5 py-0.5 text-[10px] font-mono text-muted-foreground">
                            Attached · Pending Doctor Assessment
                          </span>
                        </div>
                        {fieldEntries.length > 0 && (
                          <p className="text-[11px] font-mono text-muted-foreground">
                            Confirmed Intake Fields:{" "}
                            {fieldEntries.map(([k, v]) => `${k}=${String(v)}`).join(", ")}
                          </p>
                        )}
                        {symptomEntries.length > 0 && (
                          <p className="text-[11px] font-mono text-muted-foreground">
                            Symptoms:{" "}
                            {symptomEntries.map(([k, v]) => `${k}: ${v}`).join(", ")}
                          </p>
                        )}
                      </div>
                      <button
                        type="button"
                        aria-label={`Remove saved report ${rep.filename}`}
                        disabled={deletePatientReport.isPending}
                        onClick={() =>
                          deletePatientReport.mutate({
                            patientId: selectedPatient.patient_id,
                            reportId: rep.report_id,
                          })
                        }
                        className="text-xs text-muted-foreground hover:text-red-400 inline-flex items-center gap-1"
                      >
                        <Trash2 size={12} /> Remove
                      </button>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
