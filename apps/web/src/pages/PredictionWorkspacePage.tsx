import { useEffect, useMemo, useRef, useState } from "react";
import { Link, Navigate, useNavigate, useParams } from "react-router-dom";
import {
  Activity,
  ArrowRight,
  CheckCircle2,
  FileCheck2,
  FileText,
  Loader2,
  Lock,
  Sparkles,
} from "lucide-react";
import * as api from "../api/client";
import {
  useCardiologyEcgMetadata,
  useCreatePatient,
  useCreatePrediction,
  useDocumentProfile,
  useExtractDocuments,
  useGenerateReport,
  usePatientReports,
  usePredictCardiologyEcg,
  usePredictOsteologyImage,
  usePredictPulmonologyImage,
  useReconcileCardiology,
  useSpecialties,
  useSpecialtyMetadata,
  useSpecialtySchema,
  useSubmitOsteologyFeedback,
  useSubmitPulmonologyFeedback,
  useUploadPatientIntakeReport,
} from "../hooks/useApi";
import { LoadingState } from "../components/common/LoadingState";
import { ErrorState } from "../components/common/ErrorState";
import { EmptyState } from "../components/common/EmptyState";
import { SpecialtyIcon } from "../components/common/SpecialtyIcon";
import { PatientSelector } from "../components/patient/PatientSelector";
import { SchemaForm, type SchemaExternalPatch } from "../components/prediction/SchemaForm";
import { ReportUploadPanel } from "../components/prediction/ReportUploadPanel";
import { ExtractionReviewPanel } from "../components/prediction/ExtractionReviewPanel";
import {
  collectAdditionalFindings,
  collectAllExtractedFields,
  detectManualConflicts,
  mergeProcessedBatches,
  recomputeConflicts,
  type FieldReviewDecision,
  type FieldSource,
} from "../components/prediction/documentMerge";
import { PredictionResultCard } from "../components/prediction/PredictionResultCard";
import { ExplanationView } from "../components/prediction/ExplanationView";
import { FeedbackForm } from "../components/prediction/FeedbackForm";
import {
  PulmonologyUploadPanel,
  type PreloadedPulmonologyIntakeFile,
} from "../components/pulmonology/PulmonologyUploadPanel";
import { PulmonologyResultsPanel } from "../components/pulmonology/PulmonologyResultsPanel";
import { EcgAnalysisPanel } from "../components/cardiology/EcgAnalysisPanel";
import { ReconciliationPanel } from "../components/cardiology/ReconciliationPanel";
import { OsteologyUploadPanel } from "../components/osteology/OsteologyUploadPanel";
import { OsteologyResultsPanel } from "../components/osteology/OsteologyResultsPanel";
import {
  clearStoredReviewerSession,
  createPulmonologyDemoSession,
  getStoredReviewerSession,
  isReviewerExplicitlySignedOut,
  setStoredReviewerSession,
} from "../api/pulmonologyReview";
import { getSpecialtyMeta } from "../lib/constants";
import { useAuth } from "../contexts/AuthContext";
import type {
  EcgPredictionData,
  ExtractedField,
  OsteologyFeedbackData,
  OsteologyFeedbackRequest,
  OsteologyPredictionData,
  OsteologyTaskId,
  Patient,
  PredictionResponseData,
  ProcessedDocument,
  PulmonologyFeedbackData,
  PulmonologyFeedbackRequest,
  PulmonologyPredictionData,
  ReconciliationResult,
  ReviewerSession,
} from "../api/types";

export function PredictionWorkspacePage() {
  const { specialty: routeSpecialty } = useParams<{ specialty?: string }>();
  const navigate = useNavigate();
  const { user, token, logout, isDoctor, activeDepartment } = useAuth();

  const normalizedRouteSpecialty = routeSpecialty?.trim().toLowerCase();
  const isDepartmentBlocked = Boolean(
    isDoctor &&
      activeDepartment &&
      normalizedRouteSpecialty &&
      normalizedRouteSpecialty !== activeDepartment
  );

  const { data: specialties, isLoading: loadingSpecs } = useSpecialties();
  const allSpecialties = specialties ?? [];
  const activeSpecialties = allSpecialties.filter((s) => s.status === "active");
  const firstActiveName = activeDepartment ?? activeSpecialties[0]?.name ?? "";

  const [selectedSpecialty, setSelectedSpecialty] = useState<string>(
    normalizedRouteSpecialty ?? activeDepartment ?? "cardiology"
  );
  const [selectedPatient, setSelectedPatient] = useState<Patient | null>(null);
  const [latestResult, setLatestResult] = useState<{
    data: PredictionResponseData;
    processingTime?: number | null;
    cached?: boolean;
  } | null>(null);

  useEffect(() => {
    if (normalizedRouteSpecialty) {
      setSelectedSpecialty(normalizedRouteSpecialty);
    } else if (activeDepartment) {
      setSelectedSpecialty(activeDepartment);
    } else if (
      firstActiveName &&
      !activeSpecialties.some((s) => s.name === selectedSpecialty)
    ) {
      setSelectedSpecialty(firstActiveName);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [normalizedRouteSpecialty, activeDepartment, firstActiveName]);

  if (!normalizedRouteSpecialty && isDoctor && activeDepartment) {
    return <Navigate to={`/predict/${activeDepartment}`} replace />;
  }

  const isPulmonology = selectedSpecialty === "pulmonology";
  const isCardiology = selectedSpecialty === "cardiology";
  const isOsteology = selectedSpecialty === "osteology";
  const isImageSpecialty = isPulmonology || isOsteology;
  const selectedSpecInfo = allSpecialties.find((s) => s.name === selectedSpecialty);
  const [cardiologyTab, setCardiologyTab] = useState<"clinical" | "ecg">("clinical");
  const [ecgResult, setEcgResult] = useState<EcgPredictionData | null>(null);
  const [reconciliation, setReconciliation] = useState<ReconciliationResult | null>(null);
  const isPulmonologyDemoActive =
    isPulmonology &&
    selectedSpecInfo?.status === "active" &&
    selectedSpecInfo?.demo_enabled !== false;
  const isOsteologyDemoActive =
    isOsteology &&
    selectedSpecInfo?.status === "active" &&
    selectedSpecInfo?.demo_enabled !== false;

  const [osteologyTask, setOsteologyTask] = useState<OsteologyTaskId>("fracture");
  const [osteologyResult, setOsteologyResult] = useState<{
    data: OsteologyPredictionData;
    processingTime?: number | null;
  } | null>(null);
  const [osteologyReview, setOsteologyReview] = useState<OsteologyFeedbackData | null>(null);
  const [pulmonologyResult, setPulmonologyResult] = useState<{
    data: PulmonologyPredictionData;
    processingTime?: number | null;
  } | null>(null);
  const [pulmonologyReview, setPulmonologyReview] = useState<PulmonologyFeedbackData | null>(null);
  const [reviewerSession, setReviewerSession] = useState<ReviewerSession | null>(() => {
    if (token && user) {
      return {
        token,
        user: {
          user_id: user.user_id,
          name: user.name,
          email: user.email,
          role: user.role,
          department: user.department ?? null,
          authorized_departments: user.authorized_departments ?? null,
          department_confirmed: user.department_confirmed ?? true,
          registration_number: user.registration_number ?? null,
        },
      };
    }
    return getStoredReviewerSession();
  });

  useEffect(() => {
    if (token && user) {
      setReviewerSession({
        token,
        user: {
          user_id: user.user_id,
          name: user.name,
          email: user.email,
          role: user.role,
          department: user.department ?? null,
          authorized_departments: user.authorized_departments ?? null,
          department_confirmed: user.department_confirmed ?? true,
          registration_number: user.registration_number ?? null,
        },
      });
    }
  }, [token, user]);

  const {
    data: schema,
    isLoading: loadingSchema,
    isError: schemaError,
    error: schemaErr,
    refetch: refetchSchema,
  } = useSpecialtySchema(selectedSpecialty, !isImageSpecialty && !isDepartmentBlocked);

  const { data: metadata } = useSpecialtyMetadata(
    selectedSpecialty,
    !isDepartmentBlocked
  );
  const { data: documentProfile } = useDocumentProfile(
    selectedSpecialty,
    !isImageSpecialty && !isDepartmentBlocked
  );

  const createPrediction = useCreatePrediction();
  const createPatient = useCreatePatient();
  const generateReport = useGenerateReport();
  const extractDocuments = useExtractDocuments(selectedSpecialty);
  const predictOsteologyImage = usePredictOsteologyImage();
  const submitOsteologyFeedback = useSubmitOsteologyFeedback();
  const predictPulmonologyImage = usePredictPulmonologyImage();
  const submitPulmonologyFeedback = useSubmitPulmonologyFeedback();
  const uploadIntakeReport = useUploadPatientIntakeReport();
  const { data: ecgMetadata } = useCardiologyEcgMetadata(isCardiology && !isDepartmentBlocked);
  const predictCardiologyEcg = usePredictCardiologyEcg();
  const reconcileCardiology = useReconcileCardiology();
  const { data: selectedPatientReports } = usePatientReports(
    selectedPatient?.patient_id,
    Boolean(selectedPatient && !isDepartmentBlocked)
  );

  useEffect(() => {
    if (!isPulmonologyDemoActive) return;
    const existing = getStoredReviewerSession();
    if (existing) {
      setReviewerSession(existing);
      return;
    }
    if (isReviewerExplicitlySignedOut()) return;

    let cancelled = false;
    void createPulmonologyDemoSession()
      .then((res) => {
        if (cancelled) return;
        setStoredReviewerSession(res.data);
        setReviewerSession(res.data);
      })
      .catch(() => {
        // Keep unauthenticated state cleanly if session endpoint is disabled or offline.
      });
    return () => {
      cancelled = true;
    };
  }, [isPulmonologyDemoActive]);

  const [uploadedDocuments, setUploadedDocuments] = useState<ProcessedDocument[]>([]);
  const [reviewDecisions, setReviewDecisions] = useState<Record<string, FieldReviewDecision>>({});
  const [dismissedManualConflicts, setDismissedManualConflicts] = useState<Set<string>>(
    () => new Set()
  );
  const [formValues, setFormValues] = useState<Record<string, unknown>>({});
  const [fieldSources, setFieldSources] = useState<Record<string, FieldSource>>({});
  const [externalPatch, setExternalPatch] = useState<SchemaExternalPatch | null>(null);
  const [intakeLoadedBanner, setIntakeLoadedBanner] = useState<string | null>(null);
  const [pulmonologyPreloaded, setPulmonologyPreloaded] =
    useState<PreloadedPulmonologyIntakeFile | null>(null);
  const [pulmonologyIntakeSuccess, setPulmonologyIntakeSuccess] = useState<string | null>(null);
  const appliedIntakeKeyRef = useRef<string | null>(null);

  const specialtyMeta = getSpecialtyMeta(selectedSpecialty);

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
  const manualConflicts = useMemo(
    () =>
      detectManualConflicts(
        allExtractedFields,
        reviewDecisions,
        formValues,
        fieldSources,
        dismissedManualConflicts
      ),
    [allExtractedFields, reviewDecisions, formValues, fieldSources, dismissedManualConflicts]
  );

  const applyFormPatch = (
    patchValues: Record<string, unknown>,
    sourceUpdates: Record<string, FieldSource | undefined>
  ) => {
    setFormValues((prev) => ({ ...prev, ...patchValues }));
    setFieldSources((prev) => {
      const next = { ...prev };
      for (const [k, src] of Object.entries(sourceUpdates)) {
        if (src === undefined) {
          delete next[k];
        } else {
          next[k] = src;
        }
      }
      return next;
    });
    setExternalPatch((prev) => ({
      seq: (prev?.seq ?? 0) + 1,
      values: patchValues,
    }));
  };

  const clearDocumentWorkspace = () => {
    setUploadedDocuments([]);
    setReviewDecisions({});
    setDismissedManualConflicts(new Set());
    extractDocuments.reset();
  };

  const handleExtractFiles = async (files: File[]) => {
    try {
      const res = await extractDocuments.mutateAsync(files);
      setUploadedDocuments((prev) => mergeProcessedBatches(prev, res.data));
      setDismissedManualConflicts(new Set());
    } catch {
      // Displayed via extractDocuments.error
    }
  };

  const handleAcceptField = (field: ExtractedField, overrideValue?: number | string) => {
    const nextVal = overrideValue !== undefined ? overrideValue : field.normalized_value;
    const isEdited = overrideValue !== undefined;
    setReviewDecisions((prev) => ({
      ...prev,
      [field.field_id]: {
        status: isEdited ? "edited" : "accepted",
        editedValue: overrideValue,
      },
    }));
    applyFormPatch(
      { [field.field_name]: nextVal },
      { [field.field_name]: isEdited ? "edited" : "extracted" }
    );
  };

  const handleRejectField = (field: ExtractedField) => {
    const wasAccepted =
      reviewDecisions[field.field_id]?.status === "accepted" ||
      reviewDecisions[field.field_id]?.status === "edited";
    setReviewDecisions((prev) => ({
      ...prev,
      [field.field_id]: { status: "rejected" },
    }));
    if (wasAccepted && fieldSources[field.field_name] === "extracted") {
      applyFormPatch({ [field.field_name]: "" }, { [field.field_name]: undefined });
    }
  };

  const handleAcceptAllSafe = () => {
    const conflictNames = new Set(docConflicts.map((c) => c.field_name));
    const manualNames = new Set(manualConflicts.map((m) => m.fieldName));
    const nextDecisions: Record<string, FieldReviewDecision> = { ...reviewDecisions };
    const patchValues: Record<string, unknown> = {};
    const sourceUpdates: Record<string, FieldSource> = {};
    const claimedInPass = new Set<string>();

    for (const field of allExtractedFields) {
      if (field.validation_status === "out_of_range") continue;
      if (conflictNames.has(field.field_name) || manualNames.has(field.field_name)) continue;
      if (claimedInPass.has(field.field_name)) continue;
      const hasManualOrEdited =
        (fieldSources[field.field_name] === "manual" ||
          fieldSources[field.field_name] === "edited") &&
        String(formValues[field.field_name] ?? "").trim() !== "";
      if (hasManualOrEdited) continue;
      const curStatus = nextDecisions[field.field_id]?.status ?? "pending";
      if (curStatus === "rejected" || curStatus === "accepted" || curStatus === "edited") {
        continue;
      }

      claimedInPass.add(field.field_name);
      nextDecisions[field.field_id] = { status: "accepted" };
      patchValues[field.field_name] = field.normalized_value;
      sourceUpdates[field.field_name] = "extracted";
    }

    setReviewDecisions(nextDecisions);
    if (Object.keys(patchValues).length > 0) {
      applyFormPatch(patchValues, sourceUpdates);
    }
  };

  const handleResolveDocConflict = (fieldName: string, chosenFieldId: string) => {
    const conflict = docConflicts.find((c) => c.field_name === fieldName);
    const chosenField = allExtractedFields.find((f) => f.field_id === chosenFieldId);
    if (!conflict || !chosenField) return;

    setReviewDecisions((prev) => {
      const next = { ...prev };
      for (const cand of conflict.candidates) {
        next[cand.field_id] = {
          status: cand.field_id === chosenFieldId ? "accepted" : "rejected",
        };
      }
      return next;
    });
    applyFormPatch(
      { [fieldName]: chosenField.normalized_value },
      { [fieldName]: "extracted" }
    );
  };

  const handleKeepManualConflict = (fieldName: string) => {
    setDismissedManualConflicts((prev) => {
      const next = new Set(prev);
      next.add(fieldName);
      return next;
    });
    setReviewDecisions((prev) => {
      const next = { ...prev };
      for (const field of allExtractedFields) {
        if (field.field_name === fieldName) {
          next[field.field_id] = { status: "rejected" };
        }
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
      const removedFieldIds = new Set(removedDoc.extracted_fields.map((f) => f.field_id));

      const clearValues: Record<string, unknown> = {};
      const clearSources: Record<string, undefined> = {};

      for (const f of removedDoc.extracted_fields) {
        const hadAcceptedFromRemoved = reviewDecisions[f.field_id]?.status === "accepted";
        const stillProvidedElsewhere = remainingDocs.some((d) =>
          d.extracted_fields.some(
            (other) =>
              other.field_name === f.field_name &&
              reviewDecisions[other.field_id]?.status === "accepted"
          )
        );
        if (
          hadAcceptedFromRemoved &&
          !stillProvidedElsewhere &&
          fieldSources[f.field_name] === "extracted"
        ) {
          clearValues[f.field_name] = "";
          clearSources[f.field_name] = undefined;
        }
      }

      setReviewDecisions((prev) => {
        const next: Record<string, FieldReviewDecision> = {};
        for (const [k, v] of Object.entries(prev)) {
          if (!removedFieldIds.has(k) && remainingFieldIds.has(k)) {
            next[k] = v;
          }
        }
        return next;
      });

      if (Object.keys(clearValues).length > 0) {
        applyFormPatch(clearValues, clearSources);
      }
    }
  };

  const handleClearAllDocuments = () => {
    const clearValues: Record<string, unknown> = {};
    const clearSources: Record<string, undefined> = {};
    for (const [fieldName, src] of Object.entries(fieldSources)) {
      if (src === "extracted") {
        clearValues[fieldName] = "";
        clearSources[fieldName] = undefined;
      }
    }
    clearDocumentWorkspace();
    if (Object.keys(clearValues).length > 0) {
      applyFormPatch(clearValues, clearSources);
    }
  };

  const handleFormFieldChange = (fieldName: string, value: unknown) => {
    setFormValues((prev) => ({ ...prev, [fieldName]: value }));
    setFieldSources((prev) => {
      const next = { ...prev };
      const isEmpty = value === undefined || value === null || String(value).trim() === "";
      if (isEmpty) {
        delete next[fieldName];
      } else if (next[fieldName] === "extracted" || next[fieldName] === "edited") {
        next[fieldName] = "edited";
      } else {
        next[fieldName] = "manual";
      }
      return next;
    });
  };

  const handleRegisterDetectedPatient = async (details: {
    name: string;
    patientCode?: string;
    dateOfBirth?: string;
    gender?: "male" | "female";
  }) => {
    try {
      const res = await createPatient.mutateAsync({
        name: details.name,
        patient_code: details.patientCode || undefined,
        date_of_birth: details.dateOfBirth || undefined,
        gender: details.gender || undefined,
      });
      setSelectedPatient(res.data);
    } catch {
      if (details.patientCode) {
        try {
          const fallback = await createPatient.mutateAsync({
            name: details.name,
            date_of_birth: details.dateOfBirth || undefined,
            gender: details.gender || undefined,
          });
          setSelectedPatient(fallback.data);
        } catch {
          // User can select existing patient directly in Step 1
        }
      }
    }
  };

  const handlePulmonologySaveIntakeOnly = async (
    file: File,
    symptoms: Record<string, string>
  ) => {
    if (!selectedPatient) return;
    setPulmonologyIntakeSuccess(null);
    const res = await uploadIntakeReport.mutateAsync({
      patientId: selectedPatient.patient_id,
      file,
      symptoms,
    });
    const saved = res.data.reports?.[0];
    if (saved) {
      setPulmonologyPreloaded({
        reportId: saved.report_id,
        file,
        symptoms,
      });
      setPulmonologyIntakeSuccess(
        `Attached "${saved.filename}" to ${selectedPatient.name} (${selectedPatient.patient_code}).`
      );
    }
  };

  useEffect(() => {
    const pid = selectedPatient?.patient_id;
    const key = pid ? `${selectedSpecialty}:${pid}` : null;
    if (!pid) {
      appliedIntakeKeyRef.current = null;
      setIntakeLoadedBanner(null);
      setPulmonologyPreloaded(null);
      setPulmonologyIntakeSuccess(null);
      return;
    }

    if (appliedIntakeKeyRef.current && appliedIntakeKeyRef.current !== key) {
      setIntakeLoadedBanner(null);
      setPulmonologyPreloaded(null);
      setPulmonologyIntakeSuccess(null);
      clearDocumentWorkspace();
      handleResetFormAll();
      setExternalPatch((prev) => ({ seq: (prev?.seq ?? 0) + 1, values: {} }));
    }

    if (!selectedPatientReports || appliedIntakeKeyRef.current === key) {
      return;
    }
    const reports = selectedPatientReports.data ?? [];
    appliedIntakeKeyRef.current = key;
    if (reports.length === 0) return;

    if (isPulmonology) {
      const cxrReport = reports.find((r) => r.report_kind === "chest_xray" && r.has_file);
      if (!cxrReport) return;
      let cancelled = false;
      void api
        .fetchPatientReportFileBlob(pid, cxrReport.report_id)
        .then((blob) => {
          if (cancelled) return;
          const file = new File([blob], cxrReport.filename, {
            type: cxrReport.mime_type || "image/png",
          });
          const savedSymptoms =
            (cxrReport.confirmed_fields?.symptoms as Record<string, string> | undefined) ?? {};
          setPulmonologyPreloaded({
            reportId: cxrReport.report_id,
            file,
            symptoms: savedSymptoms,
          });
          setIntakeLoadedBanner(
            `Loaded chest X-ray "${cxrReport.filename}" uploaded during patient intake. Review and click Analyze Chest X-Ray to run assessment.`
          );
        })
        .catch(() => undefined);
      return () => {
        cancelled = true;
      };
    }

    const docReports = reports.filter(
      (r) => r.report_kind === "extracted_document" && r.document_payload
    );
    if (docReports.length === 0) return;

    const docs = docReports
      .map((r) => r.document_payload as ProcessedDocument)
      .filter(Boolean);
    const mergedConfirmed: Record<string, unknown> = {};
    for (const r of [...docReports].reverse()) {
      for (const [k, v] of Object.entries(r.confirmed_fields ?? {})) {
        if (k !== "symptoms" && v !== undefined && v !== null && v !== "") {
          mergedConfirmed[k] = v;
        }
      }
    }

    setUploadedDocuments(docs);
    const nextDecisions: Record<string, FieldReviewDecision> = {};
    for (const doc of docs) {
      for (const f of doc.extracted_fields ?? []) {
        if (Object.prototype.hasOwnProperty.call(mergedConfirmed, f.field_name)) {
          const val = mergedConfirmed[f.field_name];
          const isSame = String(val) === String(f.normalized_value);
          nextDecisions[f.field_id] = isSame
            ? { status: "accepted" }
            : { status: "edited", editedValue: val as number | string };
        }
      }
    }
    setReviewDecisions(nextDecisions);

    const confirmedCount = Object.keys(mergedConfirmed).length;
    if (confirmedCount > 0) {
      const sourceUpdates: Record<string, FieldSource> = {};
      for (const k of Object.keys(mergedConfirmed)) {
        sourceUpdates[k] = "extracted";
      }
      applyFormPatch(mergedConfirmed, sourceUpdates);
    }
    setIntakeLoadedBanner(
      `Loaded ${docs.length} intake report(s) and ${confirmedCount} confirmed parameter(s) from ${selectedPatient.name}'s intake.`
    );
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedPatient?.patient_id, selectedSpecialty, isPulmonology, selectedPatientReports]);

  const handleResetFormAll = () => {
    setFormValues({});
    setFieldSources({});
  };

  const refreshReconciliation = async (
    rfId?: string | null,
    ecgId?: string | null
  ) => {
    if (!rfId && !ecgId) {
      setReconciliation(null);
      return;
    }
    try {
      const res = await reconcileCardiology.mutateAsync({
        rf_assessment_id: rfId ?? null,
        ecg_assessment_id: ecgId ?? null,
      });
      setReconciliation(res.data);
    } catch {
      // Non-blocking; clinician can retry manually via Refresh button
    }
  };

  const handleSubmit = async (formData: Record<string, unknown>) => {
    if (!selectedPatient) return;
    setLatestResult(null);
    try {
      const res = await createPrediction.mutateAsync({
        specialty: selectedSpecialty,
        body: {
          patient_id: selectedPatient.patient_id,
          specialty: selectedSpecialty,
          input_data: formData,
        },
      });
      setLatestResult({
        data: res.data,
        processingTime: res.meta?.processing_time_ms,
        cached: res.meta?.cached,
      });
      if (isCardiology) {
        await refreshReconciliation(res.data.assessment_id, ecgResult?.assessment_id ?? null);
      }
    } catch {
      // Displayed via createPrediction.error
    }
  };

  const handleRunEcg = async (params: {
    files: File[];
    explain: boolean;
    samplingRateHz?: number;
    amplitudeUnit?: "mv" | "uv" | "v";
    acquiredAt?: string;
  }) => {
    setEcgResult(null);
    try {
      const res = await predictCardiologyEcg.mutateAsync({
        ...params,
        patientId: selectedPatient?.patient_id,
      });
      setEcgResult(res.data);
      if (res.data.assessment_id) {
        await refreshReconciliation(
          latestResult?.data.assessment_id ?? null,
          res.data.assessment_id
        );
      }
    } catch {
      // Displayed via predictCardiologyEcg.error
    }
  };

  const handlePulmonologySubmit = async (file: File) => {
    setPulmonologyResult(null);
    setPulmonologyReview(null);
    submitPulmonologyFeedback.reset();
    try {
      const res = await predictPulmonologyImage.mutateAsync({
        file,
        patientId: selectedPatient?.patient_id,
      });
      setPulmonologyResult({
        data: res.data,
        processingTime: res.meta?.processing_time_ms,
      });
    } catch {
      // Displayed via predictPulmonologyImage.error
    }
  };

  const clearPulmonologyWorkspace = () => {
    setPulmonologyResult(null);
    setPulmonologyReview(null);
    predictPulmonologyImage.reset();
    submitPulmonologyFeedback.reset();
  };

  const clearOsteologyWorkspace = () => {
    setOsteologyResult(null);
    setOsteologyReview(null);
    predictOsteologyImage.reset();
    submitOsteologyFeedback.reset();
  };

  const handleOsteologySubmit = async (file: File, task: OsteologyTaskId) => {
    setOsteologyResult(null);
    setOsteologyReview(null);
    submitOsteologyFeedback.reset();
    try {
      const res = await predictOsteologyImage.mutateAsync({
        file,
        task,
        patientId: selectedPatient?.patient_id,
      });
      setOsteologyResult({
        data: res.data,
        processingTime: res.meta?.processing_time_ms,
      });
    } catch {
      // Displayed via predictOsteologyImage.error
    }
  };

  const handleSubmitOsteologyReview = async (
    payload: OsteologyFeedbackRequest
  ): Promise<OsteologyFeedbackData> => {
    const res = await submitOsteologyFeedback.mutateAsync(payload);
    setOsteologyReview(res.data);
    return res.data;
  };

  const handleSignOutReviewer = () => {
    logout();
    clearStoredReviewerSession(true);
    setReviewerSession(null);
  };

  const handleSignInDemoReviewer = async () => {
    const res = await createPulmonologyDemoSession();
    setStoredReviewerSession(res.data);
    setReviewerSession(res.data);
  };

  const handleSubmitPulmonologyReview = async (
    payload: PulmonologyFeedbackRequest
  ): Promise<PulmonologyFeedbackData> => {
    const res = await submitPulmonologyFeedback.mutateAsync(payload);
    setPulmonologyReview(res.data);
    return res.data;
  };

  if (isDepartmentBlocked && activeDepartment) {
    const activeLabel = getSpecialtyMeta(activeDepartment).label;
    const requestedLabel = getSpecialtyMeta(normalizedRouteSpecialty ?? "").label;
    return (
      <div className="max-w-lg mx-auto surface-card p-6 space-y-3 my-8" data-testid="department-access-blocked">
        <div className="flex items-center gap-2.5 text-red-400">
          <Lock size={18} />
          <h2 className="text-sm font-semibold text-foreground">
            Department Access Restricted
          </h2>
        </div>
        <p className="text-xs text-muted-foreground leading-relaxed">
          Your signed-in doctor account is assigned exclusively to the{" "}
          <span className="font-semibold text-foreground">{activeLabel}</span> department and
          cannot access the{" "}
          <span className="font-semibold text-foreground">{requestedLabel}</span> workspace.
        </p>
        <div className="pt-1">
          <Link to={`/predict/${activeDepartment}`} className="btn-primary text-xs px-3.5 py-2">
            Open {activeLabel} Workspace
          </Link>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Top Row: Title + Compact Specialty Selector Tabs */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-5 border-b border-border">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-semibold text-foreground tracking-tight">
            {isDoctor && activeDepartment
              ? `${getSpecialtyMeta(activeDepartment).label} Prediction Workspace`
              : "Prediction Workspace"}
          </h1>
          <p className="mt-1 text-sm text-muted-foreground">
            {isPulmonology
              ? "Chest X-ray evaluation workspace with multi-label scoring, Grad-CAM/LIME explanations, and clinician review."
              : isOsteology
              ? "Limb & joint X-ray research workspace for fracture detection, knee OA (KL 0–4), and bone tumor screening with Grad-CAM & LIME."
              : "Schema-driven assessment with real-time SHAP feature attribution and clinician sign-off."}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 rounded-lg border border-border bg-card p-1">
          {loadingSpecs ? (
            <span className="px-3 py-1.5 text-xs text-muted-foreground">Loading modules...</span>
          ) : isDoctor && activeDepartment ? (
            <span className="inline-flex items-center gap-2 rounded-md bg-muted text-foreground border border-border px-3 py-1.5 text-xs font-medium">
              <span className="h-1.5 w-1.5 rounded-full bg-accent-500" />
              <span>{getSpecialtyMeta(activeDepartment).label} Department</span>
            </span>
          ) : allSpecialties.length === 0 ? (
            <span className="px-3 py-1.5 text-xs text-amber-600 dark:text-amber-400">
              No specialty modules discovered
            </span>
          ) : (
            allSpecialties.map((spec) => {
              const meta = getSpecialtyMeta(spec.name);
              const isActive = spec.status === "active";
              const isSelected = spec.name === selectedSpecialty;

              if (!isActive) {
                return (
                  <span
                    key={spec.name}
                    title={`${spec.display_name ?? meta.label} — planned in next phase`}
                    className="inline-flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs text-muted-foreground/60 cursor-not-allowed"
                  >
                    <Lock size={11} />
                    <span>{spec.display_name ?? meta.label}</span>
                  </span>
                );
              }

              return (
                <button
                  key={spec.name}
                  type="button"
                  onClick={() => {
                    setSelectedSpecialty(spec.name);
                    setLatestResult(null);
                    clearPulmonologyWorkspace();
                    clearOsteologyWorkspace();
                    clearDocumentWorkspace();
                    handleResetFormAll();
                    navigate(`/predict/${spec.name}`, { replace: true });
                  }}
                  className={`inline-flex items-center gap-2 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                    isSelected
                      ? "bg-muted text-foreground border border-border"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      spec.demo_enabled && spec.name !== "pulmonology"
                        ? "bg-amber-500"
                        : "bg-accent-500"
                    }`}
                  />
                  <span>{spec.display_name ?? meta.label}</span>
                  {spec.demo_enabled && spec.name !== "pulmonology" && (
                    <span className="rounded border border-amber-500/35 bg-amber-500/10 px-1.5 py-0.5 text-[9px] font-mono uppercase text-amber-700 dark:text-amber-300">
                      Demo
                    </span>
                  )}
                </button>
              );
            })
          )}
        </div>
      </div>

      {isOsteology ? (
        loadingSpecs ? (
          <LoadingState text="Checking Osteology availability..." />
        ) : !isOsteologyDemoActive ? (
          <EmptyState
            title="Osteology Workspace Unavailable"
            action={
              <Link
                to={activeDepartment ? `/predict/${activeDepartment}` : "/dashboard"}
                className="btn-primary"
              >
                Return to Workspace
              </Link>
            }
          >
            Osteology limb X-ray inference is not currently enabled in this configuration. Set{" "}
            <code className="font-mono">MEDIXAI_OSTEOLOGY_DEMO_ENABLED=true</code> locally and
            restart the FastAPI server to enable it.
          </EmptyState>
        ) : (
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
            <div className="xl:col-span-7 space-y-5">
              <PatientSelector
                selectedPatient={selectedPatient}
                onSelect={setSelectedPatient}
              />

              {osteologyResult?.data.assessment_id && (
                <div className="surface-card p-4 flex flex-wrap items-center justify-between gap-3 border-emerald-500/30 bg-emerald-950/20">
                  <div className="flex items-center gap-2.5 text-xs">
                    <CheckCircle2 size={16} className="text-emerald-400 shrink-0" />
                    <div>
                      <p className="font-semibold text-foreground">
                        Saved to Doctor Portal for{" "}
                        {osteologyResult.data.patient?.name ?? selectedPatient?.name ?? "Patient"}
                      </p>
                      <p className="text-[11px] font-mono text-muted-foreground">
                        Assessment ID: {osteologyResult.data.assessment_id.slice(0, 12)}
                      </p>
                    </div>
                  </div>
                  <Link
                    to={`/results/${osteologyResult.data.assessment_id}`}
                    className="btn-secondary text-xs py-1.5 px-3"
                  >
                    Open Saved Report <ArrowRight size={12} />
                  </Link>
                </div>
              )}

              <OsteologyUploadPanel
                selectedTask={osteologyTask}
                onTaskChange={(next) => {
                  setOsteologyTask(next);
                  setOsteologyResult(null);
                }}
                modelVersion={metadata?.model_version ?? selectedSpecInfo?.model_version}
                isSubmitting={predictOsteologyImage.isPending}
                serverError={
                  predictOsteologyImage.isError ? predictOsteologyImage.error.message : null
                }
                onSubmitFile={handleOsteologySubmit}
                onClearAll={clearOsteologyWorkspace}
              />
            </div>

            <div className="xl:col-span-5 xl:sticky xl:top-20 space-y-5">
              <OsteologyResultsPanel
                result={osteologyResult}
                modelVersion={metadata?.model_version ?? selectedSpecInfo?.model_version}
                modelType={metadata?.model_type ?? selectedSpecInfo?.model_type}
                reviewerSession={reviewerSession}
                recordedReview={osteologyReview}
                onSubmitReview={handleSubmitOsteologyReview}
                onSignInDemoReviewer={handleSignInDemoReviewer}
              />
            </div>
          </div>
        )
      ) : isPulmonology ? (
        loadingSpecs ? (
          <LoadingState text="Checking Pulmonology availability..." />
        ) : !isPulmonologyDemoActive ? (
          <EmptyState
            title="Pulmonology Workspace Unavailable"
            action={
              <Link to={activeDepartment ? `/predict/${activeDepartment}` : "/dashboard"} className="btn-primary">
                Return to Workspace
              </Link>
            }
          >
            Pulmonology chest X-ray inference is not currently enabled in this configuration. Set{" "}
            <code className="font-mono">MEDIXAI_PULMONOLOGY_DEMO_ENABLED=true</code> locally and
            restart the FastAPI server to enable it.
          </EmptyState>
        ) : (
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
            <div className="xl:col-span-7 space-y-5">
              <PatientSelector
                selectedPatient={selectedPatient}
                onSelect={setSelectedPatient}
              />

              {intakeLoadedBanner && (
                <div
                  role="status"
                  className="surface-card p-3.5 flex items-center gap-2.5 border-emerald-500/35 bg-emerald-950/20 text-xs text-emerald-200"
                >
                  <FileCheck2 size={15} className="shrink-0 text-emerald-400" />
                  <span>{intakeLoadedBanner}</span>
                </div>
              )}

              {pulmonologyResult?.data.assessment_id && (
                <div className="surface-card p-4 flex flex-wrap items-center justify-between gap-3 border-emerald-500/30 bg-emerald-950/20">
                  <div className="flex items-center gap-2.5 text-xs">
                    <CheckCircle2 size={16} className="text-emerald-400 shrink-0" />
                    <div>
                      <p className="font-semibold text-foreground">
                        Saved to Doctor Portal for{" "}
                        {pulmonologyResult.data.patient?.name ?? selectedPatient?.name ?? "Patient"}
                      </p>
                      <p className="text-[11px] font-mono text-muted-foreground">
                        Assessment ID: {pulmonologyResult.data.assessment_id.slice(0, 12)} (Patient details remain restricted to Doctor Portal)
                      </p>
                    </div>
                  </div>
                  <Link
                    to={`/results/${pulmonologyResult.data.assessment_id}`}
                    className="btn-secondary text-xs py-1.5 px-3"
                  >
                    Open Saved Report <ArrowRight size={12} />
                  </Link>
                </div>
              )}

              <PulmonologyUploadPanel
                mode="doctor"
                modelVersion={metadata?.model_version ?? selectedSpecInfo?.model_version}
                labelCount={selectedSpecInfo?.research_labels?.length ?? 14}
                releaseNote={metadata?.known_limitations?.[0]}
                isSubmitting={predictPulmonologyImage.isPending}
                serverError={
                  predictPulmonologyImage.isError
                    ? predictPulmonologyImage.error.message
                    : uploadIntakeReport.isError
                    ? uploadIntakeReport.error.message
                    : null
                }
                onSubmitFile={handlePulmonologySubmit}
                onSaveToIntake={selectedPatient ? handlePulmonologySaveIntakeOnly : undefined}
                isSavingIntake={uploadIntakeReport.isPending}
                intakeSuccessMessage={pulmonologyIntakeSuccess}
                preloadedIntake={pulmonologyPreloaded}
                onClearAll={clearPulmonologyWorkspace}
              />
            </div>

            <div className="xl:col-span-5 xl:sticky xl:top-20 space-y-5">
              <PulmonologyResultsPanel
                result={pulmonologyResult}
                modelVersion={metadata?.model_version ?? selectedSpecInfo?.model_version}
                modelType={metadata?.model_type ?? selectedSpecInfo?.model_type}
                labelCount={selectedSpecInfo?.research_labels?.length ?? 14}
                reviewerSession={reviewerSession}
                onSignOutReviewer={handleSignOutReviewer}
                onSignInDemoReviewer={handleSignInDemoReviewer}
                onSubmitReview={handleSubmitPulmonologyReview}
                recordedReview={pulmonologyReview}
                onReviewRecorded={setPulmonologyReview}
              />
            </div>
          </div>
        )
      ) : (
        <div className="space-y-5">
          {isCardiology && (
            <div
              className="inline-flex flex-wrap gap-1.5 rounded-lg border border-border bg-card p-1"
              role="tablist"
              aria-label="Cardiology assessment modality"
            >
              <button
                type="button"
                role="tab"
                aria-selected={cardiologyTab === "clinical"}
                onClick={() => setCardiologyTab("clinical")}
                className={`rounded-md px-3.5 py-1.5 text-xs font-medium transition-colors ${
                  cardiologyTab === "clinical"
                    ? "bg-muted text-foreground border border-border"
                    : "text-muted-foreground hover:text-foreground"
                }`}
              >
                Clinical Parameters (RF + Report OCR)
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={cardiologyTab === "ecg"}
                onClick={() => setCardiologyTab("ecg")}
                className={`rounded-md px-3.5 py-1.5 text-xs font-medium transition-colors inline-flex items-center gap-1.5 ${
                  cardiologyTab === "ecg"
                    ? "bg-muted text-foreground border border-border"
                    : "text-muted-foreground hover:text-foreground"
                }`}
              >
                ECG Analysis (12-Lead Digital)
                <span className="rounded border border-amber-500/35 bg-amber-500/10 px-1.5 py-0.5 text-[9px] font-mono uppercase text-amber-700 dark:text-amber-300">
                  Research
                </span>
              </button>
            </div>
          )}

          {isCardiology && cardiologyTab === "ecg" ? (
            <div className="space-y-5">
              <PatientSelector
                selectedPatient={selectedPatient}
                onSelect={(pat) => {
                  setSelectedPatient(pat);
                  setEcgResult(null);
                  setReconciliation(null);
                }}
              />
              <EcgAnalysisPanel
                selectedPatient={selectedPatient}
                ecgMetadata={ecgMetadata}
                result={ecgResult}
                isSubmitting={predictCardiologyEcg.isPending}
                errorMessage={
                  predictCardiologyEcg.isError ? predictCardiologyEcg.error.message : null
                }
                onRunEcg={handleRunEcg}
                onClear={() => {
                  setEcgResult(null);
                  predictCardiologyEcg.reset();
                  void refreshReconciliation(latestResult?.data.assessment_id ?? null, null);
                }}
              />
              {(latestResult?.data.assessment_id || ecgResult?.assessment_id) && (
                <ReconciliationPanel
                  patientId={selectedPatient?.patient_id}
                  rfAssessmentId={latestResult?.data.assessment_id ?? null}
                  ecgAssessmentId={ecgResult?.assessment_id ?? null}
                  reconciliation={reconciliation}
                  isComputing={reconcileCardiology.isPending}
                  onCompute={() =>
                    void refreshReconciliation(
                      latestResult?.data.assessment_id ?? null,
                      ecgResult?.assessment_id ?? null
                    )
                  }
                />
              )}
            </div>
          ) : (
        /* 12-Column Split Clinical Workspace */
        <div className="space-y-5">
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left Column (7 cols): Patient Intake + Report Intelligence + Dynamic Schema Form */}
        <div className="xl:col-span-7 space-y-5">
          <PatientSelector
            selectedPatient={selectedPatient}
            onSelect={setSelectedPatient}
          />

          {intakeLoadedBanner && (
            <div
              role="status"
              className="surface-card p-3.5 flex items-center gap-2.5 border-emerald-500/35 bg-emerald-950/20 text-xs text-emerald-200"
            >
              <FileCheck2 size={15} className="shrink-0 text-emerald-400" />
              <span>{intakeLoadedBanner}</span>
            </div>
          )}

          {(documentProfile || selectedSpecialty === "cardiology") && (
            <>
              <ReportUploadPanel
                specialtyLabel={specialtyMeta.label}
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
                manualConflicts={manualConflicts}
                decisions={reviewDecisions}
                onAcceptField={handleAcceptField}
                onRejectField={handleRejectField}
                onAcceptAllSafe={handleAcceptAllSafe}
                onResolveDocConflict={handleResolveDocConflict}
                onKeepManualConflict={handleKeepManualConflict}
                onUseExtractedForManualConflict={handleAcceptField}
                hasSelectedPatient={!!selectedPatient}
                isRegisteringPatient={createPatient.isPending}
                onRegisterDetectedPatient={handleRegisterDetectedPatient}
              />
            </>
          )}

          <div className="surface-card p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2 pb-3.5 border-b border-border">
              <div className="flex items-center gap-2.5">
                <div
                  className={`flex h-8 w-8 items-center justify-center rounded-lg border ${specialtyMeta.badgeBgClass} ${specialtyMeta.badgeTextClass}`}
                >
                  <SpecialtyIcon name={specialtyMeta.iconName} size={15} />
                </div>
                <div>
                  <h2 className="text-xs font-semibold uppercase tracking-wider text-foreground">
                    Step 2 · {specialtyMeta.label} Clinical Parameters
                  </h2>
                  <p className="text-[11px] text-muted-foreground">
                    {schema?.description ?? "Generated dynamically from backend Pydantic schema."}
                  </p>
                </div>
              </div>

              {!selectedPatient ? (
                <span className="text-[11px] font-mono text-amber-600 dark:text-amber-400">
                  Select a patient above first
                </span>
              ) : metadata ? (
                <span className="text-[11px] font-mono text-muted-foreground">
                  {metadata.model_type} · v{metadata.model_version}
                </span>
              ) : null}
            </div>

            {loadingSchema ? (
              <LoadingState text={`Loading ${specialtyMeta.label} JSON Schema...`} />
            ) : schemaError ? (
              <ErrorState
                title="Unable to load prediction schema"
                message={schemaErr?.message || "Specialty schema could not be loaded."}
                onRetry={() => refetchSchema()}
              />
            ) : !schema ? (
              <EmptyState title="No input schema available">
                This specialty has not registered an input schema yet.
              </EmptyState>
            ) : (
              <SchemaForm
                key={selectedSpecialty}
                schema={schema}
                onSubmit={handleSubmit}
                isLoading={createPrediction.isPending}
                disabled={!selectedPatient}
                externalPatch={externalPatch}
                fieldSources={fieldSources}
                onFieldChange={handleFormFieldChange}
                onResetAll={handleResetFormAll}
              />
            )}

            {createPrediction.isError && (
              <ErrorState
                title="Prediction Request Failed"
                message={createPrediction.error.message}
              />
            )}
          </div>
        </div>

        {/* Right Column (5 cols): Sticky Live Result, SHAP Analysis, Report & HITL Review */}
        <div className="xl:col-span-5 xl:sticky xl:top-20 space-y-5">
          {!latestResult ? (
            <div className="surface-card p-6 space-y-5">
              <div className="flex items-center justify-between border-b border-border pb-3.5">
                <div className="flex items-center gap-2 text-xs font-mono uppercase tracking-wider text-muted-foreground">
                  <Sparkles size={14} />
                  <span>Live Assessment & XAI Output</span>
                </div>
                <span className="rounded border border-border bg-background px-2 py-0.5 text-[10px] font-mono text-muted-foreground">
                  Awaiting input
                </span>
              </div>

              <div className="space-y-2">
                <h3 className="font-display text-base font-semibold text-foreground">
                  Ready for {specialtyMeta.label} evaluation
                </h3>
                <p className="text-xs leading-relaxed text-muted-foreground">
                  Select or register a patient on the left and submit the clinical parameters to run
                  model inference and compute SHAP feature attributions.
                </p>
              </div>

              <div className="rounded-lg border border-border bg-background p-4 space-y-2.5 text-xs">
                <div className="flex items-center justify-between">
                  <span className="text-muted-foreground">Selected Patient</span>
                  <span className="font-mono font-medium text-foreground">
                    {selectedPatient ? `${selectedPatient.name} (${selectedPatient.patient_code})` : "None selected"}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-muted-foreground">Model Pipeline</span>
                  <span className="font-mono text-foreground">
                    {metadata ? `${metadata.model_type} v${metadata.model_version}` : specialtyMeta.label}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-muted-foreground">Explainability</span>
                  <span className="font-mono text-foreground">
                    {metadata ? `${metadata.xai_method.toUpperCase()} TreeExplainer` : "SHAP"}
                  </span>
                </div>
              </div>
            </div>
          ) : (
            <div className="space-y-5">
              <div className="surface-card p-4 flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  <CheckCircle2 size={16} className="text-accent-500" />
                  <span className="text-sm font-semibold text-foreground">
                    Assessment Complete
                  </span>
                  {latestResult.cached && (
                    <span className="rounded-full bg-blue-500/10 border border-blue-500/25 px-2 py-0.5 text-[10px] font-mono text-blue-600 dark:text-blue-300">
                      Duplicate Guard
                    </span>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => generateReport.mutate(latestResult.data.assessment_id)}
                    disabled={generateReport.isPending}
                    className="btn-secondary py-1.5 px-3"
                  >
                    {generateReport.isPending ? (
                      <Loader2 size={13} className="animate-spin" />
                    ) : (
                      <FileText size={13} />
                    )}
                    {generateReport.isSuccess ? "Report Saved" : "Save Report"}
                  </button>

                  <Link
                    to={`/results/${latestResult.data.assessment_id}`}
                    className="btn-primary py-1.5 px-3"
                  >
                    Full Report <ArrowRight size={12} />
                  </Link>
                </div>
              </div>

              <PredictionResultCard
                prediction={latestResult.data.prediction}
                specialty={latestResult.data.specialty}
                assessmentId={latestResult.data.assessment_id}
                modelVersion={latestResult.data.model_version}
                processingTime={latestResult.processingTime}
                inputSummary={latestResult.data.input_summary}
                timestamp={latestResult.data.timestamp}
              />

              <ExplanationView explanation={latestResult.data.explanation} />

              <FeedbackForm assessmentId={latestResult.data.assessment_id} />
            </div>
          )}
        </div>
      </div>
      {isCardiology && (latestResult?.data.assessment_id || ecgResult?.assessment_id) && (
        <ReconciliationPanel
          patientId={selectedPatient?.patient_id}
          rfAssessmentId={latestResult?.data.assessment_id ?? null}
          ecgAssessmentId={ecgResult?.assessment_id ?? null}
          reconciliation={reconciliation}
          isComputing={reconcileCardiology.isPending}
          onCompute={() =>
            void refreshReconciliation(
              latestResult?.data.assessment_id ?? null,
              ecgResult?.assessment_id ?? null
            )
          }
        />
      )}
      </div>
      )}
      </div>
      )}

      {/* Subtle footer status row */}
      {isCardiology && cardiologyTab === "ecg" && ecgMetadata ? (
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-muted-foreground pt-2 border-t border-border">
          <span className="inline-flex items-center gap-1.5">
            <Activity size={12} className="text-amber-500" />
            Model: {ecgMetadata.model_type ?? "ResNet1D18"} v{ecgMetadata.model_version} ·{" "}
            {ecgMetadata.ordered_labels.length} ECG labels (research_only)
          </span>
          <span>
            Dataset: {ecgMetadata.dataset_name ?? "PTB-XL v1.0.3"} (
            {ecgMetadata.dataset_size ?? 21799} records)
          </span>
        </div>
      ) : metadata ? (
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-muted-foreground pt-2 border-t border-border">
          <span className="inline-flex items-center gap-1.5">
            <Activity size={12} className="text-accent-500" />
            Model: {metadata.model_type}{" "}
            {/^\d/.test(metadata.model_version)
              ? `v${metadata.model_version}`
              : metadata.model_version}{" "}
            ·{" "}
            {isPulmonology
              ? `${selectedSpecInfo?.research_labels?.length ?? 14} findings`
              : schema
              ? `${Object.keys(schema.properties ?? {}).length} schema features`
              : metadata.xai_method.toUpperCase()}
          </span>
          <span>
            Dataset: {metadata.dataset_name} ({metadata.dataset_size} records)
          </span>
        </div>
      ) : null}
    </div>
  );
}
