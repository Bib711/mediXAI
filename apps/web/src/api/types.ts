/* MediXAI API types — synchronized with FastAPI OpenAPI / route schemas */

// ── Envelope ────────────────────────────────────────
export interface ApiMeta {
  request_id?: string | null;
  model_version?: string | null;
  processing_time_ms?: number | null;
  cached?: boolean;
}

export interface ApiResponse<T> {
  status: "success" | "error";
  data: T;
  meta?: ApiMeta;
}

export interface ApiListResponse<T> {
  status: "success" | "error";
  data: T[];
  total?: number;
  meta?: ApiMeta;
}

export interface ApiError {
  status: "error";
  error: {
    code: string;
    message: string;
    details?: unknown;
  };
  meta?: ApiMeta;
}

// ── Health ──────────────────────────────────────────
export interface HealthResponse {
  service: string;
  status: string;
  api_version: string;
  environment: string;
}

// ── Auth ────────────────────────────────────────────
export interface LoginRequest {
  email: string;
  password: string;
}

export interface RegisterRequest {
  name: string;
  email: string;
  password: string;
  role?: "doctor" | "admin";
  department?: string;
  phone?: string;
}

export interface UserData {
  user_id: string;
  name: string;
  email: string;
  role: string;
  department?: string | null;
  authorized_departments?: string[] | null;
  department_confirmed?: boolean;
  registration_number?: string | null;
  phone?: string | null;
  is_active: boolean;
  created_at?: string | null;
}

export interface AdminCreateDoctorRequest {
  name: string;
  email: string;
  password: string;
  department: string;
  authorized_departments?: string[];
  registration_number?: string | null;
  phone?: string | null;
}

export interface AdminCreateAssistantRequest {
  name: string;
  email: string;
  password: string;
  department: string;
  registration_number?: string | null;
  phone?: string | null;
}

export interface AssignAssistantDepartmentRequest {
  department: string;
}

export interface AdminResetPasswordRequest {
  new_password: string;
  confirm_password: string;
}

export interface AdminResetPasswordResult {
  user_id: string;
  role: string;
  password_updated: boolean;
  sessions_invalidated: boolean;
  password_changed_at: string;
}

export interface ConfirmDepartmentRequest {
  department: string;
}

export interface DemoAccountInfo {
  label: string;
  role: "doctor" | "admin";
  department?: string | null;
  department_label: string;
  email: string;
  password: string;
  description: string;
}

export interface DemoAccountsPayload {
  demo_mode: boolean;
  accounts: DemoAccountInfo[];
}

export interface LoginResponseData {
  user: UserData;
  token: string;
}

// ── Patient ─────────────────────────────────────────
export interface PatientCreate {
  name: string;
  patient_code?: string;
  date_of_birth?: string;
  gender?: "male" | "female" | "other";
  phone?: string;
  address?: string;
  medical_history?: string;
  department?: string;
}

export interface PatientUpdate {
  name?: string;
  patient_code?: string;
  date_of_birth?: string | null;
  gender?: "male" | "female" | "other" | null;
  phone?: string | null;
  address?: string | null;
  medical_history?: string | null;
}

export interface Patient {
  patient_id: string;
  patient_code: string;
  name: string;
  date_of_birth?: string | null;
  gender?: string | null;
  phone?: string | null;
  address?: string | null;
  medical_history?: string | null;
  department?: string | null;
  created_at?: string | null;
}

// ── Specialty ───────────────────────────────────────
export interface SpecialtyInfo {
  name: string;
  display_name?: string;
  modality?: string;
  description?: string;
  status: "active" | "planned" | "not_configured" | "error";
  input_mode?: "tabular" | "image";
  demo_enabled?: boolean;
  ecg_enabled?: boolean;
  clinical_release_status?: string;
  model_version?: string | null;
  model_type?: string | null;
  supported_conditions?: string[];
  research_labels?: string[];
}

export interface SchemaProperty {
  title?: string;
  type?: string;
  description?: string;
  default?: unknown;
  minimum?: number;
  maximum?: number;
  enum?: unknown[];
  format?: string;
  // Backend Pydantic json_schema_extra hints
  "ui:group"?: string;
  "ui:widget"?: string;
  "ui:options"?: Record<string, string>;
  "ui:unit"?: string;
  // Alternative extension keys
  "x-input-type"?: string;
  "x-unit"?: string;
  "x-display-name"?: string;
}

export interface SpecialtySchema {
  title?: string;
  description?: string;
  type: string;
  properties: Record<string, SchemaProperty>;
  required?: string[];
}

// ── Assessment / Prediction ─────────────────────────
export interface AssessmentCreateRequest {
  patient_id: string;
  specialty: string;
  input_data: Record<string, unknown>;
}

export interface PredictionData {
  label: string;
  prediction_class?: number | null;
  probabilities: Record<string, number>;
  probability_display: number;
  low_confidence_flag: boolean;
  flag_threshold: number;
}

export interface FeatureContribution {
  feature: string;
  display_name: string;
  value: number;
  direction: "positive" | "negative";
}

export interface ExplanationData {
  explanation_id?: string;
  method: string;
  feature_contributions?: FeatureContribution[] | null;
  force_plot?: string | null;
  summary_plot?: string | null;
  heatmap?: string | null;
  heatmap_path?: string | null;
  explanation_text: string;
  disclaimers?: string[];
  generated_at?: string | null;
}

export interface PredictionResponseData {
  assessment_id: string;
  patient_id: string;
  doctor_id: string;
  specialty: string;
  model_version?: string | null;
  prediction: PredictionData;
  explanation?: ExplanationData | null;
  input_summary?: Record<string, unknown> | null;
  timestamp?: string | null;
}

export interface AssessmentListItem {
  assessment_id: string;
  patient_id: string;
  patient_name?: string | null;
  patient_code?: string | null;
  doctor_id: string;
  specialty: string;
  input_type?: string;
  model_version?: string | null;
  prediction: string;
  prediction_class?: number | null;
  probability: number;
  low_confidence_flag: boolean;
  has_feedback: boolean;
  feedback_decision?: string | null;
  has_explanation: boolean;
  has_report?: boolean;
  created_at?: string | null;
}

export interface AssessmentDetail {
  assessment_id: string;
  patient_id: string;
  patient?: {
    patient_id: string;
    patient_code: string;
    name: string;
    gender?: string | null;
  } | null;
  doctor_id: string;
  specialty: string;
  input_type: string;
  model_version?: string | null;
  prediction: string;
  prediction_class?: number | null;
  probability: number;
  class_probabilities?: Record<string, number> | null;
  low_confidence_flag: boolean;
  flag_threshold?: number | null;
  input_summary?: Record<string, unknown> | null;
  created_at?: string | null;
  explanation?: ExplanationData | null;
  feedback?: {
    feedback_id: string;
    decision: string;
    corrected_diagnosis?: string | null;
    comments?: string | null;
    review_status: string;
    created_at?: string | null;
  } | null;
  report?: {
    report_id: string;
    report_path: string;
    generated_at?: string | null;
  } | null;
}

// ── Feedback ────────────────────────────────────────
export interface FeedbackRequest {
  decision: "accept" | "reject" | "correct";
  corrected_diagnosis?: string;
  comments?: string;
}

export interface FeedbackData {
  feedback_id: string;
  assessment_id: string;
  doctor_id?: string;
  decision: string;
  corrected_diagnosis?: string | null;
  comments?: string | null;
  review_status: string;
  created_at?: string | null;
}

// ── Report ──────────────────────────────────────────
export interface ReportData {
  report_id: string;
  assessment_id: string;
  report_path: string;
  generated_at?: string | null;
}

// ── Model Metadata ──────────────────────────────────
export interface ModelMetadata {
  specialty: string;
  model_version: string;
  model_type: string;
  training_date: string;
  dataset_name: string;
  dataset_source: string;
  dataset_size: number;
  class_distribution: Record<string, number>;
  metrics: Record<string, number>;
  supported_conditions: string[];
  known_limitations: string[];
  xai_method: string;
  preprocessing_steps: string[];
  artifact_hash: string;
  status: string;
}

// ── Document Intelligence & Medical Report Extraction ─────────────────────────────────
export type DocumentExtractionMethod = "digital_text" | "ocr" | "hybrid";
export type FieldValidationStatus = "valid" | "warning" | "out_of_range" | "unmapped";
export type ProcessedDocumentStatus =
  | "processed"
  | "unsupported_content"
  | "no_extractable_text"
  | "error";

export interface DocumentTypeDescriptor {
  category_id: string;
  label: string;
  description: string;
}

export interface FieldDefinitionDescriptor {
  field_name: string;
  display_name: string;
  unit?: string | null;
  expected_type: string;
  description: string;
}

export interface SpecialtyDocumentProfile {
  specialty: string;
  version: string;
  supported_mime_types: string[];
  supported_categories: DocumentTypeDescriptor[];
  extractable_fields: FieldDefinitionDescriptor[];
}

export interface ExtractedField {
  field_id: string;
  field_name: string;
  display_name: string;
  raw_text: string;
  extracted_value: number | string;
  original_unit?: string | null;
  normalized_value: number | string;
  normalized_unit?: string | null;
  source_document_id: string;
  source_filename: string;
  page: number;
  extraction_method: "digital_text" | "ocr";
  confidence: number;
  validation_status: FieldValidationStatus;
  validation_message?: string | null;
  reference_range?: string | null;
}

export interface AdditionalFinding {
  name: string;
  value: string;
  unit?: string | null;
  reference_range?: string | null;
  source_document_id: string;
  source_filename: string;
  page: number;
  confidence: number;
  category: "measurement" | "finding" | "metadata";
}

export interface DocumentConflictCandidate {
  field_id: string;
  normalized_value: number | string;
  extracted_value: number | string;
  original_unit?: string | null;
  source_document_id: string;
  source_filename: string;
  page: number;
  confidence: number;
}

export interface DocumentConflict {
  field_name: string;
  display_name: string;
  candidates: DocumentConflictCandidate[];
  recommended_field_id?: string | null;
  reason: string;
}

export interface ProcessedDocument {
  document_id: string;
  filename: string;
  mime_type: string;
  size_bytes: number;
  page_count: number;
  status: ProcessedDocumentStatus;
  document_category: string;
  category_label: string;
  classification_confidence: number;
  is_relevant_to_specialty: boolean;
  extraction_method: DocumentExtractionMethod;
  report_date?: string | null;
  warnings: string[];
  extracted_fields: ExtractedField[];
  additional_findings: AdditionalFinding[];
}

export interface DocumentExtractionBatch {
  batch_id: string;
  specialty: string;
  document_count: number;
  documents: ProcessedDocument[];
  extracted_fields: ExtractedField[];
  additional_findings: AdditionalFinding[];
  conflicts: DocumentConflict[];
  suggested_values: Record<string, number | string>;
  warnings: string[];
}

// ── Pulmonology Research Demo ───────────────────────
export interface PulmonologyScoreItem {
  label_id: string;
  display_name: string;
  calibrated_score: number;
  raw_logit: number;
  temperature: number;
  bias: number;
  frozen_threshold: number;
  above_frozen_threshold: boolean;
  clinical_release_status: string;
  clinical_release_reasons: string[];
}

export interface PulmonologyPredictionSummary {
  headline_status: "threshold_met" | "below_threshold";
  headline_label: string;
  cutoff_label?: string;
  top_finding_above_cutoff?: boolean;
  top_finding: PulmonologyScoreItem | null;
  cleared_findings?: PulmonologyScoreItem[];
  other_cleared_findings: PulmonologyScoreItem[];
  cleared_count: number;
  total_findings: number;
}

export interface PulmonologyPredictionData {
  review_id?: string;
  assessment_id?: string;
  patient?: {
    patient_id: string;
    patient_code: string;
    name: string;
    gender?: string | null;
  } | null;
  specialty: string;
  mode: string;
  demo_banner: string;
  clinical_release_approved: boolean;
  release_status: string;
  release_note: string;
  model_version: string;
  backbone: string;
  device: string;
  artifact_hash: string;
  preprocessing: {
    resolution: number;
    normalization: string;
    preserve_aspect_ratio: boolean;
    pad_value: number;
    mask_border_fraction: number;
  };
  ordered_labels: string[];
  scores: PulmonologyScoreItem[];
  ranked_scores?: PulmonologyScoreItem[];
  summary?: PulmonologyPredictionSummary;
  calibrated_scores: Record<string, number>;
  image_explanation?: {
    label_id: string;
    grad_cam: string | null;
    lime: string | null;
    lime_status?: "ok" | "unreliable" | "unavailable";
    lime_fit_r2?: number | null;
    lime_score_range?: number | null;
    lime_message?: string | null;
  } | null;
  disclaimers: string[];
}

export type PulmonologyReviewDecision = "accept" | "reject" | "correct";

export interface PulmonologyFeedbackRequest {
  review_id: string;
  decision: PulmonologyReviewDecision;
  corrected_finding?: string | null;
  comments?: string | null;
}

export interface PulmonologyFeedbackData {
  feedback_id: string;
  review_id: string;
  finding_label_id: string;
  finding_display_name: string;
  score: number;
  model_version: string;
  artifact_hash: string;
  decision: PulmonologyReviewDecision;
  corrected_finding: string | null;
  comments: string | null;
  reviewer_id: string;
  review_status: string;
  created_at: string;
}

export interface ReviewerSession {
  token: string;
  user: {
    user_id: string;
    name: string;
    email: string;
    role: string;
    department?: string | null;
    authorized_departments?: string[] | null;
    department_confirmed?: boolean;
    registration_number?: string | null;
  };
}

// ── Admin Governance (Strictly Zero Patient PII) ───────────────────
export interface AdminReviewItem {
  specialty: string;
  feedback_id: string;
  source_ref: string;
  decision: string;
  predicted_label: string;
  predicted_score?: number | null;
  corrected_label?: string | null;
  comments?: string | null;
  review_status: "pending" | "verified" | "rejected" | string;
  doctor_ref: string;
  model_version?: string | null;
  clinical_snapshot: Record<string, unknown>;
  created_at?: string | null;
}

export interface AdminTrainingItem {
  data_id: string;
  specialty: string;
  feedback_id: string;
  source_ref?: string | null;
  data_type: string;
  target_label?: string | null;
  original_prediction?: string | null;
  predicted_score?: number | null;
  decision?: string | null;
  comments?: string | null;
  model_version?: string | null;
  clinical_snapshot: Record<string, unknown>;
  added_at?: string | null;
}

export interface AdminTrainingQueueData {
  items: AdminTrainingItem[];
  summary: {
    total: number;
    cardiology_count: number;
    pulmonology_count: number;
    osteology_count?: number;
  };
}

// ── Patient Intake Reports & Attached Scans ──────────────────────────────────
export interface PatientReportRecord {
  report_id: string;
  patient_id: string;
  department: string;
  uploaded_by?: string | null;
  report_kind: "extracted_document" | "chest_xray" | string;
  filename: string;
  mime_type: string;
  size_bytes: number;
  page_count: number;
  document_category?: string | null;
  category_label?: string | null;
  extraction_method?: string | null;
  report_date?: string | null;
  document_payload?: ProcessedDocument | null;
  confirmed_fields?: Record<string, unknown>;
  has_file: boolean;
  created_at?: string | null;
}

export interface SavePatientExtractedReportsRequest {
  specialty: string;
  documents: ProcessedDocument[];
  confirmed_fields: Record<string, unknown>;
}

export interface UploadedPatientIntakeResult {
  reports: PatientReportRecord[];
  batch: DocumentExtractionBatch | null;
}

// ── Cardiology 12-Lead Digital ECG (Research Only) ───────────────────────────
export interface EcgLabelDescriptor {
  label_id: string;
  display_name: string;
  category: string;
  threshold: number;
  description_draft: string;
}

export interface EcgFindingItem {
  label_id: string;
  display_name: string;
  category: string;
  score: number;
  threshold: number;
  flagged: boolean;
  description_draft: string;
}

export interface EcgExplanationPayload {
  method: string;
  label_id: string;
  per_lead_importance: Record<string, number>;
  time_attribution: number[];
  lead_time_attribution: number[][];
  bins: number;
  disclaimer: string;
}

export interface EcgPredictionData {
  assessment_id?: string;
  acquired_at?: string | null;
  patient?: {
    patient_id: string;
    patient_code: string;
    name: string;
    gender?: string | null;
  } | null;
  specialty: string;
  model_key: string;
  input_type: "ecg";
  model_version: string;
  artifact_hash_sha256: string;
  calibration_method: string;
  release_status: string;
  is_clinically_releasable: boolean;
  device: string;
  source_format: "wfdb" | "csv" | string;
  sampling_rate_hz_input: number;
  sampling_rate_hz_model: number;
  duration_s: number;
  window_duration_s: number;
  quality_warnings: string[];
  max_abs_mv: number;
  findings: EcgFindingItem[];
  ranked_findings: EcgFindingItem[];
  flagged_labels: string[];
  lead_names: string[];
  display_waveform_mv: number[][];
  explanation?: EcgExplanationPayload | null;
  processing_time_ms: number;
  disclaimers: string[];
}

export interface EcgPerLabelEvaluation {
  auroc: number;
  auprc: number;
  sensitivity: number;
  specificity: number;
  precision: number;
  f1: number;
  brier_score: number;
  ece: number;
  threshold: number;
  positives: number;
  negatives: number;
  masked: number;
}

export interface EcgEvaluationSummary {
  test_fold: number;
  test_records: number;
  test_excluded_count: number;
  test_unique_patients: number;
  calibration_method: string;
  release_status: string;
  macro_metrics: Record<string, number>;
  per_label_metrics: Record<string, EcgPerLabelEvaluation>;
  patient_cluster_bootstrap_95_ci?: {
    n_resamples: number;
    macro_auroc?: { ci_95_low: number; ci_95_high: number };
    macro_auprc?: { ci_95_low: number; ci_95_high: number };
    per_label_auroc?: Record<string, { ci_95_low: number; ci_95_high: number }>;
    per_label_auprc?: Record<string, { ci_95_low: number; ci_95_high: number }>;
  };
  robustness?: Record<
    string,
    { macro_auroc: number; macro_auprc: number; delta_auroc: number; delta_auprc: number }
  >;
  xai_faithfulness_audit?: {
    method: string;
    n_records_checked: number;
    mean_faithfulness_delta_random_minus_attr: number;
    mean_param_randomization_spearman: number;
    interpretation: string;
  };
  caveat?: string;
}

export interface EcgMetadata {
  specialty: string;
  model_key: string;
  input_type: "ecg";
  model_version: string;
  model_type?: string | null;
  ordered_labels: string[];
  labels: EcgLabelDescriptor[];
  thresholds: Record<string, number>;
  thresholds_frozen_on?: string;
  calibration?: {
    method?: string;
    fitted_on?: string;
    val_nll_raw?: number;
    val_nll_temperature?: number;
    val_nll_platt?: number;
    selected_val_nll?: number;
  };
  artifact_hash_sha256: string;
  selected_seed?: number;
  dataset_name?: string;
  dataset_source?: string;
  dataset_size?: number;
  known_limitations: string[];
  xai_method: string;
  release_status: string;
  is_clinically_releasable: boolean;
  device: string;
  loaded: boolean;
  available_plots: string[];
  evaluation?: EcgEvaluationSummary | null;
  disclaimers: string[];
}

// ── Cardiology Side-by-Side Reconciliation (Zero Combined Score) ─────────────
export interface ReconciliationWarning {
  code: string;
  severity: "warning" | "info" | string;
  message: string;
}

export interface ReconciliationResult {
  rule_version: string;
  wording_status: string;
  state: "A" | "B" | "C" | "D" | "E" | "F";
  title: string;
  severity: string;
  message: string;
  no_combined_score_notice: string;
  rf_pathway: {
    assessment_id?: string | null;
    status: "elevated" | "lower" | "uncertain";
    prediction_class: number;
    probability_disease: number;
    probability_display: number;
    low_confidence_flag: boolean;
    flag_threshold: number;
    restecg?: number | null;
    model_version?: string | null;
    recorded_at?: string | null;
  } | null;
  ecg_pathway: {
    assessment_id?: string | null;
    ischemia_status: "ischemia_flagged" | "no_ischemia_flagged";
    ischemia_flagged_labels: string[];
    other_flagged_labels: string[];
    norm_flagged: boolean;
    all_flagged_labels: string[];
    model_version?: string | null;
    acquired_at?: string | null;
  } | null;
  temporal_window_hours: number;
  temporal_gap_hours?: number | null;
  temporal_gap_warning: boolean;
  warnings: ReconciliationWarning[];
}

export interface CreateCardiologyReviewRequest {
  patient_id: string;
  rf_assessment_id?: string | null;
  ecg_assessment_id?: string | null;
  resolution: "rf_consistent" | "ecg_consistent" | "both" | "neither" | "undecided";
  clinician_first_mode?: boolean;
  pre_reveal_impression?: string | null;
  comments?: string | null;
}

export interface CardiologyReviewRecord {
  review_id: string;
  patient_id: string;
  doctor_id: string;
  rf_assessment_id?: string | null;
  ecg_assessment_id?: string | null;
  rule_version: string;
  reconciliation_state: "A" | "B" | "C" | "D" | "E" | "F";
  reconciliation_snapshot: ReconciliationResult;
  clinician_first_mode: boolean;
  pre_reveal_impression?: string | null;
  resolution: string;
  comments?: string | null;
  review_status: string;
  created_at?: string | null;
}

// ── Osteology Limb X-Ray Research Demo ─────────────────────────────
export type OsteologyTaskId = "fracture" | "knee_oa" | "bone_tumor" | "all";

export interface OsteologyScoreItem {
  label: string;
  class_index: number;
  score: number;
  is_predicted: boolean;
  is_target: boolean;
}

export interface OsteologyLimePayload {
  overlay: string | null;
  status: "ok" | "unreliable" | "unavailable";
  local_r2: number | null;
  score_range: number | null;
  message: string;
}

export interface OsteologyTaskExplanation {
  target_label: string;
  target_score: number;
  grad_cam: string | null;
  grad_cam_nonzero: boolean;
  lime: OsteologyLimePayload | null;
}

export interface OsteologyTaskResult {
  task_id: Exclude<OsteologyTaskId, "all">;
  display_name: string;
  short_label: string;
  dataset: string;
  image_size: number;
  architecture: string;
  artifact_filename: string;
  artifact_hash: string;
  predicted_class_index: number;
  predicted_label: string;
  predicted_score: number;
  target_label: string;
  target_score: number;
  threshold: number;
  above_threshold: boolean;
  validation_summary: string;
  task_note: string;
  scores: OsteologyScoreItem[];
  explanation: OsteologyTaskExplanation | null;
}

export interface OsteologyImageQuality {
  width: number;
  height: number;
  aspect_ratio: number;
  mean_intensity: number;
  contrast_std: number;
  sharpness_laplacian: number;
  status: "ok" | "warning";
  warnings: string[];
}

export interface OsteologyPredictionData {
  review_id?: string;
  assessment_id?: string;
  patient?: {
    patient_id: string;
    patient_code: string;
    name: string;
    gender?: string | null;
  } | null;
  specialty: string;
  mode: string;
  demo_banner: string;
  clinical_release_approved: boolean;
  release_status: string;
  requested_task: OsteologyTaskId;
  model_version: string;
  backbone: string;
  device: string;
  artifact_hash: string;
  primary_task: string;
  image_quality?: OsteologyImageQuality;
  results: OsteologyTaskResult[];
  disclaimers: string[];
}

export type OsteologyReviewDecision = "accept" | "reject" | "correct";

export interface OsteologyFeedbackRequest {
  review_id: string;
  decision: OsteologyReviewDecision;
  corrected_finding?: string | null;
  comments?: string | null;
}

export interface OsteologyFeedbackData {
  feedback_id: string;
  review_id: string;
  task_id: string;
  task_display_name: string;
  predicted_label: string;
  target_label: string;
  score: number;
  model_version: string;
  artifact_hash: string;
  decision: OsteologyReviewDecision;
  corrected_finding: string | null;
  comments: string | null;
  reviewer_id: string;
  review_status: string;
  created_at: string;
}

// ── Hybrid RAG Clinical Explanation Engine ──────────
export type RagScoreType = "calibrated_probability" | "uncalibrated_score";
export type RagEvidenceStatus = "supported" | "limited_evidence" | "abstained";
export type RagGenerationMode =
  | "llm_grounded"
  | "deterministic_kb"
  | "abstained_insufficient_evidence";

export interface RagFindingInput {
  label_id: string;
  display_name: string;
  score: number;
  threshold?: number | null;
  above_threshold: boolean;
  is_calibrated: boolean;
  score_type: RagScoreType;
  category?: string | null;
}

export interface RagAttributionInput {
  feature: string;
  display_name?: string | null;
  value: number;
  direction: "positive" | "negative" | "neutral";
}

export interface RagVisualExplanationInput {
  method: string;
  target_label?: string | null;
  status: "ok" | "unreliable" | "unavailable";
  fit_r2?: number | null;
  note?: string | null;
}

export interface ClinicalExplanationRequest {
  assessment_id?: string | null;
  specialty: "cardiology" | "pulmonology" | "osteology" | "neurology";
  modality: string;
  model_name: string;
  model_version: string;
  model_limitations?: string[];
  primary_prediction: string;
  probability_display: number;
  is_calibrated: boolean;
  score_type: RagScoreType;
  threshold?: number | null;
  low_confidence_flag?: boolean;
  findings?: RagFindingInput[];
  attributions?: RagAttributionInput[];
  visual_explanations?: RagVisualExplanationInput[];
  clinical_context?: Record<string, unknown>;
  force_refresh?: boolean;
}

export interface RagSourceCitation {
  citation_id: string;
  chunk_id: string;
  doc_id: string;
  title: string;
  source_org: string;
  source_url: string;
  license: string;
  publication_date: string;
  pmcid?: string | null;
  doi?: string | null;
  section: string;
  specialty: string;
  condition_tags: string[];
  modality: string;
  snippet: string;
  bm25_score?: number | null;
  dense_score?: number | null;
  rrf_score?: number | null;
  rerank_score?: number | null;
}

export interface RagFindingExplanation {
  label_id: string;
  display_name: string;
  score: number;
  score_type: RagScoreType;
  is_calibrated: boolean;
  threshold?: number | null;
  above_threshold: boolean;
  summary: string;
  clinical_significance: string;
  attribution_interpretation?: string | null;
  citation_ids: string[];
  evidence_status: RagEvidenceStatus;
}

export interface RagRetrievalTrace {
  queries: string[];
  filters_applied: Record<string, unknown>;
  retrieval_mode: string;
  sparse_backend: string;
  dense_backend: string;
  reranker_backend: string;
  embedding_model: string;
  reranker_model: string;
  bm25_hits: number;
  dense_hits: number;
  rrf_candidates: number;
  reranked_count: number;
  top_evidence_score?: number | null;
  abstained_reason?: string | null;
  latency_ms: number;
}

export interface RagCitationValidation {
  total_citations_emitted: number;
  valid_citations: number;
  stripped_invalid_citations: string[];
  citation_accuracy: number;
  flagged_unsupported_claims: string[];
  unsupported_claim_rate: number;
}

export interface ClinicalExplanationData {
  explanation_id: string;
  assessment_id?: string | null;
  specialty: "cardiology" | "pulmonology" | "osteology" | "neurology";
  modality: string;
  model_name: string;
  model_version: string;
  primary_prediction: string;
  probability_display: number;
  is_calibrated: boolean;
  score_type: RagScoreType;
  threshold?: number | null;
  clinical_summary: string;
  finding_explanations: RagFindingExplanation[];
  overall_clinical_significance: string;
  explainability_interpretation: string;
  uncertainty_and_limitations: string[];
  supporting_references: RagSourceCitation[];
  physician_review_status: string;
  generation_mode: RagGenerationMode;
  abstained: boolean;
  llm_provider: string;
  llm_model?: string | null;
  token_usage?: Record<string, number> | null;
  synthetic_demo_only?: boolean;
  cache_hit: boolean;
  kb_version: string;
  safety_notices: string[];
  citation_validation: RagCitationValidation;
  retrieval_trace: RagRetrievalTrace;
  created_at: string;
}

export interface ExplanationEngineStatus {
  enabled: boolean;
  kb_version?: string;
  document_count?: number;
  chunk_count?: number;
  chunks_by_specialty?: Record<string, number>;
  sparse_backend?: string;
  dense_backend?: string;
  embedding_model?: string;
  reranker_enabled?: boolean;
  reranker_model?: string;
  llm_provider?: string;
  llm_model?: string | null;
  synthetic_demo_only?: boolean;
}
