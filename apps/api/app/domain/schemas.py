"""Shared Pydantic schemas for MediXAI API request/response bodies.

Aligned with the ER diagram entities:
  User, Patient, Assessment, Explanation, Feedback, Report,
  Model, ModelVersion, AuditLog
"""
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator


# ── Response Envelope ─────────────────────────────────────────

class MetaInfo(BaseModel):
    model_config = {"protected_namespaces": ()}
    request_id: str | None = None
    model_version: str | None = None
    processing_time_ms: float | None = None


class SuccessResponse(BaseModel):
    """Standard success envelope."""
    status: str = "success"
    data: Any = None
    meta: MetaInfo = MetaInfo()


# ── Auth ──────────────────────────────────────────────────────

class LoginRequest(BaseModel):
    email: str
    password: str


class RegisterRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    email: str = Field(min_length=3, max_length=200)
    password: str = Field(min_length=6, max_length=128)
    role: str = Field(default="doctor", pattern="^(doctor|assistant|admin)$")
    department: str | None = None
    authorized_departments: list[str] | None = None
    registration_number: str | None = Field(default=None, max_length=64)
    phone: str | None = None


class AdminCreateDoctorRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    email: str = Field(min_length=3, max_length=200)
    password: str = Field(min_length=6, max_length=128)
    department: str = Field(min_length=1, max_length=64)
    authorized_departments: list[str] | None = None
    registration_number: str | None = Field(default=None, max_length=64)
    phone: str | None = None


class AdminCreateAssistantRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    email: str = Field(min_length=3, max_length=200)
    password: str = Field(min_length=6, max_length=128)
    department: str = Field(min_length=1, max_length=64)
    registration_number: str | None = Field(default=None, max_length=64)
    phone: str | None = None


class AssignDepartmentRequest(BaseModel):
    department: str = Field(min_length=1, max_length=64)


class AdminResetPasswordRequest(BaseModel):
    """Admin-initiated password reset payload (validated by password_policy without echoing secrets)."""
    new_password: str = Field(default="")
    confirm_password: str = Field(default="")


class ConfirmDepartmentRequest(BaseModel):
    department: str = Field(min_length=1, max_length=64)


class UserResponse(BaseModel):
    user_id: str
    name: str
    email: str
    role: str
    department: str | None = None
    authorized_departments: list[str] | None = None
    department_confirmed: bool = True
    registration_number: str | None = None
    phone: str | None = None
    is_active: bool
    created_at: datetime | None = None


class LoginResponse(BaseModel):
    status: str = "success"
    data: dict[str, Any]  # {user: UserResponse, token: str}
    meta: MetaInfo = MetaInfo()


# ── Patient ───────────────────────────────────────────────────

class PatientCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    patient_code: str | None = None  # auto-generated if not provided
    date_of_birth: str | None = None
    gender: str | None = Field(default=None, pattern="^(male|female|other)$")
    phone: str | None = None
    address: str | None = None
    medical_history: str | None = None
    department: str | None = None

    @field_validator("gender", mode="before")
    @classmethod
    def normalize_gender(cls, v: Any) -> Any:
        if isinstance(v, str):
            cleaned = v.strip().lower()
            return cleaned or None
        return v


class PatientUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    patient_code: str | None = None
    date_of_birth: str | None = None
    gender: str | None = Field(default=None, pattern="^(male|female|other)$")
    phone: str | None = None
    address: str | None = None
    medical_history: str | None = None

    @field_validator("gender", mode="before")
    @classmethod
    def normalize_gender(cls, v: Any) -> Any:
        if isinstance(v, str):
            cleaned = v.strip().lower()
            return cleaned or None
        return v


class PatientResponse(BaseModel):
    patient_id: str
    patient_code: str
    name: str
    date_of_birth: str | None = None
    gender: str | None = None
    phone: str | None = None
    address: str | None = None
    medical_history: str | None = None
    department: str | None = None
    created_at: datetime | None = None


class PatientExtractedReportSaveRequest(BaseModel):
    """Reviewed document extraction batch and confirmed fields saved to patient intake."""
    specialty: str = Field(min_length=1, max_length=64)
    documents: list[dict[str, Any]] = Field(min_length=1, max_length=20)
    confirmed_fields: dict[str, Any] = Field(default_factory=dict)


class PatientReportResponse(BaseModel):
    report_id: str
    patient_id: str
    department: str
    uploaded_by: str | None = None
    report_kind: str
    filename: str
    mime_type: str
    size_bytes: int
    page_count: int = 1
    document_category: str | None = None
    category_label: str | None = None
    extraction_method: str | None = None
    report_date: str | None = None
    document_payload: dict[str, Any] | None = None
    confirmed_fields: dict[str, Any] | None = None
    has_file: bool = False
    created_at: datetime | None = None


# ── Assessment (Prediction) ───────────────────────────────────

class AssessmentCreate(BaseModel):
    """Input to create an assessment (prediction request)."""
    patient_id: str
    specialty: str
    input_data: dict[str, Any]  # clinical features or image reference


class PredictionData(BaseModel):
    label: str
    prediction_class: int | None = None
    probabilities: dict[str, float]
    probability_display: float
    low_confidence_flag: bool
    flag_threshold: float

    model_config = {"populate_by_name": True}


class ExplanationData(BaseModel):
    method: str
    feature_contributions: list[dict[str, Any]] | None = None
    force_plot: str | None = None
    summary_plot: str | None = None
    heatmap: str | None = None
    explanation_text: str
    disclaimers: list[str]


class AssessmentResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    assessment_id: str
    patient_id: str
    doctor_id: str
    specialty: str
    model_version: str | None = None
    prediction: PredictionData
    explanation: ExplanationData | None = None
    input_summary: dict[str, Any] | None = None
    has_feedback: bool = False
    has_report: bool = False
    created_at: datetime | None = None


class AssessmentListResponse(BaseModel):
    status: str = "success"
    data: list[AssessmentResponse]
    total: int
    meta: MetaInfo = MetaInfo()


# ── Feedback ──────────────────────────────────────────────────

class FeedbackRequest(BaseModel):
    decision: str = Field(description="'accept', 'reject', or 'correct'")
    corrected_diagnosis: str | None = Field(default=None, description="Required if decision is 'correct'")
    comments: str | None = Field(default=None, description="Optional clinical reasoning / notes")


class FeedbackResponse(BaseModel):
    feedback_id: str
    assessment_id: str
    doctor_id: str
    decision: str
    corrected_diagnosis: str | None = None
    comments: str | None = None
    review_status: str
    created_at: datetime | None = None


# ── Report ────────────────────────────────────────────────────

class ReportResponse(BaseModel):
    report_id: str
    assessment_id: str
    report_path: str
    generated_at: datetime | None = None


# ── Model & Model Version ────────────────────────────────────

class ModelResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    model_id: str
    model_name: str
    specialty: str
    input_type: str
    description: str | None = None
    framework: str | None = None
    is_active: bool
    versions: list[dict[str, Any]] = []


class ModelVersionResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    model_version_id: str
    model_id: str
    version_number: str
    training_data_info: dict[str, Any] | None = None
    evaluation_metrics: dict[str, Any] | None = None
    status: str
    created_at: datetime | None = None
    deployed_at: datetime | None = None


# ── Audit Log ─────────────────────────────────────────────────

class AuditLogResponse(BaseModel):
    log_id: str
    user_id: str | None = None
    action: str
    entity_type: str | None = None
    entity_id: str | None = None
    timestamp: datetime | None = None
    ip_address: str | None = None


# ── Schema Endpoint ───────────────────────────────────────────

class SchemaResponse(BaseModel):
    status: str = "success"
    data: dict[str, Any]
    meta: MetaInfo = MetaInfo()
