"""SQLAlchemy ORM models for MediXAI.

Matches the MediXAI Entity Relationship Diagram (SRS):
  11 tables: User, Patient, Assessment, Explanation, Model, ModelVersion,
  Feedback, Report, AuditLog, RetrainingData, RetrainingRun

All relationships, foreign keys, and constraints mirror the ER diagram exactly.
"""
import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    Column, String, Float, Integer, Boolean, DateTime, Text,
    ForeignKey, JSON, Index, UniqueConstraint,
)
from sqlalchemy.orm import relationship

from app.database import Base


def _uuid() -> str:
    return str(uuid.uuid4())


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ──────────────────────────────────────────────────────────────
# USER  (Doctor / Admin)
# ──────────────────────────────────────────────────────────────
class User(Base):
    """Platform user — Doctor or Administrator."""
    __tablename__ = "users"

    user_id = Column(String, primary_key=True, default=_uuid)
    name = Column(String, nullable=False)
    email = Column(String, nullable=False, unique=True, index=True)
    password_hash = Column(String, nullable=False)
    role = Column(String, nullable=False, default="doctor")  # doctor | admin
    department = Column(String, nullable=True)
    authorized_departments = Column(JSON, nullable=True)
    department_confirmed = Column(Boolean, nullable=False, default=True)
    registration_number = Column(String, nullable=True)
    phone = Column(String, nullable=True)
    is_active = Column(Boolean, nullable=False, default=True)
    token_version = Column(Integer, nullable=False, default=1, server_default="1")
    password_changed_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime, default=_utcnow, nullable=False)

    # Relationships
    patients_created = relationship("Patient", back_populates="created_by_user")
    assessments = relationship("Assessment", back_populates="doctor")
    feedbacks = relationship("Feedback", back_populates="doctor")
    audit_logs = relationship("AuditLog", back_populates="user")


# ──────────────────────────────────────────────────────────────
# PATIENT
# ──────────────────────────────────────────────────────────────
class Patient(Base):
    """Patient record — pseudonymous via patient_code."""
    __tablename__ = "patients"

    patient_id = Column(String, primary_key=True, default=_uuid)
    patient_code = Column(String, nullable=False, unique=True, index=True)
    name = Column(String, nullable=False)
    date_of_birth = Column(DateTime, nullable=True)
    gender = Column(String, nullable=True)  # male | female | other
    phone = Column(String, nullable=True)
    address = Column(Text, nullable=True)
    medical_history = Column(Text, nullable=True)
    department = Column(String, nullable=True, index=True)
    created_by = Column(String, ForeignKey("users.user_id"), nullable=True)
    created_at = Column(DateTime, default=_utcnow, nullable=False)

    # Relationships
    created_by_user = relationship("User", back_populates="patients_created")
    assessments = relationship("Assessment", back_populates="patient")
    reports = relationship("PatientReport", back_populates="patient")


# ──────────────────────────────────────────────────────────────
# PATIENT_REPORT  (intake-attached reports, extracted fields & scans)
# ──────────────────────────────────────────────────────────────
class PatientReport(Base):
    """Patient-linked uploaded report, extracted intake fields, or intake scan."""
    __tablename__ = "patient_reports"

    report_id = Column(String, primary_key=True, default=_uuid)
    patient_id = Column(String, ForeignKey("patients.patient_id"), nullable=False, index=True)
    department = Column(String, nullable=False, index=True)
    uploaded_by = Column(String, ForeignKey("users.user_id"), nullable=True)
    report_kind = Column(String, nullable=False)  # extracted_document | chest_xray
    filename = Column(String, nullable=False)
    mime_type = Column(String, nullable=False)
    size_bytes = Column(Integer, nullable=False)
    page_count = Column(Integer, nullable=False, default=1)
    document_category = Column(String, nullable=True)
    category_label = Column(String, nullable=True)
    extraction_method = Column(String, nullable=True)
    report_date = Column(String, nullable=True)
    document_payload = Column(JSON, nullable=True)
    confirmed_fields = Column(JSON, nullable=True)
    file_path = Column(String, nullable=True)
    created_at = Column(DateTime, default=_utcnow, nullable=False)

    # Relationships
    patient = relationship("Patient", back_populates="reports")


# ──────────────────────────────────────────────────────────────
# MODEL  (AI model definition — one per specialty + model_key)
# ──────────────────────────────────────────────────────────────
class Model(Base):
    """AI model definition — supports multiple modalities per specialty via model_key."""
    __tablename__ = "models"
    __table_args__ = (
        UniqueConstraint("specialty", "model_key", name="uq_models_specialty_model_key"),
    )

    model_id = Column(String, primary_key=True, default=_uuid)
    model_name = Column(String, nullable=False)
    specialty = Column(String, nullable=False, index=True)
    model_key = Column(String, nullable=False, index=True, default="default")
    input_type = Column(String, nullable=False, default="clinical")  # clinical | image | ecg
    description = Column(Text, nullable=True)
    framework = Column(String, nullable=True)  # sklearn | pytorch | tensorflow
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime, default=_utcnow, nullable=False)

    # Relationships
    versions = relationship("ModelVersion", back_populates="model")
    retraining_runs = relationship("RetrainingRun", back_populates="model")


# ──────────────────────────────────────────────────────────────
# MODEL_VERSION
# ──────────────────────────────────────────────────────────────
class ModelVersion(Base):
    """A specific trained version of a model.

    Status lifecycle: Draft -> Approved -> Deployed
    Only one version per model should be 'Deployed' at a time.
    """
    __tablename__ = "model_versions"

    model_version_id = Column(String, primary_key=True, default=_uuid)
    model_id = Column(String, ForeignKey("models.model_id"), nullable=False, index=True)
    version_number = Column(String, nullable=False)  # e.g. "1.0.0"
    training_data_info = Column(JSON, nullable=True)  # dataset name, size, source
    evaluation_metrics = Column(JSON, nullable=True)  # accuracy, precision, recall, etc.
    status = Column(String, nullable=False, default="draft")  # draft | approved | deployed
    artifact_path = Column(String, nullable=True)  # path to model.joblib
    artifact_hash = Column(String, nullable=True)  # SHA-256 of model file
    created_at = Column(DateTime, default=_utcnow, nullable=False)
    deployed_at = Column(DateTime, nullable=True)

    # Relationships
    model = relationship("Model", back_populates="versions")
    assessments = relationship("Assessment", back_populates="model_version")


# ──────────────────────────────────────────────────────────────
# ASSESSMENT  (was PredictionRecord)
# ──────────────────────────────────────────────────────────────
class Assessment(Base):
    """A prediction assessment — core entity linking patient, doctor, and model.

    Replaces the old PredictionRecord with proper FK relationships
    matching the ER diagram.
    """
    __tablename__ = "assessments"

    assessment_id = Column(String, primary_key=True, default=_uuid)
    patient_id = Column(String, ForeignKey("patients.patient_id"), nullable=False, index=True)
    doctor_id = Column(String, ForeignKey("users.user_id"), nullable=False, index=True)
    model_version_id = Column(String, ForeignKey("model_versions.model_version_id"), nullable=True)
    specialty = Column(String, nullable=False, index=True)
    input_type = Column(String, nullable=False, default="clinical")  # clinical | image
    prediction = Column(String, nullable=False)  # prediction label
    prediction_class = Column(Integer, nullable=True)
    probability = Column(Float, nullable=False)
    class_probabilities = Column(JSON, nullable=True)
    low_confidence_flag = Column(Boolean, nullable=False, default=False)
    flag_threshold = Column(Float, nullable=True)
    input_summary = Column(JSON, nullable=True)  # echo of processed input
    input_hash = Column(String, nullable=True, index=True)  # duplicate detection
    request_id = Column(String, nullable=True)
    created_at = Column(DateTime, default=_utcnow, nullable=False)

    # Relationships
    patient = relationship("Patient", back_populates="assessments")
    doctor = relationship("User", back_populates="assessments")
    model_version = relationship("ModelVersion", back_populates="assessments")
    explanation = relationship("Explanation", back_populates="assessment", uselist=False)
    feedback = relationship("Feedback", back_populates="assessment", uselist=False)
    report = relationship("Report", back_populates="assessment", uselist=False)


# ──────────────────────────────────────────────────────────────
# EXPLANATION  (now a separate table, 1:1 with Assessment)
# ──────────────────────────────────────────────────────────────
class Explanation(Base):
    """XAI explanation for an assessment — SHAP, LIME, or Grad-CAM."""
    __tablename__ = "explanations"

    explanation_id = Column(String, primary_key=True, default=_uuid)
    assessment_id = Column(String, ForeignKey("assessments.assessment_id"), nullable=False, unique=True)
    method = Column(String, nullable=False)  # shap | lime | grad_cam
    feature_contributions = Column(JSON, nullable=True)  # list of {feature, value, direction}
    heatmap_path = Column(String, nullable=True)  # for Grad-CAM image path
    explanation_text = Column(Text, nullable=True)
    generated_at = Column(DateTime, default=_utcnow, nullable=False)

    # Relationships
    assessment = relationship("Assessment", back_populates="explanation")


# ──────────────────────────────────────────────────────────────
# FEEDBACK  (re-linked to Assessment)
# ──────────────────────────────────────────────────────────────
class Feedback(Base):
    """Doctor feedback on an assessment.

    decision: Accept / Reject / Correct
    review_status lifecycle: Pending -> Verified -> Rejected
    """
    __tablename__ = "feedback"

    feedback_id = Column(String, primary_key=True, default=_uuid)
    assessment_id = Column(String, ForeignKey("assessments.assessment_id"), nullable=False, unique=True)
    doctor_id = Column(String, ForeignKey("users.user_id"), nullable=False)
    decision = Column(String, nullable=False)  # accept | reject | correct
    corrected_diagnosis = Column(String, nullable=True)
    comments = Column(Text, nullable=True)
    review_status = Column(String, nullable=False, default="pending")  # pending | verified | rejected
    created_at = Column(DateTime, default=_utcnow, nullable=False)

    # Relationships
    assessment = relationship("Assessment", back_populates="feedback")
    doctor = relationship("User", back_populates="feedbacks")
    retraining_data = relationship("RetrainingData", back_populates="feedback")


# ──────────────────────────────────────────────────────────────
# REPORT  (clinical PDF report)
# ──────────────────────────────────────────────────────────────
class Report(Base):
    """Generated clinical PDF report for an assessment."""
    __tablename__ = "reports"

    report_id = Column(String, primary_key=True, default=_uuid)
    assessment_id = Column(String, ForeignKey("assessments.assessment_id"), nullable=False, unique=True)
    report_path = Column(String, nullable=False)  # file path to PDF
    generated_at = Column(DateTime, default=_utcnow, nullable=False)

    # Relationships
    assessment = relationship("Assessment", back_populates="report")


# ──────────────────────────────────────────────────────────────
# AUDIT_LOG  (persistent audit trail)
# ──────────────────────────────────────────────────────────────
class AuditLog(Base):
    """Persistent audit log — tracks all significant actions.

    WARNING: Never include patient PII or clinical data in audit entries.
    """
    __tablename__ = "audit_logs"

    log_id = Column(String, primary_key=True, default=_uuid)
    user_id = Column(String, ForeignKey("users.user_id"), nullable=True)
    action = Column(String, nullable=False)  # e.g. "assessment_created", "feedback_submitted"
    entity_type = Column(String, nullable=True)  # e.g. "assessment", "patient", "model"
    entity_id = Column(String, nullable=True)  # ID of affected entity
    timestamp = Column(DateTime, default=_utcnow, nullable=False, index=True)
    ip_address = Column(String, nullable=True)

    # Relationships
    user = relationship("User", back_populates="audit_logs")

    __table_args__ = (
        Index("ix_audit_entity", "entity_type", "entity_id"),
    )


# ──────────────────────────────────────────────────────────────
# RETRAINING_DATA  (approved feedback for retraining)
# ──────────────────────────────────────────────────────────────
class RetrainingData(Base):
    """Verified feedback data approved for model retraining.

    Only feedback with review_status='verified' should be added here.
    """
    __tablename__ = "retraining_data"

    data_id = Column(String, primary_key=True, default=_uuid)
    feedback_id = Column(String, ForeignKey("feedback.feedback_id"), nullable=False)
    data_type = Column(String, nullable=False, default="clinical")  # clinical | image
    data_path = Column(String, nullable=True)  # path to stored input data
    label = Column(String, nullable=True)  # corrected label for training
    added_at = Column(DateTime, default=_utcnow, nullable=False)

    # Relationships
    feedback = relationship("Feedback", back_populates="retraining_data")


# ──────────────────────────────────────────────────────────────
# CARDIOLOGY_REVIEW  (side-by-side RF + ECG reconciliation record)
# ──────────────────────────────────────────────────────────────
class CardiologyReview(Base):
    """Clinician resolution of side-by-side Cardiology RF and 12-lead ECG evidence.

    Stores structured scores and rule state only — never raw ECG waveforms and never
    any fused/combined probability.
    """
    __tablename__ = "cardiology_reviews"

    review_id = Column(String, primary_key=True, default=_uuid)
    patient_id = Column(String, ForeignKey("patients.patient_id"), nullable=False, index=True)
    doctor_id = Column(String, ForeignKey("users.user_id"), nullable=False, index=True)
    rf_assessment_id = Column(String, ForeignKey("assessments.assessment_id"), nullable=True)
    ecg_assessment_id = Column(String, ForeignKey("assessments.assessment_id"), nullable=True)
    rule_version = Column(String, nullable=False)
    reconciliation_state = Column(String, nullable=False)  # A | B | C | D | E | F
    reconciliation_snapshot = Column(JSON, nullable=False)
    clinician_first_mode = Column(Boolean, nullable=False, default=False)
    pre_reveal_impression = Column(Text, nullable=True)
    resolution = Column(String, nullable=False)  # rf_consistent | ecg_consistent | both | neither | undecided
    comments = Column(Text, nullable=True)
    review_status = Column(String, nullable=False, default="pending")  # pending | verified | rejected
    created_at = Column(DateTime, default=_utcnow, nullable=False)


# ──────────────────────────────────────────────────────────────
# RETRAINING_RUN  (offline retraining execution)
# ──────────────────────────────────────────────────────────────
class RetrainingRun(Base):
    """Record of an offline retraining execution.

    Status lifecycle: In Progress -> Completed / Failed
    Admin approves successful runs to deploy new model versions.
    """
    __tablename__ = "retraining_runs"

    run_id = Column(String, primary_key=True, default=_uuid)
    model_id = Column(String, ForeignKey("models.model_id"), nullable=False)
    dataset_size = Column(Integer, nullable=True)
    evaluation_metrics = Column(JSON, nullable=True)
    status = Column(String, nullable=False, default="in_progress")  # in_progress | completed | failed
    created_at = Column(DateTime, default=_utcnow, nullable=False)

    # Relationships
    model = relationship("Model", back_populates="retraining_runs")
