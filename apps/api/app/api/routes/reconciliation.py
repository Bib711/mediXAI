"""API routes for side-by-side Cardiology RF + ECG evidence reconciliation & clinician resolution."""
from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.errors import ForbiddenError, InputValidationError, ResourceNotFoundError
from app.dependencies import (
    enforce_doctor_department,
    get_current_user,
    get_db,
    get_optional_authenticated_user,
    get_request_id,
)
from app.domain.models import Assessment, CardiologyReview
from app.repository.assessment_repo import AssessmentRepository
from app.repository.audit_repo import AuditLogRepository
from app.repository.patient_repo import PatientRepository
from app.specialties.cardiology.reconciliation import (
    EcgEvidence,
    RfEvidence,
    parse_iso_datetime,
    reconcile_cardiology_evidence,
)

router = APIRouter(prefix="/specialties/cardiology", tags=["cardiology-reconciliation"])


class ReconcileRequest(BaseModel):
    rf_assessment_id: str | None = None
    ecg_assessment_id: str | None = None


class CreateCardiologyReviewRequest(BaseModel):
    patient_id: str
    rf_assessment_id: str | None = None
    ecg_assessment_id: str | None = None
    resolution: Literal["rf_consistent", "ecg_consistent", "both", "neither", "undecided"]
    clinician_first_mode: bool = False
    pre_reveal_impression: str | None = Field(default=None, max_length=2000)
    comments: str | None = Field(default=None, max_length=2000)


def _assessment_to_rf_evidence(assessment: Assessment) -> RfEvidence:
    probs = assessment.class_probabilities or {}
    prob_disease = float(probs.get("disease", assessment.probability if assessment.prediction_class == 1 else 1.0 - float(assessment.probability)))
    summary = assessment.input_summary or {}
    raw_restecg = summary.get("Resting ECG")
    restecg_val: int | None = None
    if isinstance(raw_restecg, int) and raw_restecg in (0, 1, 2):
        restecg_val = raw_restecg
    elif isinstance(raw_restecg, str) and raw_restecg.strip().isdigit():
        parsed = int(raw_restecg.strip())
        if parsed in (0, 1, 2):
            restecg_val = parsed
    return RfEvidence(
        assessment_id=assessment.assessment_id,
        prediction_class=int(assessment.prediction_class or 0),
        probability_disease=prob_disease,
        probability_display=float(assessment.probability),
        low_confidence_flag=bool(assessment.low_confidence_flag),
        flag_threshold=float(assessment.flag_threshold or 0.65),
        restecg=restecg_val,
        created_at=assessment.created_at,
        model_version=assessment.model_version.version_number if assessment.model_version else None,
    )


def _assessment_to_ecg_evidence(assessment: Assessment) -> EcgEvidence:
    summary = assessment.input_summary or {}
    scores = {str(k): float(v) for k, v in (assessment.class_probabilities or {}).items()}
    thresholds = {str(k): float(v) for k, v in (summary.get("thresholds") or {}).items()}
    flagged = tuple(str(x) for x in (summary.get("flagged_labels") or []))
    acquired_at = parse_iso_datetime(summary.get("acquired_at"))
    return EcgEvidence(
        assessment_id=assessment.assessment_id,
        flagged_labels=flagged,
        scores=scores,
        thresholds=thresholds,
        acquired_at=acquired_at,
        created_at=assessment.created_at,
        model_version=assessment.model_version.version_number if assessment.model_version else None,
    )


async def _load_and_reconcile(
    db: AsyncSession,
    *,
    rf_assessment_id: str | None,
    ecg_assessment_id: str | None,
    expected_patient_id: str | None = None,
) -> tuple[dict[str, Any], Assessment | None, Assessment | None]:
    if not rf_assessment_id and not ecg_assessment_id:
        raise InputValidationError(
            "Provide at least one of 'rf_assessment_id' or 'ecg_assessment_id'."
        )

    repo = AssessmentRepository(db)
    rf_row: Assessment | None = None
    ecg_row: Assessment | None = None

    if rf_assessment_id:
        rf_row = await repo.get_by_id(rf_assessment_id)
        if rf_row is None:
            raise ResourceNotFoundError(f"RF assessment '{rf_assessment_id}' not found.")
        if rf_row.specialty != "cardiology" or rf_row.input_type != "clinical":
            raise InputValidationError(
                f"Assessment '{rf_assessment_id}' is not a Cardiology clinical-parameter (RF) assessment."
            )
        if expected_patient_id and rf_row.patient_id != expected_patient_id:
            raise ForbiddenError("RF assessment does not belong to the specified patient.")

    if ecg_assessment_id:
        ecg_row = await repo.get_by_id(ecg_assessment_id)
        if ecg_row is None:
            raise ResourceNotFoundError(f"ECG assessment '{ecg_assessment_id}' not found.")
        if ecg_row.specialty != "cardiology" or ecg_row.input_type != "ecg":
            raise InputValidationError(
                f"Assessment '{ecg_assessment_id}' is not a Cardiology 12-lead ECG assessment."
            )
        if expected_patient_id and ecg_row.patient_id != expected_patient_id:
            raise ForbiddenError("ECG assessment does not belong to the specified patient.")

    if rf_row is not None and ecg_row is not None and rf_row.patient_id != ecg_row.patient_id:
        raise InputValidationError(
            "RF and ECG assessments must belong to the same patient for reconciliation."
        )

    result = reconcile_cardiology_evidence(
        rf=_assessment_to_rf_evidence(rf_row) if rf_row is not None else None,
        ecg=_assessment_to_ecg_evidence(ecg_row) if ecg_row is not None else None,
        window_hours=get_settings().reconciliation_window_hours,
    )
    return result, rf_row, ecg_row


def _serialize_review(row: CardiologyReview) -> dict[str, Any]:
    return {
        "review_id": row.review_id,
        "patient_id": row.patient_id,
        "doctor_id": row.doctor_id,
        "rf_assessment_id": row.rf_assessment_id,
        "ecg_assessment_id": row.ecg_assessment_id,
        "rule_version": row.rule_version,
        "reconciliation_state": row.reconciliation_state,
        "reconciliation_snapshot": row.reconciliation_snapshot,
        "clinician_first_mode": row.clinician_first_mode,
        "pre_reveal_impression": row.pre_reveal_impression,
        "resolution": row.resolution,
        "comments": row.comments,
        "review_status": row.review_status,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


@router.post(
    "/reconcile",
    summary="Compute side-by-side RF + ECG reconciliation state (no combined score)",
)
async def compute_cardiology_reconciliation(
    body: ReconcileRequest,
    request: Request,
    user: dict | None = Depends(get_optional_authenticated_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Compare existing Cardiology RF and ECG assessments via the versioned rule engine."""
    enforce_doctor_department(user, "cardiology", allow_admin=True)
    result, _, _ = await _load_and_reconcile(
        db,
        rf_assessment_id=body.rf_assessment_id,
        ecg_assessment_id=body.ecg_assessment_id,
    )
    return {
        "status": "success",
        "data": result,
        "meta": {"request_id": get_request_id(request)},
    }


@router.post(
    "/reviews",
    summary="Save clinician reconciliation resolution for Cardiology RF + ECG evidence",
)
async def create_cardiology_review(
    body: CreateCardiologyReviewRequest,
    request: Request,
    current_user: dict[str, Any] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Persist clinician reconciliation decision with review_status='pending'."""
    enforce_doctor_department(current_user, "cardiology", allow_admin=False)

    patient = await PatientRepository(db).get_by_id(body.patient_id)
    if patient is None:
        raise ResourceNotFoundError(f"Patient '{body.patient_id}' not found.")
    if patient.department and patient.department.strip().lower() != "cardiology":
        raise ForbiddenError("Patient does not belong to the Cardiology department.")

    snapshot, rf_row, ecg_row = await _load_and_reconcile(
        db,
        rf_assessment_id=body.rf_assessment_id,
        ecg_assessment_id=body.ecg_assessment_id,
        expected_patient_id=body.patient_id,
    )

    review = CardiologyReview(
        patient_id=body.patient_id,
        doctor_id=current_user["id"],
        rf_assessment_id=rf_row.assessment_id if rf_row else None,
        ecg_assessment_id=ecg_row.assessment_id if ecg_row else None,
        rule_version=snapshot["rule_version"],
        reconciliation_state=snapshot["state"],
        reconciliation_snapshot=snapshot,
        clinician_first_mode=bool(body.clinician_first_mode),
        pre_reveal_impression=(body.pre_reveal_impression or "").strip() or None,
        resolution=body.resolution,
        comments=(body.comments or "").strip() or None,
        review_status="pending",
    )
    db.add(review)
    await db.flush()

    await AuditLogRepository(db).create(
        {
            "user_id": current_user["id"],
            "action": "cardiology_reconciliation_review_saved",
            "entity_type": "cardiology_review",
            "entity_id": review.review_id,
            "ip_address": request.client.host if request.client else None,
        }
    )

    return {
        "status": "success",
        "data": _serialize_review(review),
        "meta": {"request_id": get_request_id(request)},
    }


@router.get(
    "/reviews",
    summary="List saved Cardiology RF + ECG reconciliation reviews",
)
async def list_cardiology_reviews(
    request: Request,
    patient_id: str | None = Query(default=None),
    user: dict | None = Depends(get_optional_authenticated_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """List saved reconciliation reviews for Cardiology doctors or admins."""
    enforce_doctor_department(user, "cardiology", allow_admin=True)
    stmt = select(CardiologyReview).order_by(CardiologyReview.created_at.desc())
    if patient_id:
        stmt = stmt.where(CardiologyReview.patient_id == patient_id)
    rows = list((await db.execute(stmt)).scalars().all())
    return {
        "status": "success",
        "data": [_serialize_review(r) for r in rows],
        "total": len(rows),
        "meta": {"request_id": get_request_id(request)},
    }


@router.get(
    "/reviews/{review_id}",
    summary="Get a single Cardiology reconciliation review",
)
async def get_cardiology_review(
    review_id: str,
    request: Request,
    user: dict | None = Depends(get_optional_authenticated_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    enforce_doctor_department(user, "cardiology", allow_admin=True)
    row = (
        await db.execute(select(CardiologyReview).where(CardiologyReview.review_id == review_id))
    ).scalar_one_or_none()
    if row is None:
        raise ResourceNotFoundError(f"Cardiology review '{review_id}' not found.")
    return {
        "status": "success",
        "data": _serialize_review(row),
        "meta": {"request_id": get_request_id(request)},
    }
