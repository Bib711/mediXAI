"""API routes for assessment history and detail."""
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import error_response
from app.dependencies import (
    enforce_doctor_department,
    get_db,
    get_optional_authenticated_user,
    get_request_id,
)
from app.repository.assessment_repo import AssessmentRepository
from app.services.prediction_service import DEFAULT_DISCLAIMERS

router = APIRouter(prefix="/assessments", tags=["assessments"])


@router.get("", summary="List assessment history")
async def list_assessments(
    request: Request,
    specialty: str | None = Query(default=None),
    patient_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    user: dict | None = Depends(get_optional_authenticated_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """List assessments with optional filters and pagination (scoped to doctor's active department)."""
    request_id = get_request_id(request)
    repo = AssessmentRepository(db)

    active_dept = enforce_doctor_department(user, specialty, allow_admin=True)
    effective_specialty = active_dept if active_dept is not None else specialty

    items, total = await repo.list_assessments(
        specialty=effective_specialty, patient_id=patient_id, limit=limit, offset=offset
    )

    data = []
    for a in items:
        data.append({
            "assessment_id": a.assessment_id,
            "patient_id": a.patient_id,
            "patient_name": a.patient.name if a.patient else None,
            "patient_code": a.patient.patient_code if a.patient else None,
            "doctor_id": a.doctor_id,
            "specialty": a.specialty,
            "input_type": a.input_type,
            "model_version": a.model_version.version_number if a.model_version else None,
            "prediction": a.prediction,
            "prediction_class": a.prediction_class,
            "probability": a.probability,
            "low_confidence_flag": a.low_confidence_flag,
            "has_feedback": a.feedback is not None,
            "feedback_decision": a.feedback.decision if a.feedback else None,
            "has_explanation": a.explanation is not None,
            "has_report": a.report is not None,
            "created_at": a.created_at.isoformat() if a.created_at else None,
        })

    return {
        "status": "success",
        "data": data,
        "total": total,
        "meta": {"request_id": request_id},
    }


@router.get("/{assessment_id}", summary="Get assessment detail")
async def get_assessment(
    assessment_id: str,
    request: Request,
    user: dict | None = Depends(get_optional_authenticated_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Get a single assessment with explanation, patient summary, feedback, and report."""
    request_id = get_request_id(request)
    enforce_doctor_department(user, None, allow_admin=True)
    repo = AssessmentRepository(db)

    assessment = await repo.get_by_id(assessment_id)
    if not assessment:
        return error_response(404, "not_found", f"Assessment '{assessment_id}' not found.", request_id=request_id)

    enforce_doctor_department(user, assessment.specialty, allow_admin=True)

    data: dict[str, Any] = {
        "assessment_id": assessment.assessment_id,
        "patient_id": assessment.patient_id,
        "patient": {
            "patient_id": assessment.patient.patient_id,
            "patient_code": assessment.patient.patient_code,
            "name": assessment.patient.name,
            "gender": assessment.patient.gender,
        } if assessment.patient else None,
        "doctor_id": assessment.doctor_id,
        "specialty": assessment.specialty,
        "input_type": assessment.input_type,
        "model_version": assessment.model_version.version_number if assessment.model_version else None,
        "prediction": assessment.prediction,
        "prediction_class": assessment.prediction_class,
        "probability": assessment.probability,
        "class_probabilities": assessment.class_probabilities,
        "low_confidence_flag": assessment.low_confidence_flag,
        "flag_threshold": assessment.flag_threshold,
        "input_summary": assessment.input_summary,
        "created_at": assessment.created_at.isoformat() if assessment.created_at else None,
    }

    if assessment.explanation:
        ex = assessment.explanation
        data["explanation"] = {
            "explanation_id": ex.explanation_id,
            "method": ex.method,
            "feature_contributions": ex.feature_contributions,
            "heatmap_path": ex.heatmap_path,
            "explanation_text": ex.explanation_text,
            "disclaimers": DEFAULT_DISCLAIMERS,
            "generated_at": ex.generated_at.isoformat() if ex.generated_at else None,
        }
    else:
        data["explanation"] = None

    if assessment.feedback:
        fb = assessment.feedback
        data["feedback"] = {
            "feedback_id": fb.feedback_id,
            "decision": fb.decision,
            "corrected_diagnosis": fb.corrected_diagnosis,
            "comments": fb.comments,
            "review_status": fb.review_status,
            "created_at": fb.created_at.isoformat() if fb.created_at else None,
        }
    else:
        data["feedback"] = None

    if assessment.report:
        data["report"] = {
            "report_id": assessment.report.report_id,
            "report_path": assessment.report.report_path,
            "generated_at": assessment.report.generated_at.isoformat() if assessment.report.generated_at else None,
        }
    else:
        data["report"] = None

    return {"status": "success", "data": data, "meta": {"request_id": request_id}}
