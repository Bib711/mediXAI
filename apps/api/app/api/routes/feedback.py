"""API routes for feedback on assessments."""
import logging
from typing import Any

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import FeedbackError
from app.dependencies import get_db, get_current_user, get_request_id
from app.domain.schemas import FeedbackRequest
from app.repository.assessment_repo import AssessmentRepository
from app.repository.feedback_repo import FeedbackRepository
from app.repository.audit_repo import AuditLogRepository
from app.services.feedback_service import FeedbackService

logger = logging.getLogger("medixai")

router = APIRouter(prefix="/assessments", tags=["feedback"])


@router.post("/{assessment_id}/feedback", summary="Submit feedback on an assessment")
async def submit_feedback(
    assessment_id: str,
    body: FeedbackRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    """Submit doctor feedback (accept/reject/correct) on an assessment."""
    request_id = get_request_id(request)

    assessment_repo = AssessmentRepository(db)
    feedback_repo = FeedbackRepository(db)
    audit_repo = AuditLogRepository(db)
    service = FeedbackService(feedback_repo, assessment_repo, audit_repo)

    try:
        result = await service.submit_feedback(
            assessment_id=assessment_id,
            doctor_id=user.get("id"),
            decision=body.decision,
            corrected_diagnosis=body.corrected_diagnosis,
            comments=body.comments,
            request_id=request_id,
        )
    except ValueError as e:
        raise FeedbackError(str(e))

    return result


@router.get("/{assessment_id}/feedback", summary="Get feedback for an assessment")
async def get_feedback(
    assessment_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Get feedback for an assessment."""
    request_id = get_request_id(request)
    feedback_repo = FeedbackRepository(db)

    feedback = await feedback_repo.get_by_assessment_id(assessment_id)
    if not feedback:
        from app.core.errors import error_response
        return error_response(404, "not_found", f"No feedback for assessment '{assessment_id}'.", request_id=request_id)

    return {
        "status": "success",
        "data": {
            "feedback_id": feedback.feedback_id,
            "assessment_id": feedback.assessment_id,
            "doctor_id": feedback.doctor_id,
            "decision": feedback.decision,
            "corrected_diagnosis": feedback.corrected_diagnosis,
            "comments": feedback.comments,
            "review_status": feedback.review_status,
            "created_at": feedback.created_at.isoformat() if feedback.created_at else None,
        },
        "meta": {"request_id": request_id},
    }
