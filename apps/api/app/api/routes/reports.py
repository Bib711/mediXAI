"""API routes for clinical report generation."""
import logging
from typing import Any

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import FeedbackError
from app.dependencies import enforce_doctor_department, get_current_user, get_db, get_request_id
from app.repository.assessment_repo import AssessmentRepository
from app.repository.report_repo import ReportRepository
from app.repository.audit_repo import AuditLogRepository
from app.services.report_service import ReportService

logger = logging.getLogger("medixai")

router = APIRouter(prefix="/assessments", tags=["reports"])


@router.post("/{assessment_id}/report", summary="Generate clinical report")
async def generate_report(
    assessment_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db),
    user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    """Generate a clinical PDF report for an assessment."""
    request_id = get_request_id(request)

    assessment_repo = AssessmentRepository(db)
    assessment = await assessment_repo.get_by_id(assessment_id)
    enforce_doctor_department(
        user, assessment.specialty if assessment else None, allow_admin=False
    )
    report_repo = ReportRepository(db)
    audit_repo = AuditLogRepository(db)
    service = ReportService(report_repo, assessment_repo, audit_repo)

    try:
        result = await service.generate_report(
            assessment_id=assessment_id,
            doctor_id=user.get("id"),
            request_id=request_id,
        )
    except ValueError as e:
        raise FeedbackError(str(e))

    return result
