"""Report service — generates clinical PDF reports.

This milestone: creates a placeholder report record.
Future: actual PDF generation with prediction + explanation content.
"""
import logging
import os
import uuid
from typing import Any

from app.repository.report_repo import ReportRepository
from app.repository.assessment_repo import AssessmentRepository
from app.repository.audit_repo import AuditLogRepository

logger = logging.getLogger("medixai")


class ReportService:
    def __init__(
        self,
        report_repo: ReportRepository,
        assessment_repo: AssessmentRepository,
        audit_repo: AuditLogRepository | None = None,
    ):
        self._report_repo = report_repo
        self._assessment_repo = assessment_repo
        self._audit_repo = audit_repo

    async def generate_report(
        self,
        assessment_id: str,
        doctor_id: str,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        # Verify assessment exists
        assessment = await self._assessment_repo.get_by_id(assessment_id)
        if not assessment:
            raise ValueError(f"Assessment '{assessment_id}' not found.")

        # Check if report already exists
        existing = await self._report_repo.get_by_assessment_id(assessment_id)
        if existing:
            return {
                "status": "success",
                "data": {
                    "report_id": existing.report_id,
                    "assessment_id": assessment_id,
                    "report_path": existing.report_path,
                    "generated_at": existing.generated_at.isoformat() if existing.generated_at else None,
                },
                "meta": {"request_id": request_id},
            }

        # Generate report path (placeholder for actual PDF generation)
        report_filename = f"report_{assessment_id}_{uuid.uuid4().hex[:8]}.pdf"
        report_path = os.path.join("reports", report_filename)

        # TODO: Actual PDF generation with prediction + explanation content
        # For now, we just create the record. PDF generation to be implemented
        # with a library like ReportLab or WeasyPrint.

        report = await self._report_repo.create({
            "assessment_id": assessment_id,
            "report_path": report_path,
        })

        # Audit
        if self._audit_repo:
            await self._audit_repo.create({
                "user_id": doctor_id,
                "action": "report_generated",
                "entity_type": "report",
                "entity_id": report.report_id,
            })

        logger.info(f"Report generated: {report.report_id} for assessment {assessment_id}")

        return {
            "status": "success",
            "data": {
                "report_id": report.report_id,
                "assessment_id": assessment_id,
                "report_path": report.report_path,
                "generated_at": report.generated_at.isoformat() if report.generated_at else None,
            },
            "meta": {"request_id": request_id},
        }
