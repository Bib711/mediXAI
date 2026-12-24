"""Repository for Patient CRUD operations."""
import logging
from pathlib import Path
import uuid
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.domain.models import (
    Assessment,
    Explanation,
    Feedback,
    Patient,
    PatientReport,
    Report,
    RetrainingData,
)
from app.repository.base import BaseRepository

logger = logging.getLogger("medixai")


class PatientRepository(BaseRepository[Patient]):
    """Patient persistence operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Patient)

    async def create(self, data: dict[str, Any]) -> Patient:
        if not data.get("patient_code"):
            data["patient_code"] = f"PAT-{uuid.uuid4().hex[:8].upper()}"
        record = Patient(**data)
        self._session.add(record)
        await self._session.flush()
        return record

    async def get_by_id(self, patient_id: str) -> Patient | None:
        stmt = select(Patient).where(Patient.patient_id == patient_id)
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_code(self, patient_code: str) -> Patient | None:
        stmt = select(Patient).where(Patient.patient_code == patient_code)
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_patients(
        self,
        limit: int = 50,
        offset: int = 0,
        search: str | None = None,
        department: str | None = None,
    ) -> tuple[list[Patient], int]:
        stmt = select(Patient)
        count_stmt = select(func.count(Patient.patient_id))

        if department:
            norm_dept = department.strip().lower()
            stmt = stmt.where(func.lower(Patient.department) == norm_dept)
            count_stmt = count_stmt.where(func.lower(Patient.department) == norm_dept)

        if search:
            search_filter = Patient.name.ilike(f"%{search}%") | Patient.patient_code.ilike(f"%{search}%")
            stmt = stmt.where(search_filter)
            count_stmt = count_stmt.where(search_filter)

        total_result = await self._session.execute(count_stmt)
        total = total_result.scalar() or 0

        stmt = stmt.order_by(Patient.created_at.desc()).offset(offset).limit(limit)
        result = await self._session.execute(stmt)
        return list(result.scalars().all()), total

    async def update(self, patient_id: str, data: dict[str, Any]) -> Patient | None:
        patient = await self.get_by_id(patient_id)
        if not patient:
            return None
        for key, value in data.items():
            if hasattr(patient, key):
                setattr(patient, key, value)
        await self._session.flush()
        return patient

    async def delete_cascade(self, patient_id: str) -> dict[str, Any] | None:
        """Delete a patient and cascade-remove linked clinical assessments, feedback, reports, and training rows."""
        patient = await self.get_by_id(patient_id)
        if not patient:
            return None

        assess_rows = await self._session.execute(
            select(Assessment.assessment_id).where(Assessment.patient_id == patient_id)
        )
        assessment_ids = [row[0] for row in assess_rows.all()]

        deleted_feedback = 0
        if assessment_ids:
            fb_rows = await self._session.execute(
                select(Feedback.feedback_id).where(Feedback.assessment_id.in_(assessment_ids))
            )
            feedback_ids = [row[0] for row in fb_rows.all()]
            deleted_feedback = len(feedback_ids)

            if feedback_ids:
                await self._session.execute(
                    delete(RetrainingData).where(RetrainingData.feedback_id.in_(feedback_ids))
                )
            await self._session.execute(
                delete(Feedback).where(Feedback.assessment_id.in_(assessment_ids))
            )
            await self._session.execute(
                delete(Explanation).where(Explanation.assessment_id.in_(assessment_ids))
            )
            await self._session.execute(
                delete(Report).where(Report.assessment_id.in_(assessment_ids))
            )
            await self._session.execute(
                delete(Assessment).where(Assessment.assessment_id.in_(assessment_ids))
            )

        report_rows = await self._session.execute(
            select(PatientReport.file_path).where(PatientReport.patient_id == patient_id)
        )
        for (fp,) in report_rows.all():
            if fp:
                try:
                    Path(fp).unlink(missing_ok=True)
                except OSError:
                    logger.warning("Unable to delete intake file during patient cleanup")

        await self._session.execute(delete(PatientReport).where(PatientReport.patient_id == patient_id))
        await self._session.execute(delete(Patient).where(Patient.patient_id == patient_id))
        await self._session.flush()

        return {
            "patient_id": patient_id,
            "deleted_assessments": len(assessment_ids),
            "deleted_feedback": deleted_feedback,
        }

    async def create_report(self, data: dict[str, Any]) -> PatientReport:
        record = PatientReport(**data)
        self._session.add(record)
        await self._session.flush()
        return record

    async def list_reports(
        self,
        patient_id: str,
        department: str | None = None,
    ) -> list[PatientReport]:
        stmt = select(PatientReport).where(PatientReport.patient_id == patient_id)
        if department:
            stmt = stmt.where(func.lower(PatientReport.department) == department.strip().lower())
        stmt = stmt.order_by(PatientReport.created_at.desc())
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def get_report(self, patient_id: str, report_id: str) -> PatientReport | None:
        stmt = select(PatientReport).where(
            PatientReport.patient_id == patient_id,
            PatientReport.report_id == report_id,
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def delete_report(self, patient_id: str, report_id: str) -> PatientReport | None:
        record = await self.get_report(patient_id, report_id)
        if record is None:
            return None
        file_path = record.file_path
        await self._session.execute(
            delete(PatientReport).where(
                PatientReport.patient_id == patient_id,
                PatientReport.report_id == report_id,
            )
        )
        await self._session.flush()
        if file_path:
            try:
                Path(file_path).unlink(missing_ok=True)
            except OSError:
                logger.warning("Unable to delete intake file during report removal")
        return record
