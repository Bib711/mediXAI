"""Repository for Patient CRUD operations."""
import uuid
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.domain.models import Assessment, Explanation, Feedback, Patient, Report, RetrainingData
from app.repository.base import BaseRepository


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
        self, limit: int = 50, offset: int = 0, search: str | None = None
    ) -> tuple[list[Patient], int]:
        stmt = select(Patient)
        count_stmt = select(func.count(Patient.patient_id))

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

        await self._session.execute(delete(Patient).where(Patient.patient_id == patient_id))
        await self._session.flush()

        return {
            "patient_id": patient_id,
            "deleted_assessments": len(assessment_ids),
            "deleted_feedback": deleted_feedback,
        }
