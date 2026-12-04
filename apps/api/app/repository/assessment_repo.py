"""Repository for Assessment (prediction) operations."""
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.domain.models import Assessment, Explanation
from app.repository.base import BaseRepository


class AssessmentRepository(BaseRepository[Assessment]):
    """Assessment persistence — replaces old PredictionRepository."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Assessment)

    async def create(self, data: dict[str, Any]) -> Assessment:
        record = Assessment(**data)
        self._session.add(record)
        await self._session.flush()
        return record

    async def save_explanation(self, data: dict[str, Any]) -> Explanation:
        record = Explanation(**data)
        self._session.add(record)
        await self._session.flush()
        return record

    async def get_by_id(self, assessment_id: str) -> Assessment | None:
        stmt = (
            select(Assessment)
            .options(
                selectinload(Assessment.explanation),
                selectinload(Assessment.feedback),
                selectinload(Assessment.report),
                selectinload(Assessment.patient),
                selectinload(Assessment.model_version),
            )
            .where(Assessment.assessment_id == assessment_id)
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_assessments(
        self,
        specialty: str | None = None,
        patient_id: str | None = None,
        doctor_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[Assessment], int]:
        stmt = select(Assessment).options(
            selectinload(Assessment.explanation),
            selectinload(Assessment.feedback),
            selectinload(Assessment.report),
            selectinload(Assessment.patient),
            selectinload(Assessment.model_version),
        )
        count_stmt = select(func.count(Assessment.assessment_id))

        if specialty:
            stmt = stmt.where(Assessment.specialty == specialty)
            count_stmt = count_stmt.where(Assessment.specialty == specialty)
        if patient_id:
            stmt = stmt.where(Assessment.patient_id == patient_id)
            count_stmt = count_stmt.where(Assessment.patient_id == patient_id)
        if doctor_id:
            stmt = stmt.where(Assessment.doctor_id == doctor_id)
            count_stmt = count_stmt.where(Assessment.doctor_id == doctor_id)

        total_result = await self._session.execute(count_stmt)
        total = total_result.scalar() or 0

        stmt = stmt.order_by(Assessment.created_at.desc()).offset(offset).limit(limit)
        result = await self._session.execute(stmt)
        return list(result.scalars().all()), total

    async def find_by_input_hash(
        self, input_hash: str, within_seconds: int = 5
    ) -> Assessment | None:
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=within_seconds)
        stmt = (
            select(Assessment)
            .options(
                selectinload(Assessment.explanation),
                selectinload(Assessment.model_version),
            )
            .where(
                Assessment.input_hash == input_hash,
                Assessment.created_at >= cutoff,
            )
            .order_by(Assessment.created_at.desc())
            .limit(1)
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()
