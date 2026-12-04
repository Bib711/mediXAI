"""Repository for Report operations."""
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.domain.models import Report
from app.repository.base import BaseRepository


class ReportRepository(BaseRepository[Report]):
    """Clinical report persistence."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Report)

    async def create(self, data: dict[str, Any]) -> Report:
        record = Report(**data)
        self._session.add(record)
        await self._session.flush()
        return record

    async def get_by_assessment_id(self, assessment_id: str) -> Report | None:
        stmt = select(Report).where(Report.assessment_id == assessment_id)
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()
