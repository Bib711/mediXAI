"""Repository for Feedback operations."""
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.domain.models import Feedback
from app.repository.base import BaseRepository


class FeedbackRepository(BaseRepository[Feedback]):
    """Feedback persistence — linked to Assessment."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Feedback)

    async def create(self, data: dict[str, Any]) -> Feedback:
        record = Feedback(**data)
        self._session.add(record)
        await self._session.flush()
        return record

    async def get_by_assessment_id(self, assessment_id: str) -> Feedback | None:
        stmt = select(Feedback).where(Feedback.assessment_id == assessment_id)
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_id(self, feedback_id: str) -> Feedback | None:
        stmt = select(Feedback).where(Feedback.feedback_id == feedback_id)
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()
