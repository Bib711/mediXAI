"""Repository for persistent AuditLog operations."""
from typing import Any

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.domain.models import AuditLog
from app.repository.base import BaseRepository


class AuditLogRepository(BaseRepository[AuditLog]):
    """Persistent audit log storage — replaces stdout-only logging."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, AuditLog)

    async def create(self, data: dict[str, Any]) -> AuditLog:
        record = AuditLog(**data)
        self._session.add(record)
        await self._session.flush()
        return record

    async def list_logs(
        self,
        user_id: str | None = None,
        entity_type: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[AuditLog], int]:
        stmt = select(AuditLog)
        count_stmt = select(func.count(AuditLog.log_id))

        if user_id:
            stmt = stmt.where(AuditLog.user_id == user_id)
            count_stmt = count_stmt.where(AuditLog.user_id == user_id)
        if entity_type:
            stmt = stmt.where(AuditLog.entity_type == entity_type)
            count_stmt = count_stmt.where(AuditLog.entity_type == entity_type)

        total_result = await self._session.execute(count_stmt)
        total = total_result.scalar() or 0

        stmt = stmt.order_by(AuditLog.timestamp.desc()).offset(offset).limit(limit)
        result = await self._session.execute(stmt)
        return list(result.scalars().all()), total
