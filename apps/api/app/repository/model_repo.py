"""Repository for Model and ModelVersion operations."""
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.domain.models import Model, ModelVersion
from app.repository.base import BaseRepository


class ModelRepository(BaseRepository[Model]):
    """AI Model registry persistence."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Model)

    async def create(self, data: dict[str, Any]) -> Model:
        record = Model(**data)
        self._session.add(record)
        await self._session.flush()
        return record

    async def get_by_specialty(self, specialty: str) -> Model | None:
        stmt = (
            select(Model)
            .options(selectinload(Model.versions))
            .where(Model.specialty == specialty)
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_id(self, model_id: str) -> Model | None:
        stmt = (
            select(Model)
            .options(selectinload(Model.versions))
            .where(Model.model_id == model_id)
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_models(self) -> list[Model]:
        stmt = select(Model).options(selectinload(Model.versions)).order_by(Model.specialty)
        result = await self._session.execute(stmt)
        return list(result.scalars().all())


class ModelVersionRepository(BaseRepository[ModelVersion]):
    """Model version persistence."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, ModelVersion)

    async def create(self, data: dict[str, Any]) -> ModelVersion:
        record = ModelVersion(**data)
        self._session.add(record)
        await self._session.flush()
        return record

    async def get_deployed(self, model_id: str) -> ModelVersion | None:
        stmt = (
            select(ModelVersion)
            .where(ModelVersion.model_id == model_id, ModelVersion.status == "deployed")
            .limit(1)
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_id(self, version_id: str) -> ModelVersion | None:
        stmt = select(ModelVersion).where(ModelVersion.model_version_id == version_id)
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()
