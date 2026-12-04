"""Abstract repository interfaces.

Persistence behind these interfaces so we can swap
SQLite for PostgreSQL with a config change, not a rewrite.
"""
from abc import ABC
from typing import Generic, TypeVar

from sqlalchemy.ext.asyncio import AsyncSession

T = TypeVar("T")


class BaseRepository(ABC, Generic[T]):
    """Base repository with common session management."""

    def __init__(self, session: AsyncSession, model_class: type[T]):
        self._session = session
        self._model_class = model_class
