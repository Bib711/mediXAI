"""Shared pytest fixtures for MediXAI API tests.

Uses an isolated per-test SQLite database (tmp_path) so tests never mutate
development state and verify real SQLAlchemy/aiosqlite persistence.
"""
from collections.abc import AsyncGenerator

import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.registry import registry
from app.database import Base
from app.dependencies import get_db
from app.domain import models  # noqa: F401
from app.main import app
from app.services.auth_service import AuthService


@pytest_asyncio.fixture
async def test_session_factory(tmp_path):
    """Create an isolated SQLite async engine + schema per test."""
    db_file = tmp_path / "test_medixai.db"
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_file}",
        echo=False,
        poolclass=NullPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    # Seed demo doctor user required by FK on assessments/feedback + department demo users & admin
    async with factory() as session:
        await AuthService(session).seed_demo_user()
        await AuthService(session).seed_default_users()
        await session.commit()

    yield factory
    await engine.dispose()


@pytest_asyncio.fixture
async def db_session(test_session_factory) -> AsyncGenerator[AsyncSession, None]:
    """Yield an async session for repository/service unit tests."""
    async with test_session_factory() as session:
        yield session
        await session.commit()


@pytest_asyncio.fixture
async def api_client(test_session_factory) -> AsyncGenerator[AsyncClient, None]:
    """Yield an httpx AsyncClient wired to the FastAPI app + isolated test DB."""
    # Ensure CardiologyModule and CardiologyDocumentExtractor are registered even when ASGITransport skips lifespan
    if not registry.has("cardiology"):
        from app.specialties.cardiology.module import CardiologyModule

        registry.register("cardiology", CardiologyModule())

    from app.documents.registry import document_registry

    if not document_registry.has("cardiology"):
        from app.specialties.cardiology.documents import CardiologyDocumentExtractor

        document_registry.register(CardiologyDocumentExtractor())

    async def override_get_db() -> AsyncGenerator[AsyncSession, None]:
        async with test_session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    app.dependency_overrides[get_db] = override_get_db
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
    app.dependency_overrides.clear()
