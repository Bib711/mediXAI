"""Authentication service — demo auth with seam for real RBAC.

This milestone: simple hash-based auth with in-DB users.
Future: JWT tokens, OAuth2, session management.
"""
import hashlib
import logging
from typing import Any

from app.domain.models import User
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger("medixai")


def _hash_password(password: str) -> str:
    """Simple SHA-256 hash. Replace with bcrypt in production."""
    return hashlib.sha256(password.encode()).hexdigest()


class AuthService:
    def __init__(self, session: AsyncSession):
        self._session = session

    async def register(
        self, name: str, email: str, password: str,
        role: str = "doctor", department: str | None = None, phone: str | None = None,
    ) -> dict[str, Any]:
        # Check if email exists
        stmt = select(User).where(User.email == email)
        result = await self._session.execute(stmt)
        if result.scalar_one_or_none():
            raise ValueError(f"Email '{email}' is already registered.")

        user = User(
            name=name,
            email=email,
            password_hash=_hash_password(password),
            role=role,
            department=department,
            phone=phone,
        )
        self._session.add(user)
        await self._session.flush()

        logger.info(f"User registered: {user.user_id} ({email})")
        return self._user_to_dict(user)

    async def login(self, email: str, password: str) -> dict[str, Any]:
        stmt = select(User).where(User.email == email, User.is_active.is_(True))
        result = await self._session.execute(stmt)
        user = result.scalar_one_or_none()

        if not user or user.password_hash != _hash_password(password):
            raise ValueError("Invalid email or password.")

        logger.info(f"User logged in: {user.user_id}")

        # In a real system, generate JWT here
        return {
            "user": self._user_to_dict(user),
            "token": f"demo-token-{user.user_id}",  # Placeholder
        }

    async def get_user_by_id(self, user_id: str) -> User | None:
        stmt = select(User).where(User.user_id == user_id)
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def seed_demo_user(self) -> User:
        """Ensure the demo doctor exists. Called on startup."""
        stmt = select(User).where(User.email == "demo@medixai.local")
        result = await self._session.execute(stmt)
        user = result.scalar_one_or_none()

        if not user:
            user = User(
                user_id="demo-doctor",
                name="Dr. Demo",
                email="demo@medixai.local",
                password_hash=_hash_password("demo123"),
                role="doctor",
                department="General",
            )
            self._session.add(user)
            await self._session.flush()
            await self._session.commit()
            logger.info("Demo user seeded.")

        return user

    async def seed_default_users(self) -> None:
        """Ensure seeded local doctor and admin accounts exist cleanly."""
        await self.seed_demo_user()
        stmt = select(User).where(User.email == "admin@medixai.local")
        result = await self._session.execute(stmt)
        admin = result.scalar_one_or_none()
        if not admin:
            admin = User(
                user_id="admin-user",
                name="System Admin",
                email="admin@medixai.local",
                password_hash=_hash_password("admin123"),
                role="admin",
                department="Governance",
            )
            self._session.add(admin)
            await self._session.flush()
            await self._session.commit()
            logger.info("Default admin user seeded.")

    @staticmethod
    def _user_to_dict(user: User) -> dict[str, Any]:
        return {
            "user_id": user.user_id,
            "name": user.name,
            "email": user.email,
            "role": user.role,
            "department": user.department,
            "phone": user.phone,
            "is_active": user.is_active,
        }
