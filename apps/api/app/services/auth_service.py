"""Authentication service — bcrypt password hashing and HS256 JWT tokens.

Supports Admin-managed doctor/assistant accounts, first-login department
confirmation, and per-department isolation. Transparently upgrades legacy
SHA-256 development password hashes to salted bcrypt on successful login.
"""
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import logging
from typing import Any

import bcrypt
import jwt
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.password_policy import validate_password_confirmation
from app.core.registry import registry
from app.domain.models import User
from app.domain.specialties import SPECIALTIES

logger = logging.getLogger("medixai")

# Strictly local-development signing secret; production refuses startup unless
# MEDIXAI_JWT_SECRET (>=32 chars) is explicitly configured.
_DEV_ONLY_JWT_SECRET = "medixai-local-dev-only-jwt-secret-do-not-use-in-prod-32b"
_JWT_ALGORITHM = "HS256"


def _effective_jwt_secret() -> str:
    settings = get_settings()
    secret = settings.jwt_secret.strip()
    if secret:
        return secret
    if settings.is_production:
        raise RuntimeError("MEDIXAI_JWT_SECRET is required in production.")
    return _DEV_ONLY_JWT_SECRET


def _hash_password(password: str) -> str:
    """Hash a password using salted bcrypt (cost factor 10)."""
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt(rounds=10)).decode("utf-8")


def _is_bcrypt_hash(stored_hash: str) -> bool:
    return stored_hash.startswith(("$2a$", "$2b$", "$2y$"))


def verify_password(password: str, stored_hash: str) -> tuple[bool, bool]:
    """Verify password against bcrypt or legacy SHA-256 hash.

    Returns ``(is_valid, needs_upgrade_to_bcrypt)``.
    """
    if _is_bcrypt_hash(stored_hash):
        try:
            ok = bcrypt.checkpw(password.encode("utf-8"), stored_hash.encode("utf-8"))
        except ValueError:
            ok = False
        return ok, False

    legacy = hashlib.sha256(password.encode("utf-8")).hexdigest()
    ok = hmac.compare_digest(legacy, stored_hash)
    return ok, ok


def create_access_token(user: User) -> str:
    """Issue a signed HS256 JWT containing minimal non-PII identity claims."""
    settings = get_settings()
    now = datetime.now(timezone.utc)
    expires = now + timedelta(minutes=max(5, int(settings.jwt_expire_minutes)))
    payload = {
        "sub": user.user_id,
        "role": user.role,
        "tv": int(getattr(user, "token_version", 1) or 1),
        "iat": int(now.timestamp()),
        "exp": int(expires.timestamp()),
        "typ": "access",
    }
    return jwt.encode(payload, _effective_jwt_secret(), algorithm=_JWT_ALGORITHM)


def decode_access_token(token: str) -> dict[str, Any]:
    """Validate signature & expiry of an HS256 access token."""
    payload = jwt.decode(
        token,
        _effective_jwt_secret(),
        algorithms=[_JWT_ALGORITHM],
        options={"require": ["sub", "exp", "iat"]},
    )
    if payload.get("typ") not in (None, "access"):
        raise jwt.InvalidTokenError("Unexpected token type.")
    return payload


def get_enabled_departments() -> list[str]:
    """Return department IDs currently active and runnable on this server."""
    settings = get_settings()
    registered = set(registry.list_specialties())
    ordered: list[str] = []

    for spec in SPECIALTIES:
        if spec.id not in registered:
            continue
        if spec.id == "pulmonology" and not settings.pulmonology_demo_enabled:
            continue
        if spec.id == "osteology" and not settings.osteology_demo_enabled:
            continue
        ordered.append(spec.id)

    for name in registry.list_specialties():
        if name in ordered:
            continue
        if name == "pulmonology" and not settings.pulmonology_demo_enabled:
            continue
        if name == "osteology" and not settings.osteology_demo_enabled:
            continue
        ordered.append(name)

    return ordered


def normalize_enabled_department(value: str | None) -> str:
    """Normalize and validate that a department matches an enabled specialty."""
    cleaned = (value or "").strip().lower()
    enabled = get_enabled_departments()
    if not cleaned:
        raise ValueError(
            f"Department is required. Enabled departments: {', '.join(enabled) or 'none'}."
        )
    if cleaned not in enabled:
        raise ValueError(
            f"Department '{value}' is not an enabled clinical department. "
            f"Enabled departments: {', '.join(enabled) or 'none'}."
        )
    return cleaned


def normalize_authorized_departments(
    primary_department: str,
    additional_departments: list[str] | None = None,
) -> list[str]:
    """Validate and deduplicate authorized departments, keeping primary first."""
    primary = normalize_enabled_department(primary_department)
    result = [primary]
    for item in additional_departments or []:
        norm = normalize_enabled_department(item)
        if norm not in result:
            result.append(norm)
    return result


def get_demo_accounts_payload() -> dict[str, Any]:
    """Return labeled demo accounts for active departments when demo mode is active."""
    settings = get_settings()
    is_demo = bool(settings.demo_mode and settings.environment.lower() == "development")
    if not is_demo:
        return {"demo_mode": False, "accounts": []}

    enabled = set(get_enabled_departments())
    spec_display = {spec.id: spec.name for spec in SPECIALTIES}
    accounts: list[dict[str, Any]] = []

    if "cardiology" in enabled:
        accounts.append({
            "label": "Cardiology Doctor Demo",
            "role": "doctor",
            "department": "cardiology",
            "department_label": spec_display.get("cardiology", "Cardiology"),
            "email": "cardiology.demo@medixai.local",
            "password": "cardio123",
            "description": "Accesses Cardiology tabular screening & SHAP workspace only.",
        })
    if "pulmonology" in enabled:
        accounts.append({
            "label": "Pulmonology Doctor Demo",
            "role": "doctor",
            "department": "pulmonology",
            "department_label": spec_display.get("pulmonology", "Pulmonology"),
            "email": "pulmonology.demo@medixai.local",
            "password": "pulm123",
            "description": "Accesses Pulmonology chest X-ray screening & Grad-CAM/LIME only.",
        })
    if "osteology" in enabled:
        accounts.append({
            "label": "Osteology Doctor Demo",
            "role": "doctor",
            "department": "osteology",
            "department_label": spec_display.get("osteology", "Osteology"),
            "email": "osteology.demo@medixai.local",
            "password": "osteo123",
            "description": "Accesses Osteology limb/joint X-ray suite (Fracture, Knee OA, Bone Tumor) & Grad-CAM/LIME.",
        })

    accounts.append({
        "label": "Platform Administrator Demo",
        "role": "admin",
        "department": None,
        "department_label": "Governance & Administration",
        "email": "admin@medixai.local",
        "password": "admin123",
        "description": "Manages doctor accounts, clinician review verification, and training data.",
    })
    return {"demo_mode": True, "accounts": accounts}


class AuthService:
    def __init__(self, session: AsyncSession):
        self._session = session

    async def register(
        self,
        name: str,
        email: str,
        password: str,
        role: str = "doctor",
        department: str | None = None,
        authorized_departments: list[str] | None = None,
        registration_number: str | None = None,
        phone: str | None = None,
        department_confirmed: bool | None = None,
    ) -> dict[str, Any]:
        clean_name = name.strip()
        clean_email = email.strip().lower()
        clean_reg = (registration_number or "").strip() or None
        clean_phone = (phone or "").strip() or None
        if not clean_name:
            raise ValueError("Full name is required.")
        if not clean_email or "@" not in clean_email:
            raise ValueError("A valid email address is required.")

        # Case-insensitive email uniqueness check
        stmt = select(User).where(func.lower(User.email) == clean_email)
        result = await self._session.execute(stmt)
        if result.scalar_one_or_none():
            raise ValueError(f"Email '{clean_email}' is already registered.")

        if role == "doctor":
            normalized_dept = normalize_enabled_department(department)
            normalized_authorized = normalize_authorized_departments(
                normalized_dept, authorized_departments
            )
            confirmed = False if department_confirmed is None else bool(department_confirmed)
        elif role == "assistant":
            normalized_dept = normalize_enabled_department(department)
            normalized_authorized = [normalized_dept]
            confirmed = True
        else:
            normalized_dept = (department or "Governance").strip() or "Governance"
            normalized_authorized = None
            confirmed = True

        user = User(
            name=clean_name,
            email=clean_email,
            password_hash=_hash_password(password),
            role=role,
            department=normalized_dept,
            authorized_departments=normalized_authorized,
            department_confirmed=confirmed,
            registration_number=clean_reg,
            phone=clean_phone,
        )
        self._session.add(user)
        await self._session.flush()

        logger.info(
            "User registered: %s (%s, role=%s, dept=%s, authorized=%s)",
            user.user_id,
            clean_email,
            role,
            normalized_dept,
            normalized_authorized,
        )
        return self._user_to_dict(user)

    async def login(self, email: str, password: str) -> dict[str, Any]:
        clean_email = email.strip().lower()
        stmt = select(User).where(func.lower(User.email) == clean_email, User.is_active.is_(True))
        result = await self._session.execute(stmt)
        user = result.scalar_one_or_none()

        if not user:
            raise ValueError("Invalid email or password.")

        is_valid, needs_upgrade = verify_password(password, user.password_hash)
        if not is_valid:
            raise ValueError("Invalid email or password.")

        if needs_upgrade:
            user.password_hash = _hash_password(password)
            await self._session.flush()

        logger.info("User logged in: %s", user.user_id)

        return {
            "user": self._user_to_dict(user),
            "token": create_access_token(user),
            "token_type": "bearer",
        }

    async def confirm_department(self, user_id: str, department: str) -> dict[str, Any]:
        """Confirm or select an authorized active department for a doctor on first login."""
        stmt = select(User).where(User.user_id == user_id, User.is_active.is_(True))
        result = await self._session.execute(stmt)
        user = result.scalar_one_or_none()
        if not user:
            raise ValueError("Active user account not found.")
        if user.role != "doctor":
            raise ValueError("Only doctor accounts require clinical department confirmation.")

        requested_clean = (department or "").strip().lower()
        allowed = self.get_user_authorized_departments(user)
        if not requested_clean:
            raise ValueError("Department selection is required.")
        if requested_clean not in allowed:
            raise PermissionError(
                f"Department '{requested_clean}' is not authorized for your account. "
                f"Authorized departments: {', '.join(allowed) or 'none'}."
            )

        requested_dept = normalize_enabled_department(requested_clean)

        user.department = requested_dept
        user.department_confirmed = True
        await self._session.flush()
        await self._session.commit()
        await self._session.refresh(user)
        logger.info("Doctor %s confirmed department '%s'", user.user_id, requested_dept)
        return self._user_to_dict(user)

    async def list_doctors(self) -> list[dict[str, Any]]:
        """Return all doctor accounts (excluding internal legacy demo-doctor fallback)."""
        stmt = (
            select(User)
            .where(User.role == "doctor", User.user_id != "demo-doctor")
            .order_by(User.created_at.desc(), User.name.asc())
        )
        result = await self._session.execute(stmt)
        doctors = list(result.scalars().all())
        return [self._user_to_dict(doc) for doc in doctors]

    async def list_assistants(self) -> list[dict[str, Any]]:
        """Return all department assistant accounts."""
        stmt = (
            select(User)
            .where(User.role == "assistant")
            .order_by(User.created_at.desc(), User.name.asc())
        )
        result = await self._session.execute(stmt)
        assistants = list(result.scalars().all())
        return [self._user_to_dict(assistant) for assistant in assistants]

    async def assign_assistant_department(
        self, user_id: str, department: str
    ) -> dict[str, Any]:
        """Assign or reassign a department assistant to an enabled specialty department."""
        stmt = select(User).where(User.user_id == user_id)
        result = await self._session.execute(stmt)
        user = result.scalar_one_or_none()
        if not user:
            raise LookupError(f"Assistant account '{user_id}' not found.")
        if user.role != "assistant":
            raise ValueError("Department assignment is restricted to assistant accounts.")

        normalized_dept = normalize_enabled_department(department)
        user.department = normalized_dept
        user.authorized_departments = [normalized_dept]
        user.department_confirmed = True
        await self._session.flush()
        logger.info(
            "Assistant %s reassigned to department '%s'",
            user.user_id,
            normalized_dept,
        )
        return self._user_to_dict(user)

    async def admin_reset_password(
        self,
        user_id: str,
        new_password: str,
        confirm_password: str,
    ) -> dict[str, Any]:
        """Reset password for an existing doctor or assistant and invalidate existing sessions.

        Raises:
            LookupError: target user does not exist.
            PermissionError: target user role is not doctor/assistant (e.g. admin).
            ValueError: password violates policy or does not match confirmation.
        """
        stmt = select(User).where(User.user_id == user_id)
        result = await self._session.execute(stmt)
        user = result.scalar_one_or_none()
        if not user:
            raise LookupError(f"User account '{user_id}' not found.")

        if (user.role or "").lower() not in {"doctor", "assistant"}:
            raise PermissionError(
                "Password resets through this endpoint are restricted to Doctor and Department Assistant accounts."
            )

        validated = validate_password_confirmation(new_password, confirm_password)
        now = datetime.now(timezone.utc)
        user.password_hash = _hash_password(validated)
        user.token_version = int(getattr(user, "token_version", 1) or 1) + 1
        user.password_changed_at = now
        await self._session.flush()

        # Never log plaintext passwords, hashes, or tokens.
        logger.info(
            "Admin password reset succeeded: target_user_id=%s target_role=%s",
            user.user_id,
            user.role,
        )
        return {
            "user_id": user.user_id,
            "role": user.role,
            "password_updated": True,
            "sessions_invalidated": True,
            "password_changed_at": now.isoformat(),
        }

    async def get_user_by_id(self, user_id: str) -> User | None:
        stmt = select(User).where(User.user_id == user_id)
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def seed_demo_user(self) -> User | None:
        """Ensure internal legacy demo-doctor user exists in non-production environments only."""
        if get_settings().is_production:
            logger.warning("Skipping demo user seeding in production environment.")
            return None
        stmt = select(User).where(User.email == "demo@medixai.local")
        result = await self._session.execute(stmt)
        user = result.scalar_one_or_none()

        default_dept = "pulmonology"
        if not user:
            user = User(
                user_id="demo-doctor",
                name="Dr. Demo",
                email="demo@medixai.local",
                password_hash=_hash_password("demo123"),
                role="doctor",
                department=default_dept,
                authorized_departments=[default_dept],
                department_confirmed=True,
            )
            self._session.add(user)
            await self._session.flush()
            await self._session.commit()
            logger.info("Demo user seeded.")
        elif (user.department or "").lower() in {"general", "cardiology"}:
            user.department = default_dept
            user.authorized_departments = [default_dept]
            user.department_confirmed = True
            await self._session.flush()
            await self._session.commit()

        return user

    async def _ensure_user(
        self,
        *,
        user_id: str,
        name: str,
        email: str,
        password: str,
        role: str,
        department: str,
        authorized_departments: list[str] | None,
        registration_number: str | None = None,
    ) -> None:
        stmt = select(User).where(func.lower(User.email) == email.lower())
        result = await self._session.execute(stmt)
        existing = result.scalar_one_or_none()
        if not existing:
            self._session.add(
                User(
                    user_id=user_id,
                    name=name,
                    email=email.lower(),
                    password_hash=_hash_password(password),
                    role=role,
                    department=department,
                    authorized_departments=authorized_departments,
                    department_confirmed=True,
                    registration_number=registration_number,
                )
            )
            return

        changed = False
        if existing.role == "doctor":
            if (existing.department or "").lower() != department.lower():
                existing.department = department
                changed = True
            if existing.authorized_departments != authorized_departments:
                existing.authorized_departments = authorized_departments
                changed = True
            if existing.department_confirmed is not True:
                existing.department_confirmed = True
                changed = True
            if registration_number and not existing.registration_number:
                existing.registration_number = registration_number
                changed = True
        if changed:
            await self._session.flush()

    async def seed_default_users(self) -> None:
        """Ensure per-department demo doctor accounts and default admin exist outside production."""
        if get_settings().is_production:
            logger.info("Skipping default demo account seeding in production mode.")
            return
        await self._ensure_user(
            user_id="admin-user",
            name="System Admin",
            email="admin@medixai.local",
            password="admin123",
            role="admin",
            department="Governance",
            authorized_departments=None,
        )
        await self._ensure_user(
            user_id="demo-cardiology",
            name="Dr. Maya Rao (Cardiology)",
            email="cardiology.demo@medixai.local",
            password="cardio123",
            role="doctor",
            department="cardiology",
            authorized_departments=["cardiology"],
            registration_number="DEMO-CARD-001",
        )
        await self._ensure_user(
            user_id="demo-pulmonology",
            name="Dr. Aarav Menon (Pulmonology)",
            email="pulmonology.demo@medixai.local",
            password="pulm123",
            role="doctor",
            department="pulmonology",
            authorized_departments=["pulmonology"],
            registration_number="DEMO-PULM-001",
        )
        await self._ensure_user(
            user_id="demo-osteology",
            name="Dr. Kabir Nair (Osteology)",
            email="osteology.demo@medixai.local",
            password="osteo123",
            role="doctor",
            department="osteology",
            authorized_departments=["osteology"],
            registration_number="DEMO-OSTEO-001",
        )
        await self._session.commit()
        logger.info("Default department demo doctors and admin seeded.")

    @staticmethod
    def get_user_authorized_departments(user: User) -> list[str]:
        """Return normalized list of departments authorized for a doctor or assistant."""
        if user.role not in {"doctor", "assistant"}:
            return []
        depts: list[str] = []
        if isinstance(user.authorized_departments, list):
            for item in user.authorized_departments:
                norm = str(item).strip().lower()
                if norm and norm not in depts:
                    depts.append(norm)
        if user.department:
            primary = user.department.strip().lower()
            if primary and primary not in depts:
                depts.insert(0, primary)
        return depts

    @classmethod
    def _user_to_dict(cls, user: User) -> dict[str, Any]:
        is_clinical_staff = user.role in {"doctor", "assistant"}
        authorized = cls.get_user_authorized_departments(user) if is_clinical_staff else None
        confirmed = bool(True if user.department_confirmed is None else user.department_confirmed)
        return {
            "user_id": user.user_id,
            "name": user.name,
            "email": user.email,
            "role": user.role,
            "department": user.department.strip().lower()
            if (is_clinical_staff and user.department)
            else user.department,
            "authorized_departments": authorized,
            "department_confirmed": confirmed,
            "registration_number": user.registration_number,
            "phone": user.phone,
            "is_active": user.is_active,
            "created_at": user.created_at.isoformat() if user.created_at else None,
        }
