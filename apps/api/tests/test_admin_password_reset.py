"""Integration tests for Admin-controlled password reset, session invalidation, and audit logs."""
import pytest
from httpx import AsyncClient
import jwt
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.password_policy import (
    MAX_PASSWORD_BYTES,
    validate_new_password,
    validate_password_confirmation,
)
from app.domain.models import Assessment, AuditLog, Patient, User
from app.services.auth_service import _JWT_ALGORITHM, _effective_jwt_secret
from app.services.rate_limiter import reset_password_rate_limiters


async def _login(client: AsyncClient, email: str, password: str) -> dict:
    resp = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["data"]


@pytest.fixture(autouse=True)
def _clear_rate_limiters():
    reset_password_rate_limiters()
    yield
    reset_password_rate_limiters()


@pytest.mark.asyncio
async def test_admin_reset_doctor_and_assistant_passwords_and_invalidate_sessions(
    api_client: AsyncClient,
    test_session_factory,
) -> None:
    admin_auth = await _login(api_client, "admin@medixai.local", "admin123")
    admin_headers = {"Authorization": f"Bearer {admin_auth['token']}"}

    # Provision isolated doctor and assistant accounts
    doc_resp = await api_client.post(
        "/api/v1/admin/doctors",
        headers=admin_headers,
        json={
            "name": "Dr. Reset Target",
            "email": "reset.doctor@medixai.local",
            "password": "initialDocPassword!1",
            "department": "cardiology",
            "registration_number": "DOC-RST-01",
        },
    )
    assert doc_resp.status_code == 200, doc_resp.text
    doc_user = doc_resp.json()["data"]

    asst_resp = await api_client.post(
        "/api/v1/admin/assistants",
        headers=admin_headers,
        json={
            "name": "Reset Assistant",
            "email": "reset.assistant@medixai.local",
            "password": "initialAsstPassword!1",
            "department": "cardiology",
            "registration_number": "AST-RST-01",
        },
    )
    assert asst_resp.status_code == 200, asst_resp.text
    asst_user = asst_resp.json()["data"]

    unrelated_doc_auth = await _login(api_client, "cardiology.demo@medixai.local", "cardio123")
    unrelated_headers = {"Authorization": f"Bearer {unrelated_doc_auth['token']}"}

    # Both targets sign in and get active JWT sessions
    doc_login = await _login(api_client, "reset.doctor@medixai.local", "initialDocPassword!1")
    doc_old_token = doc_login["token"]
    doc_old_headers = {"Authorization": f"Bearer {doc_old_token}"}

    # Also construct a legacy JWT missing the 'tv' claim to confirm backward-compatible invalidation
    raw_claims = jwt.decode(
        doc_old_token,
        _effective_jwt_secret(),
        algorithms=[_JWT_ALGORITHM],
    )
    raw_claims.pop("tv", None)
    legacy_doc_token = jwt.encode(raw_claims, _effective_jwt_secret(), algorithm=_JWT_ALGORITHM)
    legacy_doc_headers = {"Authorization": f"Bearer {legacy_doc_token}"}

    asst_login = await _login(
        api_client, "reset.assistant@medixai.local", "initialAsstPassword!1"
    )
    asst_old_headers = {"Authorization": f"Bearer {asst_login['token']}"}

    # Link a patient & assessment to the doctor so we verify relationships survive intact
    async with test_session_factory() as session:
        patient = Patient(
            patient_code="PAT-RST-LINK",
            name="Preserved Patient",
            department="cardiology",
            created_by=doc_user["user_id"],
        )
        session.add(patient)
        await session.flush()
        assessment = Assessment(
            patient_id=patient.patient_id,
            doctor_id=doc_user["user_id"],
            specialty="cardiology",
            input_type="clinical",
            prediction="Low Risk",
            probability=0.12,
        )
        session.add(assessment)
        await session.commit()
        saved_patient_id = patient.patient_id
        saved_assessment_id = assessment.assessment_id

    # Admin resets doctor's password using a strong multi-word passphrase
    new_doc_pwd = "copper lantern river birch"
    reset_doc = await api_client.patch(
        f"/api/v1/admin/users/{doc_user['user_id']}/password",
        headers=admin_headers,
        json={"new_password": new_doc_pwd, "confirm_password": new_doc_pwd},
    )
    assert reset_doc.status_code == 200, reset_doc.text
    reset_doc_body = reset_doc.json()
    assert reset_doc_body["data"]["user_id"] == doc_user["user_id"]
    assert reset_doc_body["data"]["role"] == "doctor"
    assert reset_doc_body["data"]["password_updated"] is True
    assert reset_doc_body["data"]["sessions_invalidated"] is True
    assert new_doc_pwd not in reset_doc.text
    assert "password_hash" not in reset_doc.text

    # Old password fails; new passphrase works
    bad_old = await api_client.post(
        "/api/v1/auth/login",
        json={"email": "reset.doctor@medixai.local", "password": "initialDocPassword!1"},
    )
    assert bad_old.status_code == 422
    new_doc_login = await _login(api_client, "reset.doctor@medixai.local", new_doc_pwd)
    new_doc_headers = {"Authorization": f"Bearer {new_doc_login['token']}"}
    assert (await api_client.get("/api/v1/auth/me", headers=new_doc_headers)).status_code == 200

    # Previously issued JWT, legacy JWT without 'tv', and dev demo-token are ALL invalidated
    assert (await api_client.get("/api/v1/auth/me", headers=doc_old_headers)).status_code == 401
    assert (await api_client.get("/api/v1/auth/me", headers=legacy_doc_headers)).status_code == 401
    assert (
        await api_client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer demo-token-{doc_user['user_id']}"},
        )
    ).status_code == 401

    # Unrelated users (admin, unrelated doctor, not-yet-reset assistant) remain logged in
    assert (await api_client.get("/api/v1/auth/me", headers=admin_headers)).status_code == 200
    assert (await api_client.get("/api/v1/auth/me", headers=unrelated_headers)).status_code == 200
    assert (await api_client.get("/api/v1/auth/me", headers=asst_old_headers)).status_code == 200

    # Admin resets assistant's password
    new_asst_pwd = "Maple!Harbor#9427-Stone"
    reset_asst = await api_client.patch(
        f"/api/v1/admin/users/{asst_user['user_id']}/password",
        headers=admin_headers,
        json={"new_password": new_asst_pwd, "confirm_password": new_asst_pwd},
    )
    assert reset_asst.status_code == 200, reset_asst.text
    assert reset_asst.json()["data"]["role"] == "assistant"
    assert (await api_client.get("/api/v1/auth/me", headers=asst_old_headers)).status_code == 401
    bad_asst_old = await api_client.post(
        "/api/v1/auth/login",
        json={"email": "reset.assistant@medixai.local", "password": "initialAsstPassword!1"},
    )
    assert bad_asst_old.status_code == 422
    new_asst_login = await _login(api_client, "reset.assistant@medixai.local", new_asst_pwd)
    assert new_asst_login["user"]["department"] == "cardiology"

    # Verify DB stores only bcrypt hash and preserves user_id, department, patient, assessment, and audit logs
    async with test_session_factory() as session:
        db_doc = (
            await session.execute(select(User).where(User.user_id == doc_user["user_id"]))
        ).scalar_one()
        assert db_doc.password_hash.startswith(("$2a$", "$2b$", "$2y$"))
        assert db_doc.password_hash != new_doc_pwd
        assert db_doc.token_version == 2
        assert db_doc.password_changed_at is not None
        assert db_doc.department == "cardiology"
        assert db_doc.authorized_departments == ["cardiology"]

        db_pat = (
            await session.execute(select(Patient).where(Patient.patient_id == saved_patient_id))
        ).scalar_one()
        assert db_pat.created_by == doc_user["user_id"]
        db_assess = (
            await session.execute(
                select(Assessment).where(Assessment.assessment_id == saved_assessment_id)
            )
        ).scalar_one()
        assert db_assess.doctor_id == doc_user["user_id"]

        logs = (
            await session.execute(
                select(AuditLog).where(AuditLog.action == "admin_password_reset_succeeded")
            )
        ).scalars().all()
        assert len(logs) == 2
        by_target = {log.entity_id: log for log in logs}
        assert by_target[doc_user["user_id"]].user_id == admin_auth["user"]["user_id"]
        assert by_target[doc_user["user_id"]].entity_type == "user:doctor"
        assert by_target[asst_user["user_id"]].entity_type == "user:assistant"
        for log in logs:
            assert new_doc_pwd not in repr(log.__dict__)
            assert new_asst_pwd not in repr(log.__dict__)
            assert db_doc.password_hash not in repr(log.__dict__)


@pytest.mark.asyncio
async def test_admin_password_reset_authorization_validation_and_rate_limiting(
    api_client: AsyncClient,
    test_session_factory,
) -> None:
    admin_auth = await _login(api_client, "admin@medixai.local", "admin123")
    admin_headers = {"Authorization": f"Bearer {admin_auth['token']}"}
    admin_id = admin_auth["user"]["user_id"]

    doc_auth = await _login(api_client, "cardiology.demo@medixai.local", "cardio123")
    doc_headers = {"Authorization": f"Bearer {doc_auth['token']}"}
    doc_id = doc_auth["user"]["user_id"]

    asst_create = await api_client.post(
        "/api/v1/admin/assistants",
        headers=admin_headers,
        json={
            "name": "Auth Check Asst",
            "email": "authcheck.asst@medixai.local",
            "password": "initialAsstPassword!2",
            "department": "cardiology",
        },
    )
    assert asst_create.status_code == 200
    asst_auth = await _login(api_client, "authcheck.asst@medixai.local", "initialAsstPassword!2")
    asst_headers = {"Authorization": f"Bearer {asst_auth['token']}"}

    strong = "Cedar!Valley#8821-Moon"

    # Unauthenticated request rejected (401)
    assert (
        await api_client.patch(
            f"/api/v1/admin/users/{doc_id}/password",
            json={"new_password": strong, "confirm_password": strong},
        )
    ).status_code == 401

    # Doctors and assistants forbidden (403)
    assert (
        await api_client.patch(
            f"/api/v1/admin/users/{doc_id}/password",
            headers=doc_headers,
            json={"new_password": strong, "confirm_password": strong},
        )
    ).status_code == 403
    assert (
        await api_client.patch(
            f"/api/v1/admin/users/{doc_id}/password",
            headers=asst_headers,
            json={"new_password": strong, "confirm_password": strong},
        )
    ).status_code == 403

    # Admin accounts cannot be targeted (403), even if caller supplies a spoofed role field
    admin_target_resp = await api_client.patch(
        f"/api/v1/admin/users/{admin_id}/password",
        headers=admin_headers,
        json={"new_password": strong, "confirm_password": strong, "role": "doctor"},
    )
    assert admin_target_resp.status_code == 403

    # Unknown user ID returns 404
    missing_resp = await api_client.patch(
        "/api/v1/admin/users/non-existent-user-id/password",
        headers=admin_headers,
        json={"new_password": strong, "confirm_password": strong},
    )
    assert missing_resp.status_code == 404

    # Mismatch & weak password rejected (422) without echoing secret
    mismatch_secret = "SecretMismatch!Value99"
    mismatch_resp = await api_client.patch(
        f"/api/v1/admin/users/{doc_id}/password",
        headers=admin_headers,
        json={"new_password": mismatch_secret, "confirm_password": "DifferentValue!99"},
    )
    assert mismatch_resp.status_code == 422
    assert mismatch_secret not in mismatch_resp.text

    weak_resp = await api_client.patch(
        f"/api/v1/admin/users/{doc_id}/password",
        headers=admin_headers,
        json={"new_password": "password12345", "confirm_password": "password12345"},
    )
    assert weak_resp.status_code == 422

    # Rate limit triggers 429 on excessive attempts for the same target
    # Already made 2 attempts above targeting doc_id (mismatch + weak); 3 more fill window (5/min)
    for _ in range(3):
        r = await api_client.patch(
            f"/api/v1/admin/users/{doc_id}/password",
            headers=admin_headers,
            json={"new_password": "short", "confirm_password": "short"},
        )
        assert r.status_code == 422
    rate_limited = await api_client.patch(
        f"/api/v1/admin/users/{doc_id}/password",
        headers=admin_headers,
        json={"new_password": strong, "confirm_password": strong},
    )
    assert rate_limited.status_code == 429
    assert "retry-after" in {k.lower() for k in rate_limited.headers}

    # Verify failed attempts were durably recorded in audit_logs
    async with test_session_factory() as session:
        failed_logs = (
            await session.execute(
                select(AuditLog).where(AuditLog.action == "admin_password_reset_failed")
            )
        ).scalars().all()
        assert len(failed_logs) >= 4
        entity_types = {log.entity_type for log in failed_logs}
        assert "user:admin" in entity_types
        assert "user:unknown" in entity_types
        assert "user:doctor" in entity_types


def test_password_policy_rules_and_bcrypt_byte_limit() -> None:
    assert validate_new_password("amber river compass pine") == "amber river compass pine"
    assert validate_password_confirmation("Strong!Pass#2026", "Strong!Pass#2026")

    for bad in ("", "   ", "Short1!", "password12345", "123456789012", "aaaaaaaaaaaa"):
        with pytest.raises(ValueError):
            validate_new_password(bad)

    # 72 ASCII bytes allowed; 73 rejected
    exact_72 = "A1b!c2d@e3f#g4h$i5j%k6l^" * 3
    assert len(exact_72.encode("utf-8")) == MAX_PASSWORD_BYTES
    assert validate_new_password(exact_72) == exact_72
    with pytest.raises(ValueError):
        validate_new_password(exact_72 + "x")

    # Multibyte UTF-8 exceeding 72 bytes even when len(str) < 72 is rejected
    emoji_over_72 = "Key!" + ("\U0001f511" * 18)  # 4 + 72 = 76 UTF-8 bytes, 22 chars
    assert len(emoji_over_72) < MAX_PASSWORD_BYTES
    assert len(emoji_over_72.encode("utf-8")) > MAX_PASSWORD_BYTES
    with pytest.raises(ValueError):
        validate_new_password(emoji_over_72)


@pytest.mark.asyncio
async def test_user_token_version_migration_idempotent_on_legacy_sqlite(tmp_path) -> None:
    """Verify backward-compatible upgrade adds token_version/password_changed_at without losing rows."""
    from app.database import _ensure_user_token_version_columns

    db_path = tmp_path / "legacy.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    async with engine.begin() as conn:
        await conn.execute(
            text(
                """
                CREATE TABLE users (
                    user_id VARCHAR PRIMARY KEY,
                    name VARCHAR NOT NULL,
                    email VARCHAR NOT NULL UNIQUE,
                    password_hash VARCHAR NOT NULL,
                    role VARCHAR NOT NULL
                )
                """
            )
        )
        await conn.execute(
            text(
                "INSERT INTO users (user_id, name, email, password_hash, role) "
                "VALUES ('u1', 'Legacy Doc', 'legacy@medixai.local', '$2b$10$hash', 'doctor')"
            )
        )
        await conn.run_sync(_ensure_user_token_version_columns)
        # Running twice must be a clean no-op
        await conn.run_sync(_ensure_user_token_version_columns)
        row = (
            await conn.execute(
                text("SELECT user_id, token_version, password_changed_at FROM users")
            )
        ).fetchone()
        assert row == ("u1", 1, None)
    await engine.dispose()


@pytest.mark.asyncio
async def test_changed_password_survives_restart_and_reseeding(tmp_path) -> None:
    """Verify changed doctor password persists across fresh DB engine & startup seeding."""
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from app.database import Base
    from app.services.auth_service import AuthService

    db_file = tmp_path / "restart_persist.db"
    db_url = f"sqlite+aiosqlite:///{db_file}"

    # Initial startup + seed
    engine1 = create_async_engine(db_url)
    async with engine1.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory1 = async_sessionmaker(engine1, class_=AsyncSession, expire_on_commit=False)

    async with factory1() as session:
        auth = AuthService(session)
        await auth.seed_default_users()
        old_doc_login = await auth.login("cardiology.demo@medixai.local", "cardio123")
        doc_id = old_doc_login["user"]["user_id"]
        old_token = old_doc_login["token"]

        new_pwd = "granite meadow lantern dusk"
        await auth.admin_reset_password(doc_id, new_pwd, new_pwd)
        await session.commit()
    await engine1.dispose()

    # Simulate full server restart with brand-new engine + startup seeding
    engine2 = create_async_engine(db_url)
    factory2 = async_sessionmaker(engine2, class_=AsyncSession, expire_on_commit=False)
    async with factory2() as session:
        auth2 = AuthService(session)
        await auth2.seed_default_users()

        # Old password stays rejected; changed password works; user identity preserved
        with pytest.raises(ValueError):
            await auth2.login("cardiology.demo@medixai.local", "cardio123")
        fresh_login = await auth2.login("cardiology.demo@medixai.local", new_pwd)
        assert fresh_login["user"]["user_id"] == doc_id
        assert fresh_login["user"]["role"] == "doctor"
        assert fresh_login["user"]["department"] == "cardiology"

        # Token issued prior to restart has stale tv and does not match persisted token_version
        claims = jwt.decode(
            old_token, _effective_jwt_secret(), algorithms=[_JWT_ALGORITHM]
        )
        db_user = await auth2.get_user_by_id(doc_id)
        assert db_user is not None
        assert claims["tv"] != db_user.token_version
    await engine2.dispose()


@pytest.mark.asyncio
async def test_cors_preflight_allows_patch_and_preserves_origin_allowlist(
    api_client: AsyncClient,
) -> None:
    """Confirm cross-origin PATCH preflight succeeds for allowed origins and blocks unknown ones."""
    allowed_origin = "http://localhost:5173"
    ok_preflight = await api_client.options(
        "/api/v1/admin/users/test-user-id/password",
        headers={
            "Origin": allowed_origin,
            "Access-Control-Request-Method": "PATCH",
            "Access-Control-Request-Headers": "authorization,content-type,x-request-id",
        },
    )
    assert ok_preflight.status_code == 200, ok_preflight.text
    assert ok_preflight.headers.get("access-control-allow-origin") == allowed_origin
    allow_methods = {
        m.strip().upper()
        for m in (ok_preflight.headers.get("access-control-allow-methods") or "").split(",")
    }
    assert "PATCH" in allow_methods

    blocked_preflight = await api_client.options(
        "/api/v1/admin/users/test-user-id/password",
        headers={
            "Origin": "https://untrusted.example.com",
            "Access-Control-Request-Method": "PATCH",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )
    assert blocked_preflight.status_code == 400
    assert "access-control-allow-origin" not in blocked_preflight.headers


def test_postgresql_naive_timestamp_column_upgrade_emits_timestamptz(monkeypatch) -> None:
    """Verify PostgreSQL helper upgrades naive password_changed_at without losing rows."""
    import sqlalchemy as sa
    from app import database as db_mod

    executed: list[str] = []

    class _FakeDialect:
        name = "postgresql"

    class _FakeConn:
        dialect = _FakeDialect()

        def exec_driver_sql(self, sql: str) -> None:
            executed.append(sql)

    class _FakeInspector:
        def get_table_names(self) -> list[str]:
            return ["users"]

        def get_columns(self, table_name: str) -> list[dict]:
            assert table_name == "users"
            return [
                {"name": "user_id", "type": sa.String()},
                {"name": "password_changed_at", "type": sa.DateTime(timezone=False)},
            ]

    monkeypatch.setattr(db_mod, "inspect", lambda _conn: _FakeInspector())
    db_mod._ensure_user_token_version_columns(_FakeConn())
    assert any("ADD COLUMN token_version INTEGER NOT NULL DEFAULT 1" in s for s in executed)
    assert any("TYPE TIMESTAMP WITH TIME ZONE" in s for s in executed)


@pytest.mark.asyncio
async def test_database_error_returns_sanitized_500_without_leaking_secret(
    api_client: AsyncClient,
    monkeypatch,
) -> None:
    """Simulate a PostgreSQL commit error and verify sanitized 500 JSON with zero secret leaks."""
    from sqlalchemy.exc import OperationalError
    from sqlalchemy.ext.asyncio import AsyncSession

    admin_auth = await _login(api_client, "admin@medixai.local", "admin123")
    admin_headers = {"Authorization": f"Bearer {admin_auth['token']}"}
    doc_auth = await _login(api_client, "cardiology.demo@medixai.local", "cardio123")
    doc_id = doc_auth["user"]["user_id"]

    original_commit = AsyncSession.commit

    async def _fail_once(self):
        raise OperationalError("UPDATE users SET password_hash=...", {}, Exception("db down"))

    monkeypatch.setattr(AsyncSession, "commit", _fail_once)
    secret = "Willow!Lantern#9912-Cove"
    try:
        resp = await api_client.patch(
            f"/api/v1/admin/users/{doc_id}/password",
            headers=admin_headers,
            json={"new_password": secret, "confirm_password": secret},
        )
    finally:
        monkeypatch.setattr(AsyncSession, "commit", original_commit)

    assert resp.status_code == 500
    body = resp.json()
    assert body["error"]["code"] == "database_error"
    assert "Database update failed" in body["error"]["message"]
    assert secret not in resp.text
    assert "password_hash" not in resp.text
    assert "db down" not in resp.text
