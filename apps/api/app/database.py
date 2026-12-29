"""Database setup and session management.

Uses SQLAlchemy 2.0 async with aiosqlite for SQLite.
"""
import json
import logging

from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from app.core.config import get_settings

logger = logging.getLogger("medixai")


class Base(DeclarativeBase):
    """Base class for all ORM models."""
    pass


settings = get_settings()

engine = create_async_engine(
    settings.database_url,
    echo=False,
    future=True,
    # Recover connections closed while Neon is suspended or idle.
    pool_pre_ping=True,
    pool_recycle=240,
)

async_session_factory = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


def _ensure_user_department_columns(sync_conn) -> None:
    """Safely add department & registration columns on pre-existing SQLite DBs."""
    user_cols = {
        row[1]
        for row in sync_conn.exec_driver_sql("PRAGMA table_info(users)").fetchall()
    }
    if user_cols:
        if "authorized_departments" not in user_cols:
            sync_conn.exec_driver_sql("ALTER TABLE users ADD COLUMN authorized_departments JSON")
        if "department_confirmed" not in user_cols:
            sync_conn.exec_driver_sql(
                "ALTER TABLE users ADD COLUMN department_confirmed BOOLEAN NOT NULL DEFAULT 1"
            )
        if "registration_number" not in user_cols:
            sync_conn.exec_driver_sql("ALTER TABLE users ADD COLUMN registration_number VARCHAR")

    patient_cols = {
        row[1]
        for row in sync_conn.exec_driver_sql("PRAGMA table_info(patients)").fetchall()
    }
    if patient_cols and "department" not in patient_cols:
        sync_conn.exec_driver_sql("ALTER TABLE patients ADD COLUMN department VARCHAR")


def _backfill_legacy_patient_departments(sync_conn) -> None:
    """Backfill department onto pre-existing patients that lack a department tag."""
    tables = {
        row[0]
        for row in sync_conn.exec_driver_sql(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    if "patients" not in tables:
        return

    rows = sync_conn.exec_driver_sql(
        "SELECT patient_id FROM patients WHERE department IS NULL OR department = ''"
    ).fetchall()
    for (patient_id,) in rows:
        inferred = None
        if "assessments" in tables:
            assess = sync_conn.execute(
                text(
                    "SELECT specialty FROM assessments WHERE patient_id = :pid "
                    "ORDER BY created_at DESC LIMIT 1"
                ),
                {"pid": patient_id},
            ).fetchone()
            if assess and assess[0]:
                inferred = str(assess[0]).strip().lower()
        if not inferred:
            inferred = "cardiology"
        sync_conn.execute(
            text("UPDATE patients SET department = :dept WHERE patient_id = :pid"),
            {"dept": inferred, "pid": patient_id},
        )


def _normalize_legacy_pulmonology_probabilities(sync_conn) -> None:
    """Repair legacy persisted Pulmonology assessments stored on a 0..100 scale to 0..1."""
    tables = {
        row[0]
        for row in sync_conn.exec_driver_sql(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    if "assessments" not in tables:
        return

    rows = sync_conn.exec_driver_sql(
        "SELECT assessment_id, probability, class_probabilities "
        "FROM assessments WHERE specialty = 'pulmonology'"
    ).fetchall()

    for assessment_id, raw_prob, raw_class_probs in rows:
        changed = False
        new_prob = raw_prob
        if isinstance(raw_prob, (int, float)) and raw_prob > 1.0:
            new_prob = round(max(0.0, min(1.0, float(raw_prob) / 100.0)), 4)
            changed = True

        parsed = raw_class_probs
        if isinstance(raw_class_probs, str):
            try:
                parsed = json.loads(raw_class_probs)
            except Exception:
                parsed = None
        new_class_probs = parsed
        if isinstance(parsed, dict):
            updated_map: dict[str, float] = {}
            for k, v in parsed.items():
                if isinstance(v, (int, float)) and v > 1.0:
                    updated_map[str(k)] = round(max(0.0, min(1.0, float(v) / 100.0)), 4)
                    changed = True
                else:
                    updated_map[str(k)] = float(v) if isinstance(v, (int, float)) else v
            new_class_probs = updated_map

        if changed:
            sync_conn.execute(
                text(
                    "UPDATE assessments "
                    "SET probability = :prob, class_probabilities = :probs "
                    "WHERE assessment_id = :aid"
                ),
                {
                    "prob": new_prob,
                    "probs": json.dumps(new_class_probs) if new_class_probs is not None else None,
                    "aid": assessment_id,
                },
            )


def _ensure_model_key_column(sync_conn) -> None:
    """Safely add model_key and replace UNIQUE(specialty) with UNIQUE(specialty, model_key) on SQLite."""
    tables = {
        row[0]
        for row in sync_conn.exec_driver_sql(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    if "models" not in tables:
        return

    cols = {
        row[1]
        for row in sync_conn.exec_driver_sql("PRAGMA table_info(models)").fetchall()
    }
    # Check whether an old UNIQUE index solely on specialty still exists
    has_old_unique_specialty = False
    for idx_row in sync_conn.exec_driver_sql("PRAGMA index_list(models)").fetchall():
        idx_name, is_unique = idx_row[1], bool(idx_row[2])
        if not is_unique:
            continue
        idx_cols = [
            col_row[2]
            for col_row in sync_conn.exec_driver_sql(f'PRAGMA index_info("{idx_name}")').fetchall()
        ]
        if idx_cols == ["specialty"]:
            has_old_unique_specialty = True
            break

    if "model_key" in cols and not has_old_unique_specialty:
        return

    logger.info("Migrating 'models' table to support composite UNIQUE(specialty, model_key).")
    sync_conn.exec_driver_sql("PRAGMA foreign_keys=OFF")
    try:
        sync_conn.exec_driver_sql("DROP TABLE IF EXISTS models__new")
        sync_conn.exec_driver_sql(
            """
            CREATE TABLE models__new (
                model_id VARCHAR NOT NULL PRIMARY KEY,
                model_name VARCHAR NOT NULL,
                specialty VARCHAR NOT NULL,
                model_key VARCHAR NOT NULL DEFAULT 'default',
                input_type VARCHAR NOT NULL DEFAULT 'clinical',
                description TEXT,
                framework VARCHAR,
                is_active BOOLEAN NOT NULL DEFAULT 1,
                created_at DATETIME NOT NULL,
                CONSTRAINT uq_models_specialty_model_key UNIQUE (specialty, model_key)
            )
            """
        )
        key_expr = (
            "model_key"
            if "model_key" in cols
            else (
                "CASE specialty "
                "WHEN 'cardiology' THEN 'cardiology_clinical' "
                "WHEN 'pulmonology' THEN 'pulmonology_cxr' "
                "ELSE specialty || '_default' END"
            )
        )
        sync_conn.exec_driver_sql(
            f"""
            INSERT INTO models__new (
                model_id, model_name, specialty, model_key, input_type,
                description, framework, is_active, created_at
            )
            SELECT
                model_id, model_name, specialty, {key_expr}, input_type,
                description, framework, is_active, created_at
            FROM models
            """
        )
        sync_conn.exec_driver_sql("DROP TABLE models")
        sync_conn.exec_driver_sql("ALTER TABLE models__new RENAME TO models")
        sync_conn.exec_driver_sql("CREATE INDEX IF NOT EXISTS ix_models_specialty ON models (specialty)")
        sync_conn.exec_driver_sql("CREATE INDEX IF NOT EXISTS ix_models_model_key ON models (model_key)")
    finally:
        sync_conn.exec_driver_sql("PRAGMA foreign_keys=ON")


def _ensure_user_token_version_columns(sync_conn) -> None:
    """Safely add token_version and password_changed_at to users on SQLite or PostgreSQL."""
    inspector = inspect(sync_conn)
    if "users" not in inspector.get_table_names():
        return
    col_map = {col["name"]: col for col in inspector.get_columns("users")}
    dialect = sync_conn.dialect.name
    if "token_version" not in col_map:
        sync_conn.exec_driver_sql(
            "ALTER TABLE users ADD COLUMN token_version INTEGER NOT NULL DEFAULT 1"
        )
    if "password_changed_at" not in col_map:
        dt_type = "TIMESTAMP WITH TIME ZONE" if dialect == "postgresql" else "DATETIME"
        sync_conn.exec_driver_sql(
            f"ALTER TABLE users ADD COLUMN password_changed_at {dt_type}"
        )
    elif dialect == "postgresql":
        col_type = col_map["password_changed_at"].get("type")
        if col_type is not None and not getattr(col_type, "timezone", False):
            sync_conn.exec_driver_sql(
                "ALTER TABLE users "
                "ALTER COLUMN password_changed_at "
                "TYPE TIMESTAMP WITH TIME ZONE "
                "USING password_changed_at AT TIME ZONE 'UTC'"
            )


async def init_db() -> None:
    """Create all tables and ensure forward-compatible columns. Called on startup."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(_ensure_user_department_columns)
        await conn.run_sync(_ensure_user_token_version_columns)
        await conn.run_sync(_ensure_model_key_column)
        await conn.run_sync(_backfill_legacy_patient_departments)
        await conn.run_sync(_normalize_legacy_pulmonology_probabilities)
    logger.info("Database tables created/verified.")


async def close_db() -> None:
    """Dispose engine connections. Called on application shutdown."""
    await engine.dispose()
    logger.info("Database connections closed.")
