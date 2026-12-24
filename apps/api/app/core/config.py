from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_API_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    environment: str = Field(default="development", alias="MEDIXAI_ENVIRONMENT")
    demo_mode: bool = Field(default=True, alias="MEDIXAI_DEMO_MODE")
    api_version: str = Field(default="v1", alias="MEDIXAI_API_VERSION")
    allowed_origins: str = Field(
        default="http://localhost:5173", alias="MEDIXAI_ALLOWED_ORIGINS"
    )
    database_url: str = Field(
        default="sqlite+aiosqlite:///./medixai.db", alias="MEDIXAI_DATABASE_URL"
    )
    model_base_path: str = Field(default="../../models", alias="MEDIXAI_MODEL_PATH")
    pulmonology_demo_enabled: bool = Field(
        default=True, alias="MEDIXAI_PULMONOLOGY_DEMO_ENABLED"
    )
    pulmonology_model_dir: str = Field(
        default="../../models/artifacts/pulmonology/joint15-tbx11k",
        alias="MEDIXAI_PULMONOLOGY_MODEL_DIR",
    )
    pulmonology_device: str = Field(default="cpu", alias="MEDIXAI_PULMONOLOGY_DEVICE")
    pulmonology_feedback_db_path: str = Field(
        default="./pulmonology_feedback.db",
        alias="MEDIXAI_PULMONOLOGY_FEEDBACK_DB_PATH",
    )
    intake_upload_dir: str = Field(
        default="./uploads/intake",
        alias="MEDIXAI_INTAKE_UPLOAD_DIR",
    )
    ecg_enabled: bool = Field(default=True, alias="MEDIXAI_ECG_ENABLED")
    ecg_model_dir: str = Field(
        default="../../models/artifacts/cardiology_ecg/resnet1d18-cardio14",
        alias="MEDIXAI_ECG_MODEL_DIR",
    )
    ecg_evaluation_dir: str = Field(
        default="../../models/evaluation/cardiology_ecg",
        alias="MEDIXAI_ECG_EVALUATION_DIR",
    )
    ecg_device: str = Field(default="cpu", alias="MEDIXAI_ECG_DEVICE")
    jwt_secret: str = Field(default="", alias="MEDIXAI_JWT_SECRET")
    jwt_expire_minutes: int = Field(default=480, alias="MEDIXAI_JWT_EXPIRE_MINUTES")
    allow_self_register: bool = Field(default=False, alias="MEDIXAI_ALLOW_SELF_REGISTER")
    reconciliation_window_hours: int = Field(
        default=24, alias="MEDIXAI_RECONCILIATION_WINDOW_HOURS"
    )
    osteology_demo_enabled: bool = Field(
        default=True, alias="MEDIXAI_OSTEOLOGY_DEMO_ENABLED"
    )
    osteology_model_dir: str = Field(
        default="../../models/artifacts/osteology",
        alias="MEDIXAI_OSTEOLOGY_MODEL_DIR",
    )
    osteology_device: str = Field(default="cpu", alias="MEDIXAI_OSTEOLOGY_DEVICE")
    osteology_feedback_db_path: str = Field(
        default="./osteology_feedback.db",
        alias="MEDIXAI_OSTEOLOGY_FEEDBACK_DB_PATH",
    )
    log_level: str = Field(default="INFO", alias="MEDIXAI_LOG_LEVEL")
    app_name: str = Field(default="MediXAI API", alias="MEDIXAI_APP_NAME")

    model_config = SettingsConfigDict(
        env_file=(str(_API_ENV_FILE), ".env"),
        extra="ignore",
        populate_by_name=True,
    )

    @property
    def is_production(self) -> bool:
        return self.environment.strip().lower() == "production"

    @property
    def allowed_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]

    def validate_security(self) -> None:
        """Fail fast on insecure settings when running in production mode."""
        if not self.is_production:
            return
        weak_values = {"", "changeme", "secret", "dev", "development", "your-secret-here"}
        if self.jwt_secret.strip().lower() in weak_values or len(self.jwt_secret.strip()) < 32:
            raise RuntimeError(
                "MEDIXAI_ENVIRONMENT=production requires MEDIXAI_JWT_SECRET to be set "
                "to a random secret of at least 32 characters."
            )
        if any(origin == "*" for origin in self.allowed_origin_list):
            raise RuntimeError(
                "MEDIXAI_ENVIRONMENT=production does not allow wildcard '*' in "
                "MEDIXAI_ALLOWED_ORIGINS."
            )


@lru_cache
def get_settings() -> Settings:
    return Settings()
