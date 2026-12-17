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
    log_level: str = Field(default="INFO", alias="MEDIXAI_LOG_LEVEL")
    app_name: str = Field(default="MediXAI API", alias="MEDIXAI_APP_NAME")

    model_config = SettingsConfigDict(
        env_file=(str(_API_ENV_FILE), ".env"),
        extra="ignore",
        populate_by_name=True,
    )

    @property
    def allowed_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
