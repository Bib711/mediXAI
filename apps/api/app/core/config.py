from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    environment: str = Field(default="development", alias="MEDIXAI_ENVIRONMENT")
    api_version: str = Field(default="v1", alias="MEDIXAI_API_VERSION")
    allowed_origins: str = Field(
        default="http://localhost:5173", alias="MEDIXAI_ALLOWED_ORIGINS"
    )
    database_url: str = Field(
        default="sqlite+aiosqlite:///./medixai.db", alias="MEDIXAI_DATABASE_URL"
    )
    model_base_path: str = Field(default="../../models", alias="MEDIXAI_MODEL_PATH")
    log_level: str = Field(default="INFO", alias="MEDIXAI_LOG_LEVEL")
    app_name: str = Field(default="MediXAI API", alias="MEDIXAI_APP_NAME")

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)

    @property
    def allowed_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
