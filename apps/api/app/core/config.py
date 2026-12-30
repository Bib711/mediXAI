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
    # Hybrid RAG Clinical Explanation Engine settings (shared across all specialties)
    rag_enabled: bool = Field(default=True, alias="MEDIXAI_RAG_ENABLED")
    rag_kb_dir: str = Field(
        default="../../knowledge_base/medical_kb",
        alias="MEDIXAI_RAG_KB_DIR",
    )
    rag_index_dir: str = Field(
        default="../../knowledge_base/index",
        alias="MEDIXAI_RAG_INDEX_DIR",
    )
    rag_embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        alias="MEDIXAI_RAG_EMBEDDING_MODEL",
    )
    rag_reranker_model: str = Field(
        default="BAAI/bge-reranker-base",
        alias="MEDIXAI_RAG_RERANKER_MODEL",
    )
    rag_enable_dense: bool = Field(default=True, alias="MEDIXAI_RAG_ENABLE_DENSE")
    # Default false based on measured 4-way benchmark (hybrid_rrf: MRR 1.0000 @ 31.5ms
    # vs zero-shot bge-reranker-base: MRR 0.8147 @ 11.7s CPU). Enable to evaluate
    # biomedical cross-encoders via MEDIXAI_RAG_RERANKER_MODEL.
    rag_enable_reranker: bool = Field(default=False, alias="MEDIXAI_RAG_ENABLE_RERANKER")
    rag_device: str = Field(default="cpu", alias="MEDIXAI_RAG_DEVICE")
    rag_rrf_k: int = Field(default=60, alias="MEDIXAI_RAG_RRF_K")
    rag_sparse_top_k: int = Field(default=12, alias="MEDIXAI_RAG_SPARSE_TOP_K")
    rag_dense_top_k: int = Field(default=12, alias="MEDIXAI_RAG_DENSE_TOP_K")
    rag_rerank_top_k: int = Field(default=6, alias="MEDIXAI_RAG_RERANK_TOP_K")
    rag_cache_ttl_seconds: int = Field(default=3600, alias="MEDIXAI_RAG_CACHE_TTL_SECONDS")
    rag_llm_provider: str = Field(default="groq", alias="MEDIXAI_RAG_LLM_PROVIDER")
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    groq_model: str = Field(default="openai/gpt-oss-120b", alias="GROQ_MODEL")
    rag_llm_base_url: str = Field(default="", alias="MEDIXAI_RAG_LLM_BASE_URL")
    rag_llm_api_key: str = Field(default="", alias="MEDIXAI_RAG_LLM_API_KEY")
    rag_llm_model: str = Field(default="", alias="MEDIXAI_RAG_LLM_MODEL")
    rag_llm_timeout_seconds: float = Field(
        default=25.0, alias="MEDIXAI_RAG_LLM_TIMEOUT_SECONDS"
    )
    rag_max_prompt_tokens: int = Field(default=3200, alias="MEDIXAI_RAG_MAX_PROMPT_TOKENS")
    rag_max_completion_tokens: int = Field(
        default=1200, alias="MEDIXAI_RAG_MAX_COMPLETION_TOKENS"
    )
    rag_max_retries: int = Field(default=2, alias="MEDIXAI_RAG_MAX_RETRIES")
    rag_synthetic_demo_only: bool = Field(
        default=True, alias="MEDIXAI_RAG_SYNTHETIC_DEMO_ONLY"
    )
    rag_allow_external_llm_in_prod: bool = Field(
        default=False, alias="MEDIXAI_RAG_ALLOW_EXTERNAL_LLM_IN_PROD"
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
