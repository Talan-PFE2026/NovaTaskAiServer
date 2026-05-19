from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Literal
from pydantic import Field, computed_field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_prompt_root() -> str:
    return str(Path(__file__).resolve().parents[1] / "prompts")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "NovaTask AI Service"
    environment: str = "development"
    api_prefix: str = "/v1"
    log_level: str = "INFO"

    novatask_inbound_service_name: str | None = Field(default=None, alias="NOVATASK_INBOUND_SERVICE_NAME")
    novatask_inbound_api_key: str | None = Field(default=None, alias="NOVATASK_INBOUND_API_KEY")
    novatask_internal_base_url: str = Field(alias="NOVATASK_INTERNAL_BASE_URL")
    novatask_internal_api_key: str = Field(alias="NOVATASK_INTERNAL_API_KEY")
    novatask_internal_service_name: str = Field(alias="NOVATASK_INTERNAL_SERVICE_NAME")

    chat_provider_default: Literal["ollama", "nvidia", "groq", "cloudflare"] = Field(
        default="ollama",
        alias="CHAT_PROVIDER_DEFAULT",
    )
    embedding_provider: Literal["ollama"] = Field(default="ollama", alias="EMBEDDING_PROVIDER")
    chat_model_fast: str = Field(alias="CHAT_MODEL_FAST")
    chat_model_reasoning: str = Field(alias="CHAT_MODEL_REASONING")
    embedding_model: str = Field(alias="EMBEDDING_MODEL")

    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    nvidia_base_url: str = Field(default="https://integrate.api.nvidia.com/v1", alias="NVIDIA_BASE_URL")
    nvidia_api_key: str | None = Field(default=None, alias="NVIDIA_API_KEY")
    groq_base_url: str = Field(default="https://api.groq.com/openai/v1", alias="GROQ_BASE_URL")
    groq_api_key: str | None = Field(default=None, alias="GROQ_API_KEY")
    cloudflare_workers_ai_base_url: str = Field(
        default="https://api.cloudflare.com/client/v4/accounts",
        alias="CLOUDFLARE_WORKERS_AI_BASE_URL",
    )
    cloudflare_account_id: str | None = Field(default=None, alias="CLOUDFLARE_ACCOUNT_ID")
    cloudflare_api_token: str | None = Field(default=None, alias="CLOUDFLARE_API_TOKEN")

    ai_postgres_host: str = Field(default="localhost", alias="AI_POSTGRES_HOST")
    ai_postgres_db: str = Field(default="novatask_ai", alias="AI_POSTGRES_DB")
    ai_postgres_user: str = Field(default="novatask", alias="AI_POSTGRES_USER")
    ai_postgres_password: str = Field(default="novatask", alias="AI_POSTGRES_PASSWORD")
    ai_postgres_port: int = Field(default=5434, alias="AI_POSTGRES_PORT")
    ai_kafka_host: str = Field(default="localhost", alias="AI_KAFKA_HOST")
    ai_kafka_external_port: int = Field(default=9094, alias="AI_KAFKA_EXTERNAL_PORT")

    database_url: str | None = Field(default=None, alias="DATABASE_URL")
    kafka_bootstrap_servers: str | None = Field(default=None, alias="KAFKA_BOOTSTRAP_SERVERS")
    kafka_topic_domain_events: str = Field(
        default="novatask.domain-events.v1",
        alias="KAFKA_TOPIC_DOMAIN_EVENTS",
    )

    max_chunk_tokens: int = Field(default=512, alias="MAX_CHUNK_TOKENS")
    search_top_k: int = Field(default=8, alias="SEARCH_TOP_K")

    prompt_root: str = Field(default_factory=_default_prompt_root)
    internal_request_timeout_seconds: float = Field(default=8.0, alias="INTERNAL_REQUEST_TIMEOUT_SECONDS")
    provider_request_timeout_seconds: float = Field(default=120.0, alias="PROVIDER_REQUEST_TIMEOUT_SECONDS")
    chat_respond_provider_timeout_seconds: float = Field(default=60.0, alias="CHAT_RESPOND_PROVIDER_TIMEOUT_SECONDS")
    auto_create_schema: bool = Field(default=False, alias="AUTO_CREATE_SCHEMA")
    validate_provider_models_on_startup: bool = Field(default=False, alias="VALIDATE_PROVIDER_MODELS_ON_STARTUP")
    feature_chat_providers_json: str | None = Field(default=None, alias="FEATURE_CHAT_PROVIDERS_JSON")

    # Connection pool sized for the AI service's request profile: short
    # AIRun/AISuggestion writes and bursty embedding/search queries.
    # Defaults are higher than SQLAlchemy's 5+10 because the Starlette
    # threadpool can drive 40 concurrent sync requests at once.
    db_pool_size: int = Field(default=20, alias="DB_POOL_SIZE")
    db_max_overflow: int = Field(default=20, alias="DB_MAX_OVERFLOW")
    db_pool_recycle_seconds: int = Field(default=1800, alias="DB_POOL_RECYCLE_SECONDS")
    db_pool_timeout_seconds: int = Field(default=10, alias="DB_POOL_TIMEOUT_SECONDS")

    # Backpressure cap for /events/index-sync. ThreadPoolExecutor's internal
    # queue is unbounded by default — without a cap, a burst of inbound
    # events can pile up indefinitely. When this many tasks are already
    # pending dispatch, the route rejects with 503 so callers retry/back off.
    event_dispatch_max_pending: int = Field(default=512, alias="EVENT_DISPATCH_MAX_PENDING")

    # Number of independent reindex worker threads to spawn from the runner.
    # Safe to raise because _claim_next_reindex_job already uses SELECT FOR
    # UPDATE SKIP LOCKED + claim leases. Set to 1 to disable concurrency.
    reindex_worker_count: int = Field(default=2, alias="REINDEX_WORKER_COUNT")

    # Hard cap on attachment payload size during indexing. A malicious or
    # accidentally-huge upload (multi-hundred-MB PDF) would otherwise load
    # fully into memory in PdfReader/DocxDocument and OOM the worker.
    # 20 MiB by default; raise via env if you actually expect bigger files.
    attachment_max_bytes: int = Field(default=20 * 1024 * 1024, alias="ATTACHMENT_MAX_BYTES")

    @model_validator(mode="after")
    def apply_local_connection_defaults(self) -> "Settings":
        if self.environment == "production" and self.auto_create_schema:
            raise ValueError(
                "AUTO_CREATE_SCHEMA must be false in production. "
                "Run 'alembic upgrade head' to apply migrations instead."
            )
        if not self.database_url:
            self.database_url = (
                "postgresql+psycopg://"
                f"{self.ai_postgres_user}:{self.ai_postgres_password}"
                f"@{self.ai_postgres_host}:{self.ai_postgres_port}/{self.ai_postgres_db}"
            )
        if not self.kafka_bootstrap_servers:
            self.kafka_bootstrap_servers = f"{self.ai_kafka_host}:{self.ai_kafka_external_port}"
        if self.chat_provider_default == "nvidia" and not self.nvidia_api_key:
            raise ValueError("NVIDIA_API_KEY must be configured when CHAT_PROVIDER_DEFAULT=nvidia.")
        if self.chat_provider_default == "groq" and not self.groq_api_key:
            raise ValueError("GROQ_API_KEY must be configured when CHAT_PROVIDER_DEFAULT=groq.")
        if self.chat_provider_default == "cloudflare" and (
            not self.cloudflare_account_id or not self.cloudflare_api_token
        ):
            raise ValueError(
                "CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN must be configured "
                "when CHAT_PROVIDER_DEFAULT=cloudflare."
            )
        if any(
            config["provider"] == "groq"
            for config in self.feature_chat_provider_overrides.values()
        ) and not self.groq_api_key:
            raise ValueError("GROQ_API_KEY must be configured when FEATURE_CHAT_PROVIDERS_JSON uses provider 'groq'.")
        if any(
            config["provider"] == "cloudflare"
            for config in self.feature_chat_provider_overrides.values()
        ) and (not self.cloudflare_account_id or not self.cloudflare_api_token):
            raise ValueError(
                "CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN must be configured "
                "when FEATURE_CHAT_PROVIDERS_JSON uses provider 'cloudflare'."
            )
        return self

    @computed_field
    @property
    def prompt_root_path(self) -> Path:
        return Path(self.prompt_root).resolve()

    @computed_field
    @property
    def trusted_caller_service_name(self) -> str:
        return self.novatask_inbound_service_name or "novatask-backend"

    @computed_field
    @property
    def trusted_caller_api_key(self) -> str:
        return self.novatask_inbound_api_key or self.novatask_internal_api_key

    @computed_field
    @property
    def feature_chat_provider_overrides(self) -> dict[str, dict[str, Any]]:
        raw = (self.feature_chat_providers_json or "").strip()
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("FEATURE_CHAT_PROVIDERS_JSON must be valid JSON.") from exc
        if not isinstance(parsed, dict):
            raise ValueError("FEATURE_CHAT_PROVIDERS_JSON must deserialize into an object.")

        normalized: dict[str, dict[str, Any]] = {}
        for feature, config in parsed.items():
            if not isinstance(feature, str) or not feature.strip():
                raise ValueError("FEATURE_CHAT_PROVIDERS_JSON keys must be non-empty feature names.")

            if isinstance(config, str):
                config = {"provider": config}
            if not isinstance(config, dict):
                raise ValueError(f"Feature override for '{feature}' must be an object or provider string.")

            provider = config.get("provider") or config.get("provider_name")
            if provider not in {"ollama", "nvidia", "groq", "cloudflare"}:
                raise ValueError(
                    f"Feature override for '{feature}' must use provider 'ollama', 'nvidia', 'groq', "
                    "or 'cloudflare'."
                )

            normalized[feature] = {
                "provider": provider,
                "fast_model": config.get("fast_model") or config.get("fastModel"),
                "reasoning_model": config.get("reasoning_model") or config.get("reasoningModel"),
            }
        return normalized


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
