from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, computed_field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_prompt_root() -> str:
    return str(Path(__file__).resolve().parents[1] / "prompts")


ChatProviderName = Literal["ollama", "groq", "nvidia"]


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

    chat_provider_default: ChatProviderName = Field(
        default="ollama",
        alias="CHAT_PROVIDER_DEFAULT",
    )
    embedding_provider: Literal["ollama"] = Field(
        default="ollama",
        alias="EMBEDDING_PROVIDER",
    )
    chat_model_fast: str = Field(alias="CHAT_MODEL_FAST")
    chat_model_reasoning: str = Field(alias="CHAT_MODEL_REASONING")
    embedding_model: str = Field(alias="EMBEDDING_MODEL")

    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    groq_api_key: str | None = Field(default=None, alias="GROQ_API_KEY")
    groq_base_url: str = Field(
        default="https://api.groq.com/openai/v1",
        alias="GROQ_BASE_URL",
    )
    nvidia_api_key: str | None = Field(default=None, alias="NVIDIA_API_KEY")
    nvidia_base_url: str = Field(
        default="https://integrate.api.nvidia.com/v1",
        alias="NVIDIA_BASE_URL",
    )
    nvidia_chat_top_p: float = Field(default=0.95, alias="NVIDIA_CHAT_TOP_P")
    nvidia_chat_thinking: bool = Field(default=True, alias="NVIDIA_CHAT_THINKING")
    nvidia_chat_max_tokens: int = Field(default=2048, alias="NVIDIA_CHAT_MAX_TOKENS")

    ai_postgres_host: str = Field(default="localhost", alias="AI_POSTGRES_HOST")
    ai_postgres_db: str = Field(default="novatask_ai", alias="AI_POSTGRES_DB")
    ai_postgres_user: str = Field(default="novatask", alias="AI_POSTGRES_USER")
    ai_postgres_password: str = Field(default="novatask", alias="AI_POSTGRES_PASSWORD")
    ai_postgres_port: int = Field(default=5434, alias="AI_POSTGRES_PORT")
    ai_redis_host: str = Field(default="localhost", alias="AI_REDIS_HOST")
    ai_redis_port: int = Field(default=6380, alias="AI_REDIS_PORT")
    ai_kafka_host: str = Field(default="localhost", alias="AI_KAFKA_HOST")
    ai_kafka_external_port: int = Field(default=9094, alias="AI_KAFKA_EXTERNAL_PORT")

    database_url: str | None = Field(default=None, alias="DATABASE_URL")
    redis_url: str | None = Field(default=None, alias="REDIS_URL")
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
    auto_create_schema: bool = Field(default=False, alias="AUTO_CREATE_SCHEMA")
    validate_provider_models_on_startup: bool = Field(default=False, alias="VALIDATE_PROVIDER_MODELS_ON_STARTUP")
    feature_chat_providers_json: str | None = Field(default=None, alias="FEATURE_CHAT_PROVIDERS_JSON")

    @model_validator(mode="after")
    def apply_local_connection_defaults(self) -> "Settings":
        if not self.database_url:
            self.database_url = (
                "postgresql+psycopg://"
                f"{self.ai_postgres_user}:{self.ai_postgres_password}"
                f"@{self.ai_postgres_host}:{self.ai_postgres_port}/{self.ai_postgres_db}"
            )
        if not self.redis_url:
            self.redis_url = f"redis://{self.ai_redis_host}:{self.ai_redis_port}/0"
        if not self.kafka_bootstrap_servers:
            self.kafka_bootstrap_servers = f"{self.ai_kafka_host}:{self.ai_kafka_external_port}"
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
    def feature_chat_providers(self) -> dict[str, ChatProviderName]:
        if not self.feature_chat_providers_json:
            return {}
        raw = json.loads(self.feature_chat_providers_json)
        return {str(key): str(value) for key, value in raw.items()}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
