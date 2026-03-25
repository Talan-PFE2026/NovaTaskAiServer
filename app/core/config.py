from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, computed_field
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

    novatask_internal_base_url: str = Field(alias="NOVATASK_INTERNAL_BASE_URL")
    novatask_internal_api_key: str = Field(alias="NOVATASK_INTERNAL_API_KEY")
    novatask_internal_service_name: str = Field(alias="NOVATASK_INTERNAL_SERVICE_NAME")

    chat_provider_default: Literal["ollama", "groq"] = Field(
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

    database_url: str = Field(alias="DATABASE_URL")
    redis_url: str = Field(alias="REDIS_URL")
    kafka_bootstrap_servers: str = Field(alias="KAFKA_BOOTSTRAP_SERVERS")
    kafka_topic_domain_events: str = Field(
        default="novatask.domain-events.v1",
        alias="KAFKA_TOPIC_DOMAIN_EVENTS",
    )

    max_chunk_tokens: int = Field(default=512, alias="MAX_CHUNK_TOKENS")
    search_top_k: int = Field(default=8, alias="SEARCH_TOP_K")

    prompt_root: str = Field(default_factory=_default_prompt_root)
    internal_request_timeout_seconds: float = 8.0
    provider_request_timeout_seconds: float = 45.0
    auto_create_schema: bool = False
    validate_provider_models_on_startup: bool = False
    feature_chat_providers_json: str | None = Field(default=None)

    @computed_field
    @property
    def prompt_root_path(self) -> Path:
        return Path(self.prompt_root).resolve()

    @computed_field
    @property
    def feature_chat_providers(self) -> dict[str, Literal["ollama", "groq"]]:
        if not self.feature_chat_providers_json:
            return {}
        raw = json.loads(self.feature_chat_providers_json)
        return {str(key): str(value) for key, value in raw.items()}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
