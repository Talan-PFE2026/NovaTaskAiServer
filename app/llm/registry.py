from __future__ import annotations

from dataclasses import dataclass
import httpx
from typing import Any

from app.core.config import Settings
from app.llm.base import ChatModel, EmbeddingModel
from app.llm.providers import (
    CloudflareWorkersAIChatModel,
    GroqChatModel,
    NvidiaChatModel,
    OllamaChatModel,
    OllamaEmbeddingModel,
)


@dataclass(slots=True)
class ResolvedChatModel:
    provider_name: str
    model_name: str
    model: ChatModel


@dataclass(slots=True)
class FeatureChatOverride:
    provider_name: str
    fast_model_name: str | None = None
    reasoning_model_name: str | None = None


class ProviderRegistry:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._chat_models: dict[str, ChatModel] = {
            "ollama": OllamaChatModel(settings),
            "nvidia": NvidiaChatModel(settings),
            "groq": GroqChatModel(settings),
            "cloudflare": CloudflareWorkersAIChatModel(settings),
        }
        self._embedding_models: dict[str, EmbeddingModel] = {
            "ollama": OllamaEmbeddingModel(settings),
        }
        self._feature_chat_overrides = self._build_feature_chat_overrides()

    def validate_startup(self) -> None:
        if not self.settings.embedding_model:
            raise RuntimeError("EMBEDDING_MODEL must be configured.")
        if self.settings.embedding_provider != "ollama":
            raise RuntimeError("Foundation embeddings are restricted to Ollama.")
        if self.settings.chat_provider_default not in self._chat_models:
            raise RuntimeError(
                f"Chat provider '{self.settings.chat_provider_default}' is not available.",
            )
        if self.settings.embedding_provider not in self._embedding_models:
            raise RuntimeError(
                f"Embedding provider '{self.settings.embedding_provider}' is not available.",
            )
        if self.settings.validate_provider_models_on_startup:
            self._validate_remote_models()

    def resolve_chat_model(self, feature: str, tier: str) -> ResolvedChatModel:
        override = self._feature_chat_overrides.get(feature)
        provider_name = override.provider_name if override else self.settings.chat_provider_default
        model = self._chat_models[provider_name]
        if not model.capabilities.supports_structured_output:
            raise RuntimeError(f"Provider '{provider_name}' cannot serve structured AI features.")
        if tier == "reasoning":
            model_name = (
                override.reasoning_model_name
                if override and override.reasoning_model_name
                else override.fast_model_name
                if override and override.fast_model_name
                else self.settings.chat_model_reasoning
            )
        else:
            model_name = (
                override.fast_model_name
                if override and override.fast_model_name
                else override.reasoning_model_name
                if override and override.reasoning_model_name
                else self.settings.chat_model_fast
            )
        return ResolvedChatModel(provider_name=provider_name, model_name=model_name, model=model)

    def get_embedding_model(self) -> tuple[str, str, EmbeddingModel]:
        provider_name = self.settings.embedding_provider
        return provider_name, self.settings.embedding_model, self._embedding_models[provider_name]

    def _validate_remote_models(self) -> None:
        response = httpx.get(
            f"{self.settings.ollama_base_url.rstrip('/')}/api/tags",
            timeout=self.settings.provider_request_timeout_seconds,
        )
        response.raise_for_status()
        names = {
            item["name"].split(":")[0]
            for item in response.json().get("models", [])
            if item.get("name")
        }
        expected = {self.settings.embedding_model.split(":")[0]}
        missing = sorted(expected - names)
        if missing:
            raise RuntimeError(
                f"Ollama startup validation failed. Missing models: {', '.join(missing)}.",
            )

    def _build_feature_chat_overrides(self) -> dict[str, FeatureChatOverride]:
        normalized: dict[str, FeatureChatOverride] = {}
        for feature, config in self.settings.feature_chat_provider_overrides.items():
            normalized[feature] = self._build_feature_override(feature, config)
        return normalized

    def _build_feature_override(self, feature: str, config: dict[str, Any]) -> FeatureChatOverride:
        provider_name = config["provider"]
        if provider_name not in self._chat_models:
            raise RuntimeError(f"Feature override for '{feature}' uses unavailable provider '{provider_name}'.")
        return FeatureChatOverride(
            provider_name=provider_name,
            fast_model_name=_string_or_none(config.get("fast_model")),
            reasoning_model_name=_string_or_none(config.get("reasoning_model")),
        )


def _string_or_none(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None
