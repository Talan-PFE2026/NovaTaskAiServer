from __future__ import annotations

from dataclasses import dataclass

import httpx

from app.core.config import Settings
from app.llm.base import ChatModel, EmbeddingModel
from app.llm.providers import GroqChatModel, NVIDIAChatModel, OllamaChatModel, OllamaEmbeddingModel


@dataclass(slots=True)
class ResolvedChatModel:
    provider_name: str
    model_name: str
    model: ChatModel


class ProviderRegistry:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._chat_models: dict[str, ChatModel] = {
            "ollama": OllamaChatModel(settings),
        }
        if settings.groq_api_key:
            self._chat_models["groq"] = GroqChatModel(settings)
        if settings.nvidia_api_key:
            self._chat_models["nvidia"] = NVIDIAChatModel(settings)
        self._embedding_models: dict[str, EmbeddingModel] = {
            "ollama": OllamaEmbeddingModel(settings),
        }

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
        for feature_name, provider_name in self.settings.feature_chat_providers.items():
            model = self._chat_models.get(provider_name)
            if model is None:
                raise RuntimeError(
                    f"Feature override provider '{provider_name}' for '{feature_name}' is not configured.",
                )
            if not model.capabilities.supports_structured_output:
                raise RuntimeError(
                    f"Provider '{provider_name}' does not support structured output for '{feature_name}'.",
                )
        if self.settings.validate_provider_models_on_startup:
            self._validate_remote_models()

    def resolve_chat_model(self, feature: str, tier: str) -> ResolvedChatModel:
        provider_name = self.settings.feature_chat_providers.get(feature, self.settings.chat_provider_default)
        model = self._chat_models[provider_name]
        if not model.capabilities.supports_structured_output:
            raise RuntimeError(f"Provider '{provider_name}' cannot serve structured AI features.")
        model_name = (
            self.settings.chat_model_reasoning
            if tier == "reasoning"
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
