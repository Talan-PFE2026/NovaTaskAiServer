from __future__ import annotations

from collections.abc import Sequence

import httpx

from app.core.config import Settings
from app.llm.base import (
    ChatGenerationOptions,
    ChatModel,
    EmbeddingModel,
    EmbeddingOptions,
    PromptMessage,
    ProviderCapabilities,
)


OLLAMA_CAPABILITIES = ProviderCapabilities(
    supports_chat=True,
    supports_structured_output=True,
    supports_embeddings=True,
    supports_vision=False,
)
GROQ_CAPABILITIES = ProviderCapabilities(
    supports_chat=True,
    supports_structured_output=True,
    supports_embeddings=False,
    supports_vision=False,
)


class OllamaChatModel(ChatModel):
    provider = "ollama"
    capabilities = OLLAMA_CAPABILITIES

    def __init__(self, settings: Settings) -> None:
        self._client = httpx.Client(
            base_url=settings.ollama_base_url.rstrip("/"),
            timeout=settings.provider_request_timeout_seconds,
        )

    def generate_text(
        self,
        messages: Sequence[PromptMessage],
        options: ChatGenerationOptions,
    ) -> str:
        response = self._client.post(
            "/v1/chat/completions",
            headers=_request_headers(options.request_id),
            json={
                "model": options.model,
                "messages": [{"role": message.role, "content": message.content} for message in messages],
                "temperature": options.temperature,
                "max_tokens": options.max_tokens,
            },
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]


class OllamaEmbeddingModel(EmbeddingModel):
    provider = "ollama"
    capabilities = OLLAMA_CAPABILITIES

    def __init__(self, settings: Settings) -> None:
        self._client = httpx.Client(
            base_url=settings.ollama_base_url.rstrip("/"),
            timeout=settings.provider_request_timeout_seconds,
        )

    def embed_texts(
        self,
        texts: Sequence[str],
        options: EmbeddingOptions,
    ) -> list[list[float]]:
        response = self._client.post(
            "/api/embed",
            headers=_request_headers(options.request_id),
            json={"model": options.model, "input": list(texts)},
        )
        response.raise_for_status()
        data = response.json()
        return data.get("embeddings") or [item["embedding"] for item in data["data"]]


class GroqChatModel(ChatModel):
    provider = "groq"
    capabilities = GROQ_CAPABILITIES

    def __init__(self, settings: Settings) -> None:
        self._client = httpx.Client(
            base_url=settings.groq_base_url.rstrip("/"),
            timeout=settings.provider_request_timeout_seconds,
            headers={"Authorization": f"Bearer {settings.groq_api_key}"},
        )

    def generate_text(
        self,
        messages: Sequence[PromptMessage],
        options: ChatGenerationOptions,
    ) -> str:
        response = self._client.post(
            "/chat/completions",
            headers=_request_headers(options.request_id),
            json={
                "model": options.model,
                "messages": [{"role": message.role, "content": message.content} for message in messages],
                "temperature": options.temperature,
                "max_tokens": options.max_tokens,
            },
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]


def _request_headers(request_id: str | None) -> dict[str, str]:
    headers: dict[str, str] = {}
    if request_id:
        headers["X-Request-Id"] = request_id
    return headers
