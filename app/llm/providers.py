from __future__ import annotations

from collections.abc import Sequence
import logging
from time import perf_counter

import httpx

from app.core.exceptions import provider_request_error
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

logger = logging.getLogger(__name__)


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
        started_at = perf_counter()
        logger.info(
            "Chat request started provider=ollama model=%s request_id=%s messages=%s",
            options.model,
            options.request_id,
            len(messages),
        )
        try:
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
        except Exception as exc:
            duration_ms = round((perf_counter() - started_at) * 1000, 2)
            logger.exception(
                "Chat request failed provider=ollama model=%s request_id=%s duration_ms=%s",
                options.model,
                options.request_id,
                duration_ms,
            )
            raise provider_request_error(
                exc,
                provider_name="ollama",
                base_url=str(self._client.base_url),
                timeout_seconds=self._client.timeout.read or self._client.timeout.connect or 0,
                model_name=options.model,
            ) from exc
        duration_ms = round((perf_counter() - started_at) * 1000, 2)
        logger.info(
            "Chat request completed provider=ollama model=%s request_id=%s status=%s duration_ms=%s",
            options.model,
            options.request_id,
            response.status_code,
            duration_ms,
        )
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
        started_at = perf_counter()
        logger.info(
            "Embedding request started provider=ollama model=%s request_id=%s texts=%s",
            options.model,
            options.request_id,
            len(texts),
        )
        try:
            response = self._client.post(
                "/api/embed",
                headers=_request_headers(options.request_id),
                json={"model": options.model, "input": list(texts)},
            )
            response.raise_for_status()
        except Exception as exc:
            duration_ms = round((perf_counter() - started_at) * 1000, 2)
            logger.exception(
                "Embedding request failed provider=ollama model=%s request_id=%s duration_ms=%s",
                options.model,
                options.request_id,
                duration_ms,
            )
            raise provider_request_error(
                exc,
                provider_name="ollama",
                base_url=str(self._client.base_url),
                timeout_seconds=self._client.timeout.read or self._client.timeout.connect or 0,
                model_name=options.model,
            ) from exc
        duration_ms = round((perf_counter() - started_at) * 1000, 2)
        logger.info(
            "Embedding request completed provider=ollama model=%s request_id=%s status=%s duration_ms=%s",
            options.model,
            options.request_id,
            response.status_code,
            duration_ms,
        )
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
        started_at = perf_counter()
        logger.info(
            "Chat request started provider=groq model=%s request_id=%s messages=%s",
            options.model,
            options.request_id,
            len(messages),
        )
        try:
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
        except Exception as exc:
            duration_ms = round((perf_counter() - started_at) * 1000, 2)
            logger.exception(
                "Chat request failed provider=groq model=%s request_id=%s duration_ms=%s",
                options.model,
                options.request_id,
                duration_ms,
            )
            raise provider_request_error(
                exc,
                provider_name="groq",
                base_url=str(self._client.base_url),
                timeout_seconds=self._client.timeout.read or self._client.timeout.connect or 0,
                model_name=options.model,
            ) from exc
        duration_ms = round((perf_counter() - started_at) * 1000, 2)
        logger.info(
            "Chat request completed provider=groq model=%s request_id=%s status=%s duration_ms=%s",
            options.model,
            options.request_id,
            response.status_code,
            duration_ms,
        )
        data = response.json()
        return data["choices"][0]["message"]["content"]


def _request_headers(request_id: str | None) -> dict[str, str]:
    headers: dict[str, str] = {}
    if request_id:
        headers["X-Request-Id"] = request_id
    return headers
