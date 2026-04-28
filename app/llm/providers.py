from __future__ import annotations

from collections.abc import Sequence
import json
import logging
from time import perf_counter
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.core.exceptions import ServiceError, provider_request_error, provider_response_error
from app.core.config import Settings
from app.llm.base import (
    ChatGenerationOptions,
    ChatModel,
    EmbeddingModel,
    EmbeddingOptions,
    PromptMessage,
    ProviderCapabilities,
    _sanitize_schema_artifacts,
)

_SchemaT = TypeVar("_SchemaT", bound=BaseModel)


OLLAMA_CAPABILITIES = ProviderCapabilities(
    supports_chat=True,
    supports_structured_output=True,
    supports_embeddings=True,
    supports_vision=False,
)
NVIDIA_CHAT_CAPABILITIES = ProviderCapabilities(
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
        timeout_seconds = options.timeout_seconds or self._effective_timeout_seconds()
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
                    "reasoning_effort": "none",
                },
                timeout=timeout_seconds,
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
                timeout_seconds=timeout_seconds,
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
        try:
            data = response.json()
        except Exception as exc:
            logger.exception(
                "Chat response parsing failed provider=ollama model=%s request_id=%s",
                options.model,
                options.request_id,
            )
            raise provider_response_error(
                exc,
                provider_name="ollama",
                model_name=options.model,
                context="chat response body",
            ) from exc
        try:
            return _extract_chat_content(data)
        except Exception as exc:
            logger.exception(
                "Chat response payload validation failed provider=ollama model=%s request_id=%s",
                options.model,
                options.request_id,
            )
            raise provider_response_error(
                exc,
                provider_name="ollama",
                model_name=options.model,
                context="chat response payload",
            ) from exc

    def generate_structured(
        self,
        messages: Sequence[PromptMessage],
        schema: type[_SchemaT],
        options: ChatGenerationOptions,
        *,
        repair_model: ChatModel | None = None,
        repair_options: ChatGenerationOptions | None = None,
    ) -> _SchemaT:
        # Ollama's native /api/chat accepts a JSON schema via `format`, which
        # forces well-formed output and removes the need for a repair round-trip.
        # We also set `think: false` so reasoning-capable models (e.g. qwen3)
        # don't spend the output budget on hidden thoughts.
        started_at = perf_counter()
        timeout_seconds = options.timeout_seconds or self._effective_timeout_seconds()
        payload: dict[str, object] = {
            "model": options.model,
            "messages": [{"role": message.role, "content": message.content} for message in messages],
            "stream": False,
            "think": False,
            "format": schema.model_json_schema(),
            "options": {"temperature": options.temperature},
        }
        if options.max_tokens is not None:
            payload["options"]["num_predict"] = options.max_tokens  # type: ignore[index]
        logger.info(
            "Structured chat request started provider=ollama model=%s request_id=%s schema=%s",
            options.model,
            options.request_id,
            schema.__name__,
        )
        try:
            response = self._client.post(
                "/api/chat",
                headers=_request_headers(options.request_id),
                json=payload,
                timeout=timeout_seconds,
            )
            response.raise_for_status()
        except Exception as exc:
            duration_ms = round((perf_counter() - started_at) * 1000, 2)
            logger.exception(
                "Structured chat request failed provider=ollama model=%s request_id=%s duration_ms=%s",
                options.model,
                options.request_id,
                duration_ms,
            )
            raise provider_request_error(
                exc,
                provider_name="ollama",
                base_url=str(self._client.base_url),
                timeout_seconds=timeout_seconds,
                model_name=options.model,
            ) from exc
        duration_ms = round((perf_counter() - started_at) * 1000, 2)
        logger.info(
            "Structured chat request completed provider=ollama model=%s request_id=%s duration_ms=%s",
            options.model,
            options.request_id,
            duration_ms,
        )
        try:
            data = response.json()
        except Exception as exc:
            raise provider_response_error(
                exc,
                provider_name="ollama",
                model_name=options.model,
                context="chat response body",
            ) from exc
        message = data.get("message") or {}
        raw_content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(raw_content, str) or not raw_content.strip():
            raise ServiceError(
                status_code=502,
                error="provider_empty_response",
                detail=(
                    f"Ollama returned an empty structured response for schema '{schema.__name__}'. "
                    f"done_reason={data.get('done_reason')}"
                ),
                retryable=True,
                service="ollama",
                extra={"schema": schema.__name__},
            )
        try:
            parsed = json.loads(raw_content)
        except json.JSONDecodeError as exc:
            raise ServiceError(
                status_code=502,
                error="provider_schema_mismatch",
                detail=(
                    f"Ollama structured response was not valid JSON for schema '{schema.__name__}': {exc}"
                ),
                retryable=True,
                service="ollama",
                extra={"schema": schema.__name__},
            ) from exc
        sanitized = _sanitize_schema_artifacts(parsed)
        try:
            return schema.model_validate(sanitized)
        except ValidationError as exc:
            raise ServiceError(
                status_code=502,
                error="provider_schema_mismatch",
                detail=(
                    f"Ollama structured response did not validate against schema '{schema.__name__}': {exc}"
                ),
                retryable=True,
                service="ollama",
                extra={"schema": schema.__name__},
            ) from exc

    def _effective_timeout_seconds(self) -> float:
        return float(self._client.timeout.read or self._client.timeout.connect or 0)


class NvidiaChatModel(ChatModel):
    provider = "nvidia"
    capabilities = NVIDIA_CHAT_CAPABILITIES

    def __init__(self, settings: Settings) -> None:
        self._api_key = settings.nvidia_api_key
        self._client = httpx.Client(
            base_url=f"{settings.nvidia_base_url.rstrip('/')}/",
            timeout=settings.provider_request_timeout_seconds,
        )

    def generate_text(
        self,
        messages: Sequence[PromptMessage],
        options: ChatGenerationOptions,
    ) -> str:
        started_at = perf_counter()
        timeout_seconds = options.timeout_seconds or self._effective_timeout_seconds()
        logger.info(
            "Chat request started provider=nvidia model=%s request_id=%s messages=%s",
            options.model,
            options.request_id,
            len(messages),
        )
        payload = {
            "model": options.model,
            "messages": [{"role": message.role, "content": message.content} for message in messages],
            "stream": False,
            "temperature": options.temperature,
        }
        if options.max_tokens is not None:
            payload["max_tokens"] = options.max_tokens
        try:
            response = self._client.post(
                "chat/completions",
                headers={
                    **_request_headers(options.request_id),
                    "Authorization": f"Bearer {self._api_key}",
                    "Accept": "application/json",
                },
                json=payload,
                timeout=timeout_seconds,
            )
            response.raise_for_status()
        except Exception as exc:
            duration_ms = round((perf_counter() - started_at) * 1000, 2)
            logger.exception(
                "Chat request failed provider=nvidia model=%s request_id=%s duration_ms=%s",
                options.model,
                options.request_id,
                duration_ms,
            )
            raise provider_request_error(
                exc,
                provider_name="nvidia",
                base_url=str(self._client.base_url),
                timeout_seconds=timeout_seconds,
                model_name=options.model,
            ) from exc
        duration_ms = round((perf_counter() - started_at) * 1000, 2)
        logger.info(
            "Chat request completed provider=nvidia model=%s request_id=%s status=%s duration_ms=%s",
            options.model,
            options.request_id,
            response.status_code,
            duration_ms,
        )
        try:
            data = response.json()
        except Exception as exc:
            logger.exception(
                "Chat response parsing failed provider=nvidia model=%s request_id=%s",
                options.model,
                options.request_id,
            )
            raise provider_response_error(
                exc,
                provider_name="nvidia",
                model_name=options.model,
                context="chat response body",
            ) from exc
        try:
            return _extract_chat_content(data)
        except Exception as exc:
            logger.exception(
                "Chat response payload validation failed provider=nvidia model=%s request_id=%s",
                options.model,
                options.request_id,
            )
            raise provider_response_error(
                exc,
                provider_name="nvidia",
                model_name=options.model,
                context="chat response payload",
            ) from exc

    def _effective_timeout_seconds(self) -> float:
        return float(self._client.timeout.read or self._client.timeout.connect or 0)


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
        try:
            data = response.json()
        except Exception as exc:
            logger.exception(
                "Embedding response parsing failed provider=ollama model=%s request_id=%s",
                options.model,
                options.request_id,
            )
            raise provider_response_error(
                exc,
                provider_name="ollama",
                model_name=options.model,
                context="embedding response body",
            ) from exc
        try:
            return data.get("embeddings") or [item["embedding"] for item in data["data"]]
        except Exception as exc:
            logger.exception(
                "Embedding response payload validation failed provider=ollama model=%s request_id=%s",
                options.model,
                options.request_id,
            )
            raise provider_response_error(
                exc,
                provider_name="ollama",
                model_name=options.model,
                context="embedding response payload",
            ) from exc


def _request_headers(request_id: str | None) -> dict[str, str]:
    headers: dict[str, str] = {}
    if request_id:
        headers["X-Request-Id"] = request_id
    return headers


def _extract_ollama_chat_content(payload: dict[str, object]) -> str:
    message = payload.get("message")
    if not isinstance(message, dict):
        raise ValueError("Ollama response did not include a message object.")
    content = message.get("content")
    if isinstance(content, str):
        return _strip_thinking_tags(content)
    raise ValueError("Ollama response content was not a string.")


def _extract_chat_content(payload: dict[str, object]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("Provider response did not include any chat choices.")
    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        raise ValueError("Provider response choice was not an object.")
    message = first_choice.get("message")
    if not isinstance(message, dict):
        raise ValueError("Provider response did not include a message object.")
    content = message.get("content")
    if isinstance(content, str):
        return _strip_thinking_tags(content)
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if not isinstance(item, dict):
                continue
            text = item.get("text")
            if isinstance(text, str):
                parts.append(text)
        if parts:
            return _strip_thinking_tags("\n".join(parts))
    # Reasoning models (e.g. nvidia/llama-3.3-nemotron-super-49b-v1.5) set content=null
    # and place the full output (including <think> blocks) in reasoning_content.
    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning.strip():
        return _strip_thinking_tags(reasoning)
    logger.warning("Unexpected provider response shape message_keys=%s", list(message.keys()))
    raise ValueError("Provider response content was not a supported text shape.")


def _strip_thinking_tags(text: str) -> str:
    """Remove <think>...</think> blocks produced by reasoning models."""
    import re
    stripped = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return stripped if stripped else text


