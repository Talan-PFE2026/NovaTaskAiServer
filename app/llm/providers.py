from __future__ import annotations

from collections.abc import Iterator, Sequence
import json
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
NVIDIA_CAPABILITIES = ProviderCapabilities(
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


class _OpenAICompatibleChatModel(ChatModel):
    provider = "groq"
    capabilities = GROQ_CAPABILITIES

    def __init__(
        self,
        *,
        provider_name: str,
        base_url: str,
        api_key: str,
        timeout_seconds: float,
        capabilities: ProviderCapabilities,
    ) -> None:
        self.provider = provider_name
        self.capabilities = capabilities
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=timeout_seconds,
            headers={"Authorization": f"Bearer {api_key}"},
        )

    def build_payload(
        self,
        messages: Sequence[PromptMessage],
        options: ChatGenerationOptions,
    ) -> dict[str, object]:
        return {
            "model": options.model,
            "messages": [{"role": message.role, "content": message.content} for message in messages],
            "temperature": options.temperature,
            "max_tokens": options.max_tokens,
        }

    def generate_text(
        self,
        messages: Sequence[PromptMessage],
        options: ChatGenerationOptions,
    ) -> str:
        started_at = perf_counter()
        logger.info(
            "Chat request started provider=%s model=%s request_id=%s messages=%s",
            self.provider,
            options.model,
            options.request_id,
            len(messages),
        )
        try:
            response = self._client.post(
                "/chat/completions",
                headers=_request_headers(options.request_id),
                json=self.build_payload(messages, options),
            )
            response.raise_for_status()
        except Exception as exc:
            duration_ms = round((perf_counter() - started_at) * 1000, 2)
            logger.exception(
                "Chat request failed provider=%s model=%s request_id=%s duration_ms=%s",
                self.provider,
                options.model,
                options.request_id,
                duration_ms,
            )
            raise provider_request_error(
                exc,
                provider_name=self.provider,
                base_url=str(self._client.base_url),
                timeout_seconds=self._client.timeout.read or self._client.timeout.connect or 0,
                model_name=options.model,
            ) from exc
        duration_ms = round((perf_counter() - started_at) * 1000, 2)
        logger.info(
            "Chat request completed provider=%s model=%s request_id=%s status=%s duration_ms=%s",
            self.provider,
            options.model,
            options.request_id,
            response.status_code,
            duration_ms,
        )
        data = response.json()
        return _extract_openai_message_content(data)


class GroqChatModel(_OpenAICompatibleChatModel):
    provider = "groq"
    capabilities = GROQ_CAPABILITIES

    def __init__(self, settings: Settings) -> None:
        super().__init__(
            provider_name="groq",
            base_url=settings.groq_base_url,
            api_key=settings.groq_api_key or "",
            timeout_seconds=settings.provider_request_timeout_seconds,
            capabilities=GROQ_CAPABILITIES,
        )


class NVIDIAChatModel(_OpenAICompatibleChatModel):
    provider = "nvidia"
    capabilities = NVIDIA_CAPABILITIES

    def __init__(self, settings: Settings) -> None:
        super().__init__(
            provider_name="nvidia",
            base_url=settings.nvidia_base_url,
            api_key=settings.nvidia_api_key or "",
            timeout_seconds=settings.provider_request_timeout_seconds,
            capabilities=NVIDIA_CAPABILITIES,
        )
        self._top_p = settings.nvidia_chat_top_p
        self._thinking = settings.nvidia_chat_thinking
        self._max_tokens = settings.nvidia_chat_max_tokens

    def build_payload(
        self,
        messages: Sequence[PromptMessage],
        options: ChatGenerationOptions,
    ) -> dict[str, object]:
        payload = super().build_payload(messages, options)
        payload["top_p"] = self._top_p
        payload["max_tokens"] = options.max_tokens or self._max_tokens
        if self._thinking:
            payload["chat_template_kwargs"] = {"thinking": True}
        return payload

    def generate_text(
        self,
        messages: Sequence[PromptMessage],
        options: ChatGenerationOptions,
    ) -> str:
        started_at = perf_counter()
        logger.info(
            "Chat request started provider=%s model=%s request_id=%s messages=%s",
            self.provider,
            options.model,
            options.request_id,
            len(messages),
        )
        try:
            payload = self.build_payload(messages, options)
            payload["stream"] = True
            streamed_text: list[str] = []
            fallback_payloads: list[dict[str, object]] = []
            with self._client.stream(
                "POST",
                "/chat/completions",
                headers={
                    **_request_headers(options.request_id),
                    "Accept": "text/event-stream",
                },
                json=payload,
            ) as response:
                response.raise_for_status()
                for raw_event in _iter_sse_payloads(response):
                    try:
                        event = json.loads(raw_event)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(event, dict):
                        fallback_payloads.append(event)
                        delta_text = _extract_openai_delta_content(event)
                        if delta_text:
                            streamed_text.append(delta_text)
            text = "".join(streamed_text).strip()
            if not text:
                for payload_event in reversed(fallback_payloads):
                    text = _extract_openai_message_content(payload_event).strip()
                    if text:
                        break
        except Exception as exc:
            duration_ms = round((perf_counter() - started_at) * 1000, 2)
            logger.exception(
                "Chat request failed provider=%s model=%s request_id=%s duration_ms=%s",
                self.provider,
                options.model,
                options.request_id,
                duration_ms,
            )
            raise provider_request_error(
                exc,
                provider_name=self.provider,
                base_url=str(self._client.base_url),
                timeout_seconds=self._client.timeout.read or self._client.timeout.connect or 0,
                model_name=options.model,
            ) from exc
        duration_ms = round((perf_counter() - started_at) * 1000, 2)
        logger.info(
            "Chat request completed provider=%s model=%s request_id=%s duration_ms=%s streamed=%s",
            self.provider,
            options.model,
            options.request_id,
            duration_ms,
            True,
        )
        return text


def _request_headers(request_id: str | None) -> dict[str, str]:
    headers: dict[str, str] = {}
    if request_id:
        headers["X-Request-Id"] = request_id
    return headers


def _iter_sse_payloads(response: httpx.Response) -> Iterator[str]:
    data_lines: list[str] = []
    for line in response.iter_lines():
        if line is None:
            continue
        if line == "":
            if data_lines:
                yield "\n".join(data_lines)
                data_lines = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            payload = line[5:].lstrip()
            if payload == "[DONE]":
                return
            data_lines.append(payload)
    if data_lines:
        yield "\n".join(data_lines)


def _extract_openai_message_content(data: dict[str, object]) -> str:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""

    first = choices[0]
    if not isinstance(first, dict):
        return ""

    message = first.get("message")
    if not isinstance(message, dict):
        return ""

    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        if parts:
            return "".join(parts)

    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str):
        return reasoning
    return ""


def _extract_openai_delta_content(data: dict[str, object]) -> str:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""

    first = choices[0]
    if not isinstance(first, dict):
        return ""

    delta = first.get("delta")
    if not isinstance(delta, dict):
        return ""

    content = delta.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""
