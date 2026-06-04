from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal, Sequence, TypeVar

from pydantic import BaseModel, ValidationError

from app.core.exceptions import ServiceError
from app.schemas.contracts import ProviderName

MessageRole = Literal["system", "user", "assistant"]
SchemaT = TypeVar("SchemaT", bound=BaseModel)

logger = logging.getLogger(__name__)

# Cap on the raw model output we splice into the repair prompt. A reasoning
# model can easily produce multi-KB output; embedding all of it back into a
# follow-up call wastes the NVIDIA 40 RPM budget for no extra signal.
MAX_REPAIR_RAW_OUTPUT_CHARS = 4000


@dataclass(slots=True)
class PromptMessage:
    role: MessageRole
    content: str


@dataclass(slots=True)
class ChatGenerationOptions:
    model: str
    temperature: float = 0.2
    max_tokens: int | None = None
    request_id: str | None = None
    timeout_seconds: float | None = None


@dataclass(slots=True)
class EmbeddingOptions:
    model: str
    request_id: str | None = None


@dataclass(slots=True)
class ProviderCapabilities:
    supports_chat: bool
    supports_structured_output: bool
    supports_embeddings: bool
    supports_vision: bool


class ChatModel(ABC):
    provider: ProviderName
    capabilities: ProviderCapabilities

    @abstractmethod
    def generate_text(
        self,
        messages: Sequence[PromptMessage],
        options: ChatGenerationOptions,
    ) -> str:
        raise NotImplementedError

    def generate_structured(
        self,
        messages: Sequence[PromptMessage],
        schema: type[SchemaT],
        options: ChatGenerationOptions,
        *,
        repair_model: "ChatModel" | None = None,
        repair_options: ChatGenerationOptions | None = None,
    ) -> SchemaT:
        schema_json = json.dumps(
            schema.model_json_schema(),
            separators=(",", ":"),
            ensure_ascii=False,
        )
        augmented_messages = list(messages)
        augmented_messages.append(
            PromptMessage(
                role="user",
                content=(
                    "Return only JSON that matches this schema exactly:\n"
                    f"{schema_json}\n\n"
                    "Do not include JSON Schema metadata in the output "
                    "(for example: $ref, $defs, definitions, $schema)."
                ),
            ),
        )
        raw = self.generate_text(augmented_messages, options)
        try:
            return _validate_structured_json(schema, raw)
        except (json.JSONDecodeError, ValidationError, ValueError, TypeError):
            repair_executor = repair_model or self
            repair_request_options = repair_options or options
            truncated_raw = raw[:MAX_REPAIR_RAW_OUTPUT_CHARS]
            logger.warning(
                "Repair attempt fired provider=%s model=%s schema=%s raw_len=%d truncated=%s",
                repair_executor.provider,
                repair_request_options.model,
                schema.__name__,
                len(raw),
                len(raw) > MAX_REPAIR_RAW_OUTPUT_CHARS,
            )
            repair_messages = list(messages)
            repair_messages.append(
                PromptMessage(
                    role="user",
                    content=(
                        "Repair the following model output into valid JSON matching the schema. "
                        "Return JSON only.\n"
                        f"Schema:\n{schema_json}\n\nOutput:\n{truncated_raw}"
                    ),
                ),
            )
            repaired = repair_executor.generate_text(repair_messages, repair_request_options)
            try:
                return _validate_structured_json(schema, repaired)
            except (json.JSONDecodeError, ValidationError, ValueError, TypeError) as exc:
                raise ServiceError(
                    status_code=502,
                    error="provider_schema_mismatch",
                    detail=(
                        f"{repair_executor.provider.capitalize()} response could not be validated against schema "
                        f"'{schema.__name__}' after repair: {exc}"
                    ),
                    retryable=True,
                    service=repair_executor.provider,
                    extra={"schema": schema.__name__},
                ) from exc


class EmbeddingModel(ABC):
    provider: ProviderName
    capabilities: ProviderCapabilities

    @abstractmethod
    def embed_texts(
        self,
        texts: Sequence[str],
        options: EmbeddingOptions,
    ) -> list[list[float]]:
        raise NotImplementedError


def _strip_thinking_tags(text: str) -> str:
    import re
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _extract_json(raw: str) -> str:
    text = _strip_thinking_tags(raw)
    if text.startswith("```"):
        parts = text.split("```")
        for part in parts:
            stripped = part.strip()
            if stripped.startswith("{") or stripped.startswith("["):
                return stripped
    start = min((idx for idx in (text.find("{"), text.find("[")) if idx != -1), default=0)
    end = max(text.rfind("}"), text.rfind("]"))
    if end > start:
        return text[start : end + 1]
    return text


def _repair_llm_json(text: str) -> str:
    """Escape bare control characters that LLMs emit inside JSON string values."""
    result: list[str] = []
    in_string = False
    escape_next = False
    _escapes = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}
    for ch in text:
        if escape_next:
            result.append(ch)
            escape_next = False
        elif ch == "\\":
            result.append(ch)
            escape_next = True
        elif ch == '"':
            in_string = not in_string
            result.append(ch)
        elif in_string and ch in _escapes:
            result.append(_escapes[ch])
        else:
            result.append(ch)
    return "".join(result)


def _validate_structured_json(schema: type[SchemaT], raw: str) -> SchemaT:
    extracted = _extract_json(raw)
    try:
        parsed = json.loads(extracted)
    except json.JSONDecodeError:
        parsed = json.loads(_repair_llm_json(extracted))
    sanitized = _sanitize_schema_artifacts(parsed)
    return schema.model_validate(sanitized)


def _sanitize_schema_artifacts(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            if key.startswith("$") or key in {"$defs", "definitions"}:
                continue
            cleaned[key] = _sanitize_schema_artifacts(item)
        return cleaned
    if isinstance(value, list):
        cleaned_items = []
        for item in value:
            cleaned = _sanitize_schema_artifacts(item)
            if isinstance(cleaned, dict) and not cleaned:
                continue
            cleaned_items.append(cleaned)
        return cleaned_items
    return value
