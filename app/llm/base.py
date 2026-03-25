from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal, Sequence, TypeVar

from pydantic import BaseModel

from app.schemas.contracts import ProviderName

MessageRole = Literal["system", "user", "assistant"]
SchemaT = TypeVar("SchemaT", bound=BaseModel)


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
    ) -> SchemaT:
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        augmented_messages = list(messages)
        augmented_messages.append(
            PromptMessage(
                role="user",
                content=(
                    "Return only JSON that matches this schema exactly:\n"
                    f"{schema_json}"
                ),
            ),
        )
        raw = self.generate_text(augmented_messages, options)
        try:
            return schema.model_validate_json(_extract_json(raw))
        except Exception:
            repair_messages = list(messages)
            repair_messages.append(
                PromptMessage(
                    role="user",
                    content=(
                        "Repair the following model output into valid JSON matching the schema. "
                        "Return JSON only.\n"
                        f"Schema:\n{schema_json}\n\nOutput:\n{raw}"
                    ),
                ),
            )
            repaired = self.generate_text(repair_messages, options)
            return schema.model_validate_json(_extract_json(repaired))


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


def _extract_json(raw: str) -> str:
    text = raw.strip()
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
