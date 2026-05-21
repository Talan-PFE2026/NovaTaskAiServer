from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from app.core.config import Settings
from app.llm.base import ChatGenerationOptions, PromptMessage, ProviderCapabilities
from app.llm.registry import ProviderRegistry, _string_or_none


def _set_common_env(monkeypatch: pytest.MonkeyPatch) -> None:
    env = {
        "NOVATASK_INTERNAL_BASE_URL": "http://localhost:8080",
        "NOVATASK_INTERNAL_API_KEY": "change-me",
        "NOVATASK_INTERNAL_SERVICE_NAME": "novatask-ai-service",
        "NOVATASK_INBOUND_SERVICE_NAME": "novatask-backend",
        "NOVATASK_INBOUND_API_KEY": "change-me",
        "CHAT_PROVIDER_DEFAULT": "ollama",
        "CHAT_MODEL_FAST": "qwen3:8b",
        "CHAT_MODEL_REASONING": "qwen3:8b",
        "EMBEDDING_PROVIDER": "ollama",
        "EMBEDDING_MODEL": "nomic-embed-text",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)


def test_string_or_none_normalizes_values() -> None:
    assert _string_or_none(" value ") == "value"
    assert _string_or_none("   ") is None
    assert _string_or_none(123) is None


def test_resolve_chat_model_applies_feature_override_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_common_env(monkeypatch)
    monkeypatch.setenv(
        "FEATURE_CHAT_PROVIDERS_JSON",
        json.dumps(
            {
                "semantic-search": {
                    "provider": "nvidia",
                    "fast_model": "deepseek-fast",
                }
            }
        ),
    )
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")

    settings = Settings(_env_file=None)
    registry = ProviderRegistry(settings)

    resolved_fast = registry.resolve_chat_model("semantic-search", "fast")
    resolved_reasoning = registry.resolve_chat_model("semantic-search", "reasoning")
    default_fast = registry.resolve_chat_model("chat-respond", "fast")

    assert resolved_fast.provider_name == "nvidia"
    assert resolved_fast.model_name == "deepseek-fast"
    assert resolved_reasoning.provider_name == "nvidia"
    assert resolved_reasoning.model_name == "deepseek-fast"
    assert default_fast.provider_name == "ollama"
    assert default_fast.model_name == "qwen3:8b"


def test_invalid_feature_override_provider_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_common_env(monkeypatch)
    monkeypatch.setenv(
        "FEATURE_CHAT_PROVIDERS_JSON",
        json.dumps({"semantic-search": {"provider": "invalid"}}),
    )

    # The provider whitelist is enforced by the Settings validator (so a bad
    # config fails fast at startup) rather than deferred to ProviderRegistry.
    with pytest.raises(ValueError, match="must use provider 'ollama', 'nvidia', 'groq', or 'cloudflare'"):
        Settings(_env_file=None)


def test_validate_startup_checks_embedding_and_provider_availability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_common_env(monkeypatch)
    settings = Settings(_env_file=None)
    registry = ProviderRegistry(settings)

    registry.settings.embedding_model = ""
    with pytest.raises(RuntimeError, match="EMBEDDING_MODEL must be configured"):
        registry.validate_startup()

    registry.settings.embedding_model = "nomic-embed-text"
    registry.settings.chat_provider_default = "unknown"  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="Chat provider 'unknown' is not available"):
        registry.validate_startup()

    registry.settings.chat_provider_default = "ollama"
    registry.settings.embedding_provider = "unknown"  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="Foundation embeddings are restricted to Ollama"):
        registry.validate_startup()


def test_validate_startup_rejects_non_structured_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_common_env(monkeypatch)
    settings = Settings(_env_file=None)
    registry = ProviderRegistry(settings)

    class _NonStructuredChatModel:
        capabilities = ProviderCapabilities(
            supports_chat=True,
            supports_structured_output=False,
            supports_embeddings=False,
            supports_vision=False,
        )

        def generate_text(self, messages: list[PromptMessage], options: ChatGenerationOptions) -> str:
            return ""

    registry._chat_models["ollama"] = _NonStructuredChatModel()  # type: ignore[assignment]

    with pytest.raises(RuntimeError, match="cannot serve structured AI features"):
        registry.resolve_chat_model("chat-respond", "fast")


def test_validate_remote_models_checks_ollama_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_common_env(monkeypatch)
    monkeypatch.setenv("VALIDATE_PROVIDER_MODELS_ON_STARTUP", "true")
    settings = Settings(_env_file=None)

    def success_tags(_: str, timeout: float) -> httpx.Response:
        request = httpx.Request("GET", "http://localhost:11434/api/tags")
        return httpx.Response(
            200,
            request=request,
            json={"models": [{"name": "nomic-embed-text:latest"}]},
        )

    monkeypatch.setattr("app.llm.registry.httpx.get", success_tags)

    ProviderRegistry(settings).validate_startup()

    def missing_tags(_: str, timeout: float) -> httpx.Response:
        request = httpx.Request("GET", "http://localhost:11434/api/tags")
        return httpx.Response(
            200,
            request=request,
            json={"models": [{"name": "another-model:latest"}]},
        )

    monkeypatch.setattr("app.llm.registry.httpx.get", missing_tags)

    with pytest.raises(RuntimeError, match="Missing models"):
        ProviderRegistry(settings).validate_startup()
