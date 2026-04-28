from __future__ import annotations

import pytest

from app.core.config import Settings
from app.llm.providers import (
    CloudflareWorkersAIChatModel,
    GroqChatModel,
    NvidiaChatModel,
    OllamaChatModel,
    OllamaEmbeddingModel,
)
from app.llm.registry import ProviderRegistry


def _set_common_env(monkeypatch: pytest.MonkeyPatch) -> None:
    env = {
        "NOVATASK_INTERNAL_BASE_URL": "http://localhost:8080",
        "NOVATASK_INTERNAL_API_KEY": "change-me",
        "NOVATASK_INTERNAL_SERVICE_NAME": "novatask-ai-service",
        "NOVATASK_INBOUND_SERVICE_NAME": "novatask-backend",
        "NOVATASK_INBOUND_API_KEY": "change-me",
        "CHAT_PROVIDER_DEFAULT": "nvidia",
        "CHAT_MODEL_FAST": "deepseek-ai/deepseek-v3.1-terminus",
        "CHAT_MODEL_REASONING": "deepseek-ai/deepseek-v3.1-terminus",
        "EMBEDDING_PROVIDER": "ollama",
        "EMBEDDING_MODEL": "nomic-embed-text",
        "NVIDIA_API_KEY": "test-key",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    for key in (
        "FEATURE_CHAT_PROVIDERS_JSON",
        "GROQ_API_KEY",
        "CLOUDFLARE_ACCOUNT_ID",
        "CLOUDFLARE_API_TOKEN",
    ):
        monkeypatch.delenv(key, raising=False)


def test_registry_resolves_nvidia_chat_and_ollama_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_common_env(monkeypatch)
    settings = Settings(_env_file=None)

    registry = ProviderRegistry(settings)
    registry.validate_startup()

    resolved = registry.resolve_chat_model("chat-respond", "fast")
    provider_name, embedding_model_name, embedding_model = registry.get_embedding_model()

    assert resolved.provider_name == "nvidia"
    assert resolved.model_name == "deepseek-ai/deepseek-v3.1-terminus"
    assert isinstance(resolved.model, NvidiaChatModel)
    assert provider_name == "ollama"
    assert embedding_model_name == "nomic-embed-text"
    assert isinstance(embedding_model, OllamaEmbeddingModel)


def test_registry_resolves_groq_feature_override_and_ollama_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_common_env(monkeypatch)
    monkeypatch.setenv("CHAT_PROVIDER_DEFAULT", "ollama")
    monkeypatch.setenv("CHAT_MODEL_FAST", "qwen3:8b")
    monkeypatch.setenv("CHAT_MODEL_REASONING", "qwen3:8b")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv(
        "FEATURE_CHAT_PROVIDERS_JSON",
        (
            '{"chat-respond":{"provider":"groq",'
            '"fast_model":"llama-3.1-8b-instant",'
            '"reasoning_model":"llama-3.3-70b-versatile"}}'
        ),
    )
    settings = Settings(_env_file=None)

    registry = ProviderRegistry(settings)
    registry.validate_startup()

    fast = registry.resolve_chat_model("chat-respond", "fast")
    reasoning = registry.resolve_chat_model("chat-respond", "reasoning")
    default = registry.resolve_chat_model("issue-draft", "fast")
    provider_name, embedding_model_name, embedding_model = registry.get_embedding_model()

    assert fast.provider_name == "groq"
    assert fast.model_name == "llama-3.1-8b-instant"
    assert isinstance(fast.model, GroqChatModel)
    assert reasoning.provider_name == "groq"
    assert reasoning.model_name == "llama-3.3-70b-versatile"
    assert isinstance(default.model, OllamaChatModel)
    assert provider_name == "ollama"
    assert embedding_model_name == "nomic-embed-text"
    assert isinstance(embedding_model, OllamaEmbeddingModel)


def test_registry_resolves_cloudflare_feature_override_and_ollama_embeddings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_common_env(monkeypatch)
    monkeypatch.setenv("CHAT_PROVIDER_DEFAULT", "ollama")
    monkeypatch.setenv("CHAT_MODEL_FAST", "qwen3:8b")
    monkeypatch.setenv("CHAT_MODEL_REASONING", "qwen3:8b")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "account-123")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "test-token")
    monkeypatch.setenv(
        "FEATURE_CHAT_PROVIDERS_JSON",
        (
            '{"project-copilot":{"provider":"cloudflare",'
            '"fast_model":"@cf/meta/llama-4-scout-17b-16e-instruct",'
            '"reasoning_model":"@cf/meta/llama-4-scout-17b-16e-instruct"}}'
        ),
    )
    settings = Settings(_env_file=None)

    registry = ProviderRegistry(settings)
    registry.validate_startup()

    fast = registry.resolve_chat_model("project-copilot", "fast")
    reasoning = registry.resolve_chat_model("project-copilot", "reasoning")
    default = registry.resolve_chat_model("issue-draft", "fast")
    provider_name, embedding_model_name, embedding_model = registry.get_embedding_model()

    assert fast.provider_name == "cloudflare"
    assert fast.model_name == "@cf/meta/llama-4-scout-17b-16e-instruct"
    assert isinstance(fast.model, CloudflareWorkersAIChatModel)
    assert reasoning.provider_name == "cloudflare"
    assert reasoning.model_name == "@cf/meta/llama-4-scout-17b-16e-instruct"
    assert isinstance(default.model, OllamaChatModel)
    assert provider_name == "ollama"
    assert embedding_model_name == "nomic-embed-text"
    assert isinstance(embedding_model, OllamaEmbeddingModel)
