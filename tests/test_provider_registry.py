from __future__ import annotations

import pytest

from app.core.config import Settings
from app.llm.providers import NvidiaChatModel, OllamaEmbeddingModel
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
