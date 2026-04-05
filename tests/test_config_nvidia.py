from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def _set_common_env(monkeypatch: pytest.MonkeyPatch) -> None:
    env = {
        "NOVATASK_INTERNAL_BASE_URL": "http://localhost:8080",
        "NOVATASK_INTERNAL_API_KEY": "change-me",
        "NOVATASK_INTERNAL_SERVICE_NAME": "novatask-ai-service",
        "NOVATASK_INBOUND_SERVICE_NAME": "novatask-backend",
        "NOVATASK_INBOUND_API_KEY": "change-me",
        "CHAT_MODEL_FAST": "qwen3:8b",
        "CHAT_MODEL_REASONING": "qwen3:8b",
        "EMBEDDING_MODEL": "nomic-embed-text",
        "EMBEDDING_PROVIDER": "ollama",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)


def test_settings_allow_default_ollama_without_nvidia_key(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_common_env(monkeypatch)
    monkeypatch.setenv("CHAT_PROVIDER_DEFAULT", "ollama")

    settings = Settings(_env_file=None)

    assert settings.chat_provider_default == "ollama"
    assert settings.embedding_provider == "ollama"
    assert settings.nvidia_api_key is None


def test_settings_require_nvidia_api_key_for_nvidia_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_common_env(monkeypatch)
    monkeypatch.setenv("CHAT_PROVIDER_DEFAULT", "nvidia")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_accept_nvidia_chat_with_ollama_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_common_env(monkeypatch)
    monkeypatch.setenv("CHAT_PROVIDER_DEFAULT", "nvidia")
    monkeypatch.setenv("CHAT_MODEL_FAST", "deepseek-ai/deepseek-v3.1-terminus")
    monkeypatch.setenv("CHAT_MODEL_REASONING", "deepseek-ai/deepseek-v3.1-terminus")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")

    settings = Settings(_env_file=None)

    assert settings.chat_provider_default == "nvidia"
    assert settings.chat_model_fast == "deepseek-ai/deepseek-v3.1-terminus"
    assert settings.embedding_provider == "ollama"
    assert settings.embedding_model == "nomic-embed-text"
