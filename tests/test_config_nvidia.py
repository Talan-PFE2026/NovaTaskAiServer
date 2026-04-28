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
    for key in (
        "FEATURE_CHAT_PROVIDERS_JSON",
        "GROQ_API_KEY",
        "CLOUDFLARE_ACCOUNT_ID",
        "CLOUDFLARE_API_TOKEN",
    ):
        monkeypatch.delenv(key, raising=False)


def test_settings_allow_default_ollama_without_nvidia_key(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_common_env(monkeypatch)
    monkeypatch.setenv("CHAT_PROVIDER_DEFAULT", "ollama")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)

    settings = Settings(_env_file=None)

    assert settings.chat_provider_default == "ollama"
    assert settings.embedding_provider == "ollama"
    assert settings.nvidia_api_key is None
    assert settings.groq_api_key is None
    assert settings.cloudflare_account_id is None
    assert settings.cloudflare_api_token is None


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


def test_settings_require_groq_api_key_for_groq_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_common_env(monkeypatch)
    monkeypatch.setenv("CHAT_PROVIDER_DEFAULT", "groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_require_cloudflare_credentials_for_cloudflare_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_common_env(monkeypatch)
    monkeypatch.setenv("CHAT_PROVIDER_DEFAULT", "cloudflare")
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_accept_cloudflare_chat_with_ollama_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_common_env(monkeypatch)
    monkeypatch.setenv("CHAT_PROVIDER_DEFAULT", "cloudflare")
    monkeypatch.setenv("CHAT_MODEL_FAST", "@cf/meta/llama-4-scout-17b-16e-instruct")
    monkeypatch.setenv("CHAT_MODEL_REASONING", "@cf/meta/llama-4-scout-17b-16e-instruct")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "account-123")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "test-token")

    settings = Settings(_env_file=None)

    assert settings.chat_provider_default == "cloudflare"
    assert settings.chat_model_fast == "@cf/meta/llama-4-scout-17b-16e-instruct"
    assert settings.embedding_provider == "ollama"
    assert settings.embedding_model == "nomic-embed-text"


def test_settings_accept_groq_feature_override(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_common_env(monkeypatch)
    monkeypatch.setenv("CHAT_PROVIDER_DEFAULT", "ollama")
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

    assert settings.chat_provider_default == "ollama"
    assert settings.feature_chat_provider_overrides["chat-respond"] == {
        "provider": "groq",
        "fast_model": "llama-3.1-8b-instant",
        "reasoning_model": "llama-3.3-70b-versatile",
    }


def test_settings_require_groq_api_key_for_groq_feature_override(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_common_env(monkeypatch)
    monkeypatch.setenv("CHAT_PROVIDER_DEFAULT", "ollama")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv(
        "FEATURE_CHAT_PROVIDERS_JSON",
        '{"chat-respond":{"provider":"groq","fast_model":"llama-3.1-8b-instant"}}',
    )

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_accept_cloudflare_feature_override(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_common_env(monkeypatch)
    monkeypatch.setenv("CHAT_PROVIDER_DEFAULT", "ollama")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "account-123")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "test-token")
    monkeypatch.setenv(
        "FEATURE_CHAT_PROVIDERS_JSON",
        (
            '{"chat-respond":{"provider":"cloudflare",'
            '"fast_model":"@cf/meta/llama-4-scout-17b-16e-instruct",'
            '"reasoning_model":"@cf/meta/llama-4-scout-17b-16e-instruct"}}'
        ),
    )

    settings = Settings(_env_file=None)

    assert settings.chat_provider_default == "ollama"
    assert settings.feature_chat_provider_overrides["chat-respond"] == {
        "provider": "cloudflare",
        "fast_model": "@cf/meta/llama-4-scout-17b-16e-instruct",
        "reasoning_model": "@cf/meta/llama-4-scout-17b-16e-instruct",
    }


def test_settings_require_cloudflare_credentials_for_cloudflare_feature_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_common_env(monkeypatch)
    monkeypatch.setenv("CHAT_PROVIDER_DEFAULT", "ollama")
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    monkeypatch.setenv(
        "FEATURE_CHAT_PROVIDERS_JSON",
        '{"chat-respond":{"provider":"cloudflare","fast_model":"@cf/meta/llama-4-scout-17b-16e-instruct"}}',
    )

    with pytest.raises(ValidationError):
        Settings(_env_file=None)
