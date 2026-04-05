from __future__ import annotations

import json

import httpx
import pytest

from app.core.config import Settings
from app.core.exceptions import ServiceError
from app.llm.base import ChatGenerationOptions, PromptMessage
from app.llm.providers import NvidiaChatModel


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        NOVATASK_INTERNAL_BASE_URL="http://localhost:8080",
        NOVATASK_INTERNAL_API_KEY="change-me",
        NOVATASK_INTERNAL_SERVICE_NAME="novatask-ai-service",
        NOVATASK_INBOUND_SERVICE_NAME="novatask-backend",
        NOVATASK_INBOUND_API_KEY="change-me",
        CHAT_PROVIDER_DEFAULT="nvidia",
        CHAT_MODEL_FAST="deepseek-ai/deepseek-v3.1-terminus",
        CHAT_MODEL_REASONING="deepseek-ai/deepseek-v3.1-terminus",
        EMBEDDING_PROVIDER="ollama",
        EMBEDDING_MODEL="nomic-embed-text",
        NVIDIA_API_KEY="test-key",
    )


def test_nvidia_chat_request_shape_and_response_parsing() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers.get("Authorization")
        captured["request_id"] = request.headers.get("X-Request-Id")
        captured["payload"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "Structured response body",
                        }
                    }
                ]
            },
        )

    client = httpx.Client(
        base_url="https://integrate.api.nvidia.com/v1",
        transport=httpx.MockTransport(handler),
    )
    model = NvidiaChatModel(_settings())
    model._client = client

    text = model.generate_text(
        [PromptMessage(role="user", content="Draft a sprint")],
        ChatGenerationOptions(
            model="deepseek-ai/deepseek-v3.1-terminus",
            temperature=0.1,
            max_tokens=256,
            request_id="req-123",
        ),
    )

    assert text == "Structured response body"
    assert captured["url"] == "https://integrate.api.nvidia.com/v1/chat/completions"
    assert captured["authorization"] == "Bearer test-key"
    assert captured["request_id"] == "req-123"
    assert captured["payload"] == {
        "model": "deepseek-ai/deepseek-v3.1-terminus",
        "messages": [{"role": "user", "content": "Draft a sprint"}],
        "stream": False,
        "temperature": 0.1,
        "max_tokens": 256,
    }
    client.close()


@pytest.mark.parametrize(
    ("status_code", "expected_error", "detail_fragment"),
    [
        (400, "provider_bad_request", "HTTP 400"),
        (401, "provider_auth_error", "NVIDIA_API_KEY"),
        (429, "provider_rate_limited", "rate-limited"),
        (500, "provider_http_error", "HTTP 500"),
    ],
)
def test_nvidia_http_errors_are_mapped_cleanly(
    status_code: int,
    expected_error: str,
    detail_fragment: str,
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, text="upstream failure")

    client = httpx.Client(
        base_url="https://integrate.api.nvidia.com/v1",
        transport=httpx.MockTransport(handler),
    )
    model = NvidiaChatModel(_settings())
    model._client = client

    with pytest.raises(ServiceError) as exc_info:
        model.generate_text(
            [PromptMessage(role="user", content="Draft a sprint")],
            ChatGenerationOptions(model="deepseek-ai/deepseek-v3.1-terminus"),
        )

    error = exc_info.value
    assert error.error == expected_error
    assert detail_fragment in error.detail
    client.close()
