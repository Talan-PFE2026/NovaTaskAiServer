from __future__ import annotations

import json

import httpx
import pytest
from pydantic import BaseModel

from app.core.config import Settings
from app.core.exceptions import ServiceError
from app.llm.base import ChatGenerationOptions, PromptMessage
from app.llm.providers import CloudflareWorkersAIChatModel


class _SimpleDraft(BaseModel):
    title: str


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        NOVATASK_INTERNAL_BASE_URL="http://localhost:8080",
        NOVATASK_INTERNAL_API_KEY="change-me",
        NOVATASK_INTERNAL_SERVICE_NAME="novatask-ai-service",
        NOVATASK_INBOUND_SERVICE_NAME="novatask-backend",
        NOVATASK_INBOUND_API_KEY="change-me",
        CHAT_PROVIDER_DEFAULT="cloudflare",
        CHAT_MODEL_FAST="@cf/meta/llama-4-scout-17b-16e-instruct",
        CHAT_MODEL_REASONING="@cf/meta/llama-4-scout-17b-16e-instruct",
        EMBEDDING_PROVIDER="ollama",
        EMBEDDING_MODEL="nomic-embed-text",
        CLOUDFLARE_ACCOUNT_ID="account-123",
        CLOUDFLARE_API_TOKEN="test-token",
    )


def test_cloudflare_chat_request_shape_and_response_parsing() -> None:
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
        base_url="https://api.cloudflare.com/client/v4/accounts/account-123/ai/v1",
        transport=httpx.MockTransport(handler),
    )
    model = CloudflareWorkersAIChatModel(_settings())
    model._client = client

    text = model.generate_text(
        [PromptMessage(role="user", content="Draft a sprint")],
        ChatGenerationOptions(
            model="@cf/meta/llama-4-scout-17b-16e-instruct",
            temperature=0.1,
            max_tokens=256,
            request_id="req-123",
        ),
    )

    assert text == "Structured response body"
    assert captured["url"] == (
        "https://api.cloudflare.com/client/v4/accounts/account-123/ai/v1/chat/completions"
    )
    assert captured["authorization"] == "Bearer test-token"
    assert captured["request_id"] == "req-123"
    assert captured["payload"] == {
        "model": "@cf/meta/llama-4-scout-17b-16e-instruct",
        "messages": [{"role": "user", "content": "Draft a sprint"}],
        "stream": False,
        "temperature": 0.1,
        "max_tokens": 256,
    }
    client.close()


def test_cloudflare_structured_generation_uses_schema_prompt_without_json_object_mode() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        captured["payload"] = payload
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps({"title": "Mobile login fix"}),
                        }
                    }
                ]
            },
        )

    client = httpx.Client(
        base_url="https://api.cloudflare.com/client/v4/accounts/account-123/ai/v1",
        transport=httpx.MockTransport(handler),
    )
    model = CloudflareWorkersAIChatModel(_settings())
    model._client = client

    draft = model.generate_structured(
        [PromptMessage(role="user", content="Return JSON for the issue")],
        _SimpleDraft,
        ChatGenerationOptions(model="@cf/meta/llama-4-scout-17b-16e-instruct", temperature=0.0),
    )

    payload = captured["payload"]
    assert draft == _SimpleDraft(title="Mobile login fix")
    assert "response_format" not in payload
    assert payload["model"] == "@cf/meta/llama-4-scout-17b-16e-instruct"
    assert payload["messages"][-1]["content"].startswith("Return only a JSON object")
    client.close()


def test_cloudflare_parses_nested_message_content_text() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": {
                                "type": "text",
                                "text": "Nested Cloudflare body",
                            },
                        }
                    }
                ]
            },
        )

    client = httpx.Client(
        base_url="https://api.cloudflare.com/client/v4/accounts/account-123/ai/v1",
        transport=httpx.MockTransport(handler),
    )
    model = CloudflareWorkersAIChatModel(_settings())
    model._client = client

    text = model.generate_text(
        [PromptMessage(role="user", content="Draft a sprint")],
        ChatGenerationOptions(model="@cf/meta/llama-4-scout-17b-16e-instruct"),
    )

    assert text == "Nested Cloudflare body"
    client.close()


def test_cloudflare_parses_message_content_json_object() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": {
                                "status": "ok",
                                "count": 1,
                            },
                        }
                    }
                ]
            },
        )

    client = httpx.Client(
        base_url="https://api.cloudflare.com/client/v4/accounts/account-123/ai/v1",
        transport=httpx.MockTransport(handler),
    )
    model = CloudflareWorkersAIChatModel(_settings())
    model._client = client

    text = model.generate_text(
        [PromptMessage(role="user", content="Draft a sprint")],
        ChatGenerationOptions(model="@cf/meta/llama-4-scout-17b-16e-instruct"),
    )

    assert json.loads(text) == {"status": "ok", "count": 1}
    client.close()


def test_cloudflare_parses_native_workers_ai_result_response() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "success": True,
                "result": {
                    "response": "Native Workers AI body",
                },
            },
        )

    client = httpx.Client(
        base_url="https://api.cloudflare.com/client/v4/accounts/account-123/ai/v1",
        transport=httpx.MockTransport(handler),
    )
    model = CloudflareWorkersAIChatModel(_settings())
    model._client = client

    text = model.generate_text(
        [PromptMessage(role="user", content="Draft a sprint")],
        ChatGenerationOptions(model="@cf/meta/llama-4-scout-17b-16e-instruct"),
    )

    assert text == "Native Workers AI body"
    client.close()


def test_cloudflare_parses_refusal_slot_as_text() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "refusal": "Cloudflare refusal body",
                        }
                    }
                ]
            },
        )

    client = httpx.Client(
        base_url="https://api.cloudflare.com/client/v4/accounts/account-123/ai/v1",
        transport=httpx.MockTransport(handler),
    )
    model = CloudflareWorkersAIChatModel(_settings())
    model._client = client

    text = model.generate_text(
        [PromptMessage(role="user", content="Draft a sprint")],
        ChatGenerationOptions(model="@cf/meta/llama-4-scout-17b-16e-instruct"),
    )

    assert text == "Cloudflare refusal body"
    client.close()


@pytest.mark.parametrize(
    ("status_code", "expected_error", "detail_fragment"),
    [
        (400, "provider_bad_request", "HTTP 400"),
        (401, "provider_auth_error", "CLOUDFLARE_ACCOUNT_ID"),
        (429, "provider_rate_limited", "rate-limited"),
        (500, "provider_http_error", "HTTP 500"),
    ],
)
def test_cloudflare_http_errors_are_mapped_cleanly(
    status_code: int,
    expected_error: str,
    detail_fragment: str,
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, text="upstream failure")

    client = httpx.Client(
        base_url="https://api.cloudflare.com/client/v4/accounts/account-123/ai/v1",
        transport=httpx.MockTransport(handler),
    )
    model = CloudflareWorkersAIChatModel(_settings())
    model._client = client

    with pytest.raises(ServiceError) as exc_info:
        model.generate_text(
            [PromptMessage(role="user", content="Draft a sprint")],
            ChatGenerationOptions(model="@cf/meta/llama-4-scout-17b-16e-instruct"),
        )

    error = exc_info.value
    assert error.error == expected_error
    assert detail_fragment in error.detail
    client.close()
