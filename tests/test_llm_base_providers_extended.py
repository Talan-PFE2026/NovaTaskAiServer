from __future__ import annotations

import json

import httpx
import pytest
from pydantic import BaseModel

from app.core.config import Settings
from app.core.exceptions import ServiceError
from app.llm.base import (
    ChatGenerationOptions,
    ChatModel,
    EmbeddingOptions,
    PromptMessage,
    ProviderCapabilities,
    _extract_json,
    _sanitize_schema_artifacts,
    _strip_thinking_tags,
)
from app.llm.providers import (
    NvidiaChatModel,
    OllamaChatModel,
    OllamaEmbeddingModel,
    _extract_chat_content,
    _extract_ollama_chat_content,
    _request_headers,
    _strip_thinking_tags as provider_strip_thinking_tags,
)


class _StructuredSchema(BaseModel):
    title: str
    points: int


class _DummyChatModel(ChatModel):
    provider = "ollama"
    capabilities = ProviderCapabilities(
        supports_chat=True,
        supports_structured_output=True,
        supports_embeddings=False,
        supports_vision=False,
    )

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[list[PromptMessage]] = []

    def generate_text(self, messages: list[PromptMessage], options: ChatGenerationOptions) -> str:
        self.calls.append(list(messages))
        return self._responses.pop(0)


class _DummyRepairModel(_DummyChatModel):
    provider = "nvidia"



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


def test_base_helpers_extract_and_sanitize_json_shapes() -> None:
    raw = """
    <think>hidden chain</think>
    ```json
    {
      "$schema": "http://json-schema.org",
      "title": "Plan",
      "items": [{"name": "A"}, {"$ref": "#/x"}, 1]
    }
    ```
    """

    assert _strip_thinking_tags("<think>step</think>result") == "result"
    assert _extract_json(raw).startswith("{")
    assert _sanitize_schema_artifacts(
        {
            "$defs": {"x": {}},
            "title": "Plan",
            "items": [{"name": "A"}, {"$ref": "#/x"}, 1],
        }
    ) == {"title": "Plan", "items": [{"name": "A"}, 1]}


def test_generate_structured_returns_schema_without_repair() -> None:
    model = _DummyChatModel([
        '{"title":"Sprint backlog","points":8}'
    ])

    result = model.generate_structured(
        [PromptMessage(role="user", content="Summarize the sprint")],
        _StructuredSchema,
        ChatGenerationOptions(model="qwen3:8b"),
    )

    assert result == _StructuredSchema(title="Sprint backlog", points=8)
    assert len(model.calls) == 1
    assert "Return only JSON that matches this schema exactly" in model.calls[0][-1].content


def test_generate_structured_repairs_invalid_first_response() -> None:
    model = _DummyChatModel([
        "not-json",
        '{"title":"Recovered","points":5}',
    ])

    result = model.generate_structured(
        [PromptMessage(role="user", content="Give an estimate")],
        _StructuredSchema,
        ChatGenerationOptions(model="qwen3:8b"),
    )

    assert result == _StructuredSchema(title="Recovered", points=5)
    assert len(model.calls) == 2
    assert "Repair the following model output into valid JSON" in model.calls[1][-1].content


def test_generate_structured_raises_after_failed_repair_model() -> None:
    model = _DummyChatModel(["no-json"])
    repair = _DummyRepairModel(['{"title":"x","points":"bad"}'])

    with pytest.raises(ServiceError) as exc_info:
        model.generate_structured(
            [PromptMessage(role="user", content="Give an estimate")],
            _StructuredSchema,
            ChatGenerationOptions(model="qwen3:8b"),
            repair_model=repair,
        )

    error = exc_info.value
    assert error.error == "provider_schema_mismatch"
    assert error.service == "nvidia"
    assert "after repair" in error.detail


def test_provider_helper_functions_cover_parsing_variants() -> None:
    assert _request_headers(None) == {}
    assert _request_headers("req-1") == {"X-Request-Id": "req-1"}

    payload = {"choices": [{"message": {"content": ["one", {"text": "two"}]}}]}
    assert _extract_chat_content(payload) == "one\ntwo"

    reasoning_payload = {"choices": [{"message": {"content": None, "reasoning_content": "<think>x</think>final"}}]}
    assert _extract_chat_content(reasoning_payload) == "final"

    with pytest.raises(ValueError, match="any chat choices"):
        _extract_chat_content({})

    assert _extract_ollama_chat_content({"message": {"content": "<think>h</think>done"}}) == "done"
    with pytest.raises(ValueError, match="message object"):
        _extract_ollama_chat_content({"message": "bad"})

    assert provider_strip_thinking_tags("<think>a</think>") == "<think>a</think>"
    assert provider_strip_thinking_tags("ok <think>a</think> done") == "ok  done"


def test_ollama_chat_generate_text_success_and_payload() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["headers"] = dict(request.headers)
        captured["payload"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"choices": [{"message": {"content": "chat ok"}}]})

    model = OllamaChatModel(_settings())
    model._client = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(handler))

    text = model.generate_text(
        [PromptMessage(role="user", content="hello")],
        ChatGenerationOptions(model="qwen3:8b", temperature=0.1, max_tokens=64, request_id="r-1"),
    )

    assert text == "chat ok"
    assert captured["path"] == "/v1/chat/completions"
    assert captured["headers"]["x-request-id"] == "r-1"
    assert captured["payload"] == {
        "model": "qwen3:8b",
        "messages": [{"role": "user", "content": "hello"}],
        "temperature": 0.1,
        "max_tokens": 64,
        "reasoning_effort": "none",
    }
    model._client.close()


def test_ollama_chat_generate_text_error_paths() -> None:
    def handler_500(_: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="upstream")

    model = OllamaChatModel(_settings())
    model._client = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(handler_500))

    with pytest.raises(ServiceError) as exc_info:
        model.generate_text([PromptMessage(role="user", content="hello")], ChatGenerationOptions(model="qwen3:8b"))
    assert exc_info.value.error == "provider_http_error"

    def handler_bad_json(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not-json")

    model._client.close()
    model._client = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(handler_bad_json))

    with pytest.raises(ServiceError) as exc_info:
        model.generate_text([PromptMessage(role="user", content="hello")], ChatGenerationOptions(model="qwen3:8b"))
    assert exc_info.value.error == "provider_invalid_response"

    def handler_bad_payload(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": []})

    model._client.close()
    model._client = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(handler_bad_payload))

    with pytest.raises(ServiceError) as exc_info:
        model.generate_text([PromptMessage(role="user", content="hello")], ChatGenerationOptions(model="qwen3:8b"))
    assert exc_info.value.error == "provider_invalid_response"
    model._client.close()


def test_ollama_generate_structured_success_and_failures() -> None:
    class _PlanSchema(BaseModel):
        name: str
        points: int

    def success_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        assert request.url.path == "/api/chat"
        assert payload["format"]["type"] == "object"
        assert payload["options"]["temperature"] == 0.2
        assert payload["options"]["num_predict"] == 32
        return httpx.Response(200, json={"message": {"content": '{"name":"core","points":3}'}})

    model = OllamaChatModel(_settings())
    model._client = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(success_handler))

    result = model.generate_structured(
        [PromptMessage(role="user", content="Generate")],
        _PlanSchema,
        ChatGenerationOptions(model="qwen3:8b", max_tokens=32),
    )
    assert result == _PlanSchema(name="core", points=3)

    def empty_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {}, "done_reason": "length"})

    model._client.close()
    model._client = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(empty_handler))
    with pytest.raises(ServiceError) as exc_info:
        model.generate_structured(
            [PromptMessage(role="user", content="Generate")],
            _PlanSchema,
            ChatGenerationOptions(model="qwen3:8b"),
        )
    assert exc_info.value.error == "provider_empty_response"

    def invalid_json_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": "not-json"}})

    model._client.close()
    model._client = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(invalid_json_handler))
    with pytest.raises(ServiceError) as exc_info:
        model.generate_structured(
            [PromptMessage(role="user", content="Generate")],
            _PlanSchema,
            ChatGenerationOptions(model="qwen3:8b"),
        )
    assert exc_info.value.error == "provider_schema_mismatch"

    def invalid_schema_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": '{"name":"core","points":"bad"}'}})

    model._client.close()
    model._client = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(invalid_schema_handler))
    with pytest.raises(ServiceError) as exc_info:
        model.generate_structured(
            [PromptMessage(role="user", content="Generate")],
            _PlanSchema,
            ChatGenerationOptions(model="qwen3:8b"),
        )
    assert exc_info.value.error == "provider_schema_mismatch"
    model._client.close()


def test_ollama_embedding_model_success_and_errors() -> None:
    captured: dict[str, object] = {}

    def success_handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["payload"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2], [0.3, 0.4]]})

    model = OllamaEmbeddingModel(_settings())
    model._client = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(success_handler))

    model_options = EmbeddingOptions(model="nomic", request_id="r")
    vectors = model.embed_texts(["a", "b"], options=model_options)
    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert captured["path"] == "/api/embed"
    assert captured["payload"] == {"model": "nomic", "input": ["a", "b"]}

    def data_fallback_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"embedding": [1.0, 2.0]}]})

    model._client.close()
    model._client = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(data_fallback_handler))
    assert model.embed_texts(["a"], options=model_options) == [[1.0, 2.0]]

    def status_error_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate")

    model._client.close()
    model._client = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(status_error_handler))
    with pytest.raises(ServiceError) as exc_info:
        model.embed_texts(["a"], options=model_options)
    assert exc_info.value.error == "provider_rate_limited"

    def bad_json_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not-json")

    model._client.close()
    model._client = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(bad_json_handler))
    with pytest.raises(ServiceError) as exc_info:
        model.embed_texts(["a"], options=model_options)
    assert exc_info.value.error == "provider_invalid_response"

    def bad_payload_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{}]})

    model._client.close()
    model._client = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(bad_payload_handler))
    with pytest.raises(ServiceError) as exc_info:
        model.embed_texts(["a"], options=model_options)
    assert exc_info.value.error == "provider_invalid_response"
    model._client.close()


def test_nvidia_timeout_and_request_id_header_branches() -> None:
    captured: dict[str, object] = {}

    def success_handler(request: httpx.Request) -> httpx.Response:
        captured["headers"] = dict(request.headers)
        captured["payload"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    model = NvidiaChatModel(_settings())
    model._client = httpx.Client(base_url="https://integrate.api.nvidia.com/v1", transport=httpx.MockTransport(success_handler))

    text = model.generate_text(
        [PromptMessage(role="user", content="hello")],
        ChatGenerationOptions(model="deepseek-ai/deepseek-v3.1-terminus", request_id="req-99"),
    )

    assert text == "ok"
    assert captured["headers"]["x-request-id"] == "req-99"
    assert "max_tokens" not in captured["payload"]
    model._client.close()
