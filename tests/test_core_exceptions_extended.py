from __future__ import annotations

import httpx
import pytest

from app.core.exceptions import (
    ServiceError,
    _looks_like_model_not_found_response,
    _response_excerpt,
    internal_service_request_error,
    provider_request_error,
    provider_response_error,
    runtime_initialization_error,
)


def _request(url: str = "http://provider.local/test") -> httpx.Request:
    return httpx.Request("GET", url)


def _http_error(status_code: int, body: str = "upstream failure") -> httpx.HTTPStatusError:
    request = _request()
    response = httpx.Response(status_code, request=request, text=body)
    return httpx.HTTPStatusError("request failed", request=request, response=response)


@pytest.mark.parametrize(
    ("exception", "error_code", "status_code", "retryable"),
    [
        (
            httpx.ConnectError("cannot connect", request=_request()),
            "provider_unreachable",
            503,
            True,
        ),
        (
            httpx.ReadTimeout("request timed out", request=_request()),
            "provider_timeout",
            504,
            True,
        ),
        (
            httpx.RequestError("generic request failure", request=_request()),
            "provider_request_error",
            502,
            True,
        ),
    ],
)
def test_provider_request_error_maps_transport_failures(
    exception: Exception,
    error_code: str,
    status_code: int,
    retryable: bool,
) -> None:
    error = provider_request_error(
        exception,
        provider_name="ollama",
        base_url="http://ollama.local",
        timeout_seconds=12.0,
        model_name="qwen3:8b",
    )

    assert error.error == error_code
    assert error.status_code == status_code
    assert error.retryable == retryable
    assert error.service == "ollama"


def test_provider_request_error_maps_http_status_variants() -> None:
    bad_request = provider_request_error(
        _http_error(400, "invalid payload"),
        provider_name="nvidia",
        base_url="https://nvidia.local",
        timeout_seconds=10.0,
        model_name="deepseek",
    )
    assert bad_request.error == "provider_bad_request"
    assert bad_request.retryable is False
    assert bad_request.upstream_status == 400

    auth_error = provider_request_error(
        _http_error(401, "unauthorized"),
        provider_name="nvidia",
        base_url="https://nvidia.local",
        timeout_seconds=10.0,
        model_name="deepseek",
    )
    assert auth_error.error == "provider_auth_error"
    assert "NVIDIA_API_KEY" in auth_error.detail

    rate_limited = provider_request_error(
        _http_error(429, "too many requests"),
        provider_name="nvidia",
        base_url="https://nvidia.local",
        timeout_seconds=10.0,
        model_name="deepseek",
    )
    assert rate_limited.error == "provider_rate_limited"
    assert rate_limited.retryable is True
    assert "rate-limited" in rate_limited.detail

    server_error = provider_request_error(
        _http_error(503, "provider down"),
        provider_name="ollama",
        base_url="http://ollama.local",
        timeout_seconds=10.0,
        model_name="qwen3:8b",
    )
    assert server_error.error == "provider_http_error"
    assert server_error.retryable is True


def test_provider_request_error_maps_model_not_found_for_ollama() -> None:
    model_not_found = provider_request_error(
        _http_error(404, "model qwen3:8b not found"),
        provider_name="ollama",
        base_url="http://ollama.local",
        timeout_seconds=10.0,
        model_name="qwen3:8b",
    )

    assert model_not_found.status_code == 503
    assert model_not_found.error == "provider_model_not_found"
    assert model_not_found.retryable is False
    assert "ollama pull qwen3:8b" in model_not_found.detail

    generic_404 = provider_request_error(
        _http_error(404, "endpoint missing"),
        provider_name="ollama",
        base_url="http://ollama.local",
        timeout_seconds=10.0,
        model_name=None,
    )
    assert generic_404.error == "provider_http_error"
    assert "Ollama endpoint" in generic_404.detail


def test_provider_request_error_maps_unknown_exception() -> None:
    error = provider_request_error(
        RuntimeError("unexpected"),
        provider_name="ollama",
        base_url="http://ollama.local",
        timeout_seconds=10.0,
    )

    assert error.status_code == 500
    assert error.error == "provider_error"


def test_provider_response_error_uses_provider_context() -> None:
    error = provider_response_error(
        ValueError("invalid json"),
        provider_name="nvidia",
        model_name="deepseek",
        context="chat payload",
    )

    assert error.status_code == 502
    assert error.error == "provider_invalid_response"
    assert "chat payload" in error.detail
    assert error.retryable is True


def test_runtime_initialization_error_passthrough_for_service_error() -> None:
    original = ServiceError(status_code=500, error="x", detail="y")

    wrapped = runtime_initialization_error(original)

    assert wrapped is original


def test_runtime_initialization_error_maps_http_and_startup_validation() -> None:
    mapped = runtime_initialization_error(
        httpx.ConnectError("cannot connect", request=_request()),
        ollama_base_url="http://ollama.local",
        timeout_seconds=7.0,
    )
    assert mapped.error == "provider_unreachable"

    startup_validation = runtime_initialization_error(
        RuntimeError("Ollama startup validation failed: qwen3 missing"),
    )
    assert startup_validation.error == "provider_model_not_found"
    assert "Pull the missing model" in startup_validation.detail

    unknown = runtime_initialization_error(RuntimeError("broken init"))
    assert unknown.error == "runtime_unavailable"
    assert unknown.retryable is True


@pytest.mark.parametrize(
    ("exception", "error_code", "status_code"),
    [
        (
            httpx.ConnectError("cannot connect", request=_request("http://internal.local")),
            "internal_service_unreachable",
            503,
        ),
        (
            httpx.ReadTimeout("timed out", request=_request("http://internal.local")),
            "internal_service_timeout",
            504,
        ),
        (
            httpx.RequestError("request failed", request=_request("http://internal.local")),
            "internal_service_request_error",
            502,
        ),
    ],
)
def test_internal_service_request_error_maps_transport_errors(
    exception: Exception,
    error_code: str,
    status_code: int,
) -> None:
    error = internal_service_request_error(
        exception,
        service_name="NovaTask backend",
        base_url="http://internal.local",
        timeout_seconds=5.0,
        operation="loading context",
    )

    assert error.error == error_code
    assert error.status_code == status_code
    assert error.service == "NovaTask backend"


def test_internal_service_request_error_maps_http_and_unexpected() -> None:
    http_error = internal_service_request_error(
        _http_error(502, "bad gateway"),
        service_name="NovaTask backend",
        base_url="http://internal.local",
        timeout_seconds=5.0,
        operation="loading context",
    )
    assert http_error.error == "internal_service_http_error"
    assert http_error.retryable is True
    assert http_error.upstream_status == 502

    unknown = internal_service_request_error(
        RuntimeError("unexpected"),
        service_name="NovaTask backend",
        base_url="http://internal.local",
        timeout_seconds=5.0,
        operation="loading context",
    )
    assert unknown.error == "internal_service_error"
    assert unknown.status_code == 500


def test_response_excerpt_and_model_not_found_helpers() -> None:
    request = _request("http://provider.local")

    empty_excerpt = _response_excerpt(httpx.Response(500, request=request, text=""))
    assert "did not include a response body" in empty_excerpt

    long_text = "x" * 400
    truncated = _response_excerpt(httpx.Response(500, request=request, text=long_text))
    assert truncated.startswith("Response body: ")
    assert truncated.endswith("...")

    readable = _response_excerpt(httpx.Response(500, request=request, text="model qwen3 not found"))
    assert "model qwen3 not found" in readable

    assert _looks_like_model_not_found_response(
        httpx.Response(404, request=request, text="Model qwen3 not found"),
    ) is True
    assert _looks_like_model_not_found_response(
        httpx.Response(404, request=request, text="endpoint missing"),
    ) is False
