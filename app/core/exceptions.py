from __future__ import annotations

from dataclasses import dataclass, field
import re

import httpx

from app.core.metrics import record_provider_error


@dataclass(slots=True)
class ServiceError(Exception):
    status_code: int
    error: str
    detail: str
    retryable: bool = False
    service: str | None = None
    upstream_status: int | None = None
    extra: dict[str, object] = field(default_factory=dict)


def provider_request_error(
    exc: Exception,
    *,
    provider_name: str,
    base_url: str,
    timeout_seconds: float,
    model_name: str | None = None,
) -> ServiceError:
    error = _classify_provider_request_error(
        exc,
        provider_name=provider_name,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
        model_name=model_name,
    )
    # Central choke point for every provider call failure — including NVIDIA 429s
    # (provider_rate_limited), the key signal under the 40 RPM cap.
    record_provider_error(provider_name, error.error)
    return error


def _classify_provider_request_error(
    exc: Exception,
    *,
    provider_name: str,
    base_url: str,
    timeout_seconds: float,
    model_name: str | None = None,
) -> ServiceError:
    provider_label = provider_name.capitalize()
    model_suffix = f" model '{model_name}'" if model_name else ""

    if isinstance(exc, httpx.ConnectError):
        return ServiceError(
            status_code=503,
            error="provider_unreachable",
            detail=(
                f"Could not connect to {provider_label} at {base_url}{model_suffix}. "
                f"Make sure the provider is running and reachable from the AI service."
            ),
            retryable=True,
            service=provider_name,
        )
    if isinstance(exc, httpx.TimeoutException):
        return ServiceError(
            status_code=504,
            error="provider_timeout",
            detail=(
                f"{provider_label} timed out after {timeout_seconds} seconds{model_suffix}. "
                "Try again after the provider is healthy."
            ),
            retryable=True,
            service=provider_name,
        )
    if isinstance(exc, httpx.HTTPStatusError):
        response = exc.response
        status_code = 502
        error = "provider_http_error"
        retryable = response.status_code >= 500
        is_model_not_found = (
            response.status_code == 404
            and model_name is not None
            and _looks_like_model_not_found_response(response)
        )
        if response.status_code in {401, 403}:
            error = "provider_auth_error"
            retryable = False
        elif response.status_code == 429:
            error = "provider_rate_limited"
            retryable = True
        elif response.status_code == 400:
            error = "provider_bad_request"
            retryable = False
        elif is_model_not_found:
            status_code = 503
            error = "provider_model_not_found"
            retryable = False
        detail = (
            f"{provider_label} returned HTTP {response.status_code}{model_suffix}. "
            f"{_response_excerpt(response)}"
        )
        if is_model_not_found and model_name:
            if provider_name == "ollama":
                detail += f" Pull the model first, for example: `ollama pull {model_name}`."
        elif response.status_code == 404 and provider_name == "ollama":
            detail += " The configured Ollama endpoint may be unavailable for this request."
        if response.status_code in {401, 403} and provider_name == "nvidia":
            detail += " Check that NVIDIA_API_KEY is set correctly."
        if response.status_code == 429 and provider_name == "nvidia":
            detail += " NVIDIA rate-limited the request; retry after the quota window resets."
        if response.status_code in {401, 403} and provider_name == "groq":
            detail += " Check that GROQ_API_KEY is set correctly."
        if response.status_code == 429 and provider_name == "groq":
            detail += " Groq rate-limited the request; retry after the quota window resets."
        if response.status_code in {401, 403} and provider_name == "cloudflare":
            detail += " Check that CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN are set correctly."
        if response.status_code == 429 and provider_name == "cloudflare":
            detail += " Cloudflare Workers AI rate-limited the request; retry after the quota window resets."
        return ServiceError(
            status_code=status_code,
            error=error,
            detail=detail,
            retryable=retryable,
            service=provider_name,
            upstream_status=response.status_code,
        )
    if isinstance(exc, httpx.RequestError):
        return ServiceError(
            status_code=502,
            error="provider_request_error",
            detail=f"{provider_label} request failed: {exc}",
            retryable=True,
            service=provider_name,
        )

    return ServiceError(
        status_code=500,
        error="provider_error",
        detail=f"Unexpected {provider_label} error: {exc}",
        service=provider_name,
    )


def provider_response_error(
    exc: Exception,
    *,
    provider_name: str,
    model_name: str | None = None,
    context: str = "response payload",
) -> ServiceError:
    provider_label = provider_name.capitalize()
    model_suffix = f" for model '{model_name}'" if model_name else ""
    record_provider_error(provider_name, "provider_invalid_response")
    return ServiceError(
        status_code=502,
        error="provider_invalid_response",
        detail=(
            f"{provider_label} returned an invalid {context}{model_suffix}: {exc}. "
            "Check provider health and model compatibility."
        ),
        retryable=True,
        service=provider_name,
    )


def runtime_initialization_error(
    exc: Exception,
    *,
    ollama_base_url: str | None = None,
    timeout_seconds: float = 0,
) -> ServiceError:
    if isinstance(exc, ServiceError):
        return exc

    if isinstance(exc, (httpx.ConnectError, httpx.TimeoutException, httpx.HTTPStatusError, httpx.RequestError)):
        return provider_request_error(
            exc,
            provider_name="ollama",
            base_url=ollama_base_url or "configured OLLAMA_BASE_URL",
            timeout_seconds=timeout_seconds,
        )

    message = str(exc)
    if "Ollama startup validation failed" in message:
        return ServiceError(
            status_code=503,
            error="provider_model_not_found",
            detail=f"{message} Pull the missing model in Ollama and retry startup.",
            retryable=False,
            service="ollama",
        )

    return ServiceError(
        status_code=503,
        error="runtime_unavailable",
        detail=f"AI service runtime initialization failed: {message}",
        retryable=True,
        service="runtime",
    )


def internal_service_request_error(
    exc: Exception,
    *,
    service_name: str,
    base_url: str,
    timeout_seconds: float,
    operation: str,
) -> ServiceError:
    if isinstance(exc, httpx.ConnectError):
        return ServiceError(
            status_code=503,
            error="internal_service_unreachable",
            detail=(
                f"Could not reach {service_name} at {base_url} while {operation}. "
                "Make sure the backend is running and reachable from the AI service."
            ),
            retryable=True,
            service=service_name,
        )
    if isinstance(exc, httpx.TimeoutException):
        return ServiceError(
            status_code=504,
            error="internal_service_timeout",
            detail=(
                f"{service_name} timed out after {timeout_seconds} seconds while {operation}."
            ),
            retryable=True,
            service=service_name,
        )
    if isinstance(exc, httpx.HTTPStatusError):
        response = exc.response
        return ServiceError(
            status_code=502,
            error="internal_service_http_error",
            detail=(
                f"{service_name} returned HTTP {response.status_code} while {operation}. "
                f"{_response_excerpt(response)}"
            ),
            retryable=response.status_code >= 500,
            service=service_name,
            upstream_status=response.status_code,
        )
    if isinstance(exc, httpx.RequestError):
        return ServiceError(
            status_code=502,
            error="internal_service_request_error",
            detail=f"{service_name} request failed while {operation}: {exc}",
            retryable=True,
            service=service_name,
        )

    return ServiceError(
        status_code=500,
        error="internal_service_error",
        detail=f"Unexpected {service_name} error while {operation}: {exc}",
        service=service_name,
    )


def _response_excerpt(response: httpx.Response) -> str:
    try:
        text = response.text.strip()
    except httpx.ResponseNotRead:
        try:
            response.read()
            text = response.text.strip()
        except Exception:
            return "The upstream service returned an unreadable response body."
    if not text:
        return "The upstream service did not include a response body."
    normalized = " ".join(text.split())
    if len(normalized) > 300:
        normalized = normalized[:297] + "..."
    return f"Response body: {normalized}"


def _looks_like_model_not_found_response(response: httpx.Response) -> bool:
    try:
        text = response.text.lower()
    except Exception:
        return False
    if not text:
        return False
    return bool(re.search(r"\bmodel\b.*\bnot found\b|\bnot found\b.*\bmodel\b", text))
