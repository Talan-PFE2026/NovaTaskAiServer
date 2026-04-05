from __future__ import annotations

from dataclasses import dataclass, field

import httpx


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
        status_code = 503 if response.status_code == 404 else 502
        error = "provider_model_not_found" if response.status_code == 404 else "provider_http_error"
        retryable = response.status_code >= 500
        if response.status_code in {401, 403}:
            error = "provider_auth_error"
            retryable = False
        elif response.status_code == 429:
            error = "provider_rate_limited"
            retryable = True
        elif response.status_code == 400:
            error = "provider_bad_request"
            retryable = False
        detail = (
            f"{provider_label} returned HTTP {response.status_code}{model_suffix}. "
            f"{_response_excerpt(response)}"
        )
        if response.status_code == 404 and model_name:
            if provider_name == "ollama":
                detail += f" Pull the model first, for example: `ollama pull {model_name}`."
        if response.status_code in {401, 403} and provider_name == "nvidia":
            detail += " Check that NVIDIA_API_KEY is set correctly."
        if response.status_code == 429 and provider_name == "nvidia":
            detail += " NVIDIA rate-limited the request; retry after the quota window resets."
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
