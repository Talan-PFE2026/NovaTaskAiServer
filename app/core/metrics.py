from __future__ import annotations

import logging

from prometheus_client import Counter

logger = logging.getLogger(__name__)

# AI-specific signal. With the single-user NVIDIA setup capped at 40 RPM,
# rate-limit visibility is the most useful provider metric, so every model/LLM
# call failure is counted here by provider and reason. `reason` is the
# ServiceError.error code (e.g. provider_rate_limited for HTTP 429,
# provider_timeout, provider_unreachable, provider_auth_error). Exposed to
# Prometheus as `ai_provider_errors_total`.
PROVIDER_ERRORS = Counter(
    "ai_provider_errors",
    "LLM / model provider call failures by provider and failure reason.",
    ["provider", "reason"],
)


def record_provider_error(provider: str, reason: str) -> None:
    """Increment the provider error counter. Never raises — telemetry must not
    interfere with request handling or error propagation."""
    try:
        PROVIDER_ERRORS.labels(provider=provider or "unknown", reason=reason or "unknown").inc()
    except Exception:  # pragma: no cover - defensive
        logger.debug("Failed to record provider error metric", exc_info=True)


def start_metrics_server(port: int = 8002) -> None:
    """Expose a Prometheus scrape endpoint for processes without an HTTP server
    (the Kafka events runner). The FastAPI app exposes /metrics directly instead."""
    try:
        from prometheus_client import start_http_server

        start_http_server(port)
        logger.info("Prometheus metrics server listening on :%d/metrics", port)
    except Exception:  # pragma: no cover - defensive
        logger.warning("Could not start Prometheus metrics server on :%d", port, exc_info=True)
