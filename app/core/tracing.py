from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_tracing_configured = False


def configure_tracing(service_name: str) -> None:
    """Configure OTLP trace export to Tempo and auto-instrument httpx so outgoing
    calls (backend, Ollama/NVIDIA) become child spans of the incoming request.

    Best-effort: a missing dependency, disabled SDK, or unreachable collector must
    never prevent the service from starting or handling requests. Set
    OTEL_SDK_DISABLED=true to turn tracing off; override the collector with
    OTEL_EXPORTER_OTLP_ENDPOINT (default http://localhost:4318)."""
    global _tracing_configured
    if _tracing_configured:
        return
    if os.getenv("OTEL_SDK_DISABLED", "").lower() == "true":
        logger.info("Tracing disabled via OTEL_SDK_DISABLED")
        return
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318").rstrip("/")
        traces_endpoint = os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", f"{endpoint}/v1/traces")

        provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=traces_endpoint)))
        trace.set_tracer_provider(provider)
        HTTPXClientInstrumentor().instrument()

        _tracing_configured = True
        logger.info("Tracing configured service=%s otlp=%s", service_name, traces_endpoint)
    except Exception:
        logger.warning("Tracing setup failed; continuing without traces", exc_info=True)


def instrument_fastapi(app) -> None:
    """Create a server span per request and continue any inbound W3C trace context
    (traceparent) propagated from the Spring backend. Health/metrics paths are
    excluded to keep traces focused on real work."""
    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor.instrument_app(app, excluded_urls="health,ready,metrics")
    except Exception:
        logger.warning("FastAPI tracing instrumentation failed; continuing", exc_info=True)


def instrument_confluent_kafka() -> None:
    """Trace Kafka produce/consume so domain events flowing backend -> Kafka ->
    indexing consumer stay on one trace. Best-effort bonus over the httpx spans
    the consumer already produces while indexing."""
    try:
        from opentelemetry.instrumentation.confluent_kafka import ConfluentKafkaInstrumentor

        ConfluentKafkaInstrumentor().instrument()
        logger.info("Confluent Kafka tracing instrumentation enabled")
    except Exception:
        logger.warning("Confluent Kafka tracing instrumentation failed; continuing", exc_info=True)
