from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from time import perf_counter
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text

from prometheus_fastapi_instrumentator import Instrumentator

from app.api.routes import router
from app.core.config import get_settings
from app.core.exceptions import ServiceError
from app.core.logging_config import configure_console_logging
from app.core.tracing import configure_tracing, instrument_fastapi
from app.runtime import get_runtime

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    runtime = get_runtime()
    logger.info(
        "Application startup complete environment=%s chat_provider=%s fast_model=%s reasoning_model=%s embedding_model=%s",
        runtime.settings.environment,
        runtime.settings.chat_provider_default,
        runtime.settings.chat_model_fast,
        runtime.settings.chat_model_reasoning,
        runtime.settings.embedding_model,
    )
    try:
        yield
    finally:
        runtime.event_dispatch_executor.shutdown(wait=False)
        logger.info("Application shutdown complete")


def create_app() -> FastAPI:
    settings = get_settings()
    configure_console_logging(settings.log_level)
    configure_tracing("novatask-ai-service")

    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        lifespan=lifespan,
    )
    instrument_fastapi(app)

    def _request_id_from(request: Request) -> str:
        existing = getattr(request.state, "request_id", None)
        if existing:
            return existing
        header_value = request.headers.get("X-Request-Id")
        if header_value:
            return header_value
        generated = str(uuid4())
        request.state.request_id = generated
        return generated

    @app.exception_handler(ServiceError)
    async def service_error_handler(request: Request, exc: ServiceError) -> JSONResponse:
        request_id = _request_id_from(request)
        body = {
            "error": exc.error,
            "detail": exc.detail,
            "requestId": request_id,
            "retryable": exc.retryable,
        }
        if exc.service:
            body["service"] = exc.service
        if exc.upstream_status is not None:
            body["upstreamStatus"] = exc.upstream_status
        body.update(exc.extra)
        return JSONResponse(
            status_code=exc.status_code,
            headers={"X-Request-Id": request_id},
            content=body,
        )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        request_id = _request_id_from(request)
        detail = exc.detail if isinstance(exc.detail, str) else "Request failed."
        return JSONResponse(
            status_code=exc.status_code,
            headers={"X-Request-Id": request_id},
            content={
                "error": "http_error",
                "detail": detail,
                "requestId": request_id,
                "retryable": False,
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = _request_id_from(request)
        logger.exception("Unhandled exception request_id=%s", request_id)
        return JSONResponse(
            status_code=500,
            headers={"X-Request-Id": request_id},
            content={
                "error": "internal_error",
                "detail": "An unexpected error occurred inside the AI service.",
                "requestId": request_id,
                "retryable": False,
            },
        )

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        # Scrape/probe endpoints are hit on a timer; skip request logging for them
        # so the shipped logs stay focused on real traffic.
        if request.url.path in ("/metrics", "/health", "/ready"):
            return await call_next(request)
        request_id = request.headers.get("X-Request-Id") or str(uuid4())
        request.state.request_id = request_id
        started_at = perf_counter()
        client_host = request.client.host if request.client else "-"

        logger.info(
            "Request started request_id=%s method=%s path=%s client=%s",
            request_id,
            request.method,
            request.url.path,
            client_host,
        )

        try:
            response = await call_next(request)
        except Exception:
            duration_ms = round((perf_counter() - started_at) * 1000, 2)
            # Stack trace is emitted by the global exception handler; this log
            # carries only request metadata so triage isn't double-counted.
            logger.error(
                "Request failed request_id=%s method=%s path=%s duration_ms=%s",
                request_id,
                request.method,
                request.url.path,
                duration_ms,
            )
            raise

        response.headers.setdefault("X-Request-Id", request_id)
        duration_ms = round((perf_counter() - started_at) * 1000, 2)
        log_method = logger.error if response.status_code >= 500 else logger.info
        log_method(
            "Request completed request_id=%s method=%s path=%s status=%s duration_ms=%s",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
        )
        return response

    # Liveness and readiness probes live outside the /v1 router so
    # orchestrators (Docker, k8s) can hit them without internal auth.
    @app.get("/health", include_in_schema=False)
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready", include_in_schema=False)
    def ready() -> JSONResponse:
        try:
            runtime = get_runtime()
            with runtime.engine.connect() as connection:
                connection.execute(text("SELECT 1"))
        except Exception as exc:
            logger.warning("Readiness check failed: %s", exc)
            return JSONResponse(
                status_code=503,
                content={"status": "not_ready", "detail": str(exc)},
            )
        return JSONResponse(status_code=200, content={"status": "ready"})

    # Exposes Prometheus metrics at /metrics (request rate, latency histogram and
    # status class per endpoint — i.e. per AI feature). No internal auth, like the
    # health/readiness probes above.
    Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)

    app.include_router(router)
    return app


app = create_app()


def run() -> None:
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8081,
        reload=False,
        log_level=settings.log_level.lower(),
    )
