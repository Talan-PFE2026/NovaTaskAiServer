from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import app.main as main_module
import app.runtime as runtime_module
from app.core.exceptions import ServiceError


class _FakeProviderRegistry:
    def __init__(self, settings: SimpleNamespace) -> None:
        self.settings = settings
        self.validate_calls = 0

    def validate_startup(self) -> None:
        self.validate_calls += 1

    def get_embedding_model(self) -> tuple[str, str, str]:
        return ("ollama", "nomic-embed-text", "fake-embedding-model")


class _FakeResult:
    def scalar_one_or_none(self) -> int:
        # _verify_required_constraints treats None as "constraint missing" and
        # raises. Return 1 so the schema-verification path completes.
        return 1


class _FakeEngineConnection:
    def __init__(self) -> None:
        self.executed: list[str] = []

    def execute(self, statement: object, parameters: object | None = None) -> _FakeResult:
        self.executed.append(str(statement))
        return _FakeResult()


class _FakeEngine:
    def __init__(self) -> None:
        self.begin_calls = 0
        self.connection = _FakeEngineConnection()

    @contextmanager
    def begin(self) -> Iterator[_FakeEngineConnection]:
        self.begin_calls += 1
        yield self.connection


class _FakeRetrievalService:
    def __init__(self, settings: SimpleNamespace, embedding_model: object) -> None:
        self.settings = settings
        self.embedding_model = embedding_model


class _FakeWorkflowService:
    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs


def _runtime_settings(*, auto_create_schema: bool) -> SimpleNamespace:
    return SimpleNamespace(
        app_name="NovaTask AI Service",
        environment="test",
        log_level="INFO",
        novatask_internal_base_url="http://localhost:8080",
        ollama_base_url="http://localhost:11434",
        nvidia_base_url="https://integrate.api.nvidia.com/v1",
        groq_base_url="https://api.groq.com/openai/v1",
        cloudflare_workers_ai_base_url="https://api.cloudflare.com/client/v4",
        chat_provider_default="ollama",
        chat_model_fast="qwen3:8b",
        chat_model_reasoning="qwen3:8b",
        embedding_model="nomic-embed-text",
        prompt_root_path=Path("app/prompts"),
        auto_create_schema=auto_create_schema,
        trusted_caller_service_name="novatask-backend",
        trusted_caller_api_key="secret",
    )


def test_service_runtime_wires_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _runtime_settings(auto_create_schema=False)
    engine = _FakeEngine()
    session_factory = lambda: "session-object"

    monkeypatch.setattr(runtime_module, "get_settings", lambda: settings)
    monkeypatch.setattr(runtime_module, "configure_console_logging", lambda level: None)
    monkeypatch.setattr(
        runtime_module,
        "create_engine_and_session_factory",
        lambda _: (engine, session_factory),
    )
    monkeypatch.setattr(runtime_module, "ProviderRegistry", _FakeProviderRegistry)
    monkeypatch.setattr(runtime_module, "NovaTaskInternalClient", lambda _: "internal-client")
    monkeypatch.setattr(runtime_module, "PromptRegistry", lambda _: "prompt-registry")
    monkeypatch.setattr(runtime_module, "RetrievalService", _FakeRetrievalService)
    monkeypatch.setattr(runtime_module, "WorkflowService", _FakeWorkflowService)

    runtime = runtime_module.ServiceRuntime()

    assert runtime.settings is settings
    assert runtime.engine is engine
    assert runtime.session_factory is session_factory
    assert runtime.provider_registry.settings is settings
    assert runtime.internal_client == "internal-client"
    assert runtime.prompt_registry == "prompt-registry"
    assert runtime.retrieval_service.embedding_model == "fake-embedding-model"
    assert runtime.workflow_service.kwargs["retrieval_service"] is runtime.retrieval_service


def test_service_runtime_initialize_optionally_creates_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _runtime_settings(auto_create_schema=True)
    engine = _FakeEngine()
    session_factory = lambda: "session-object"
    create_all_calls: list[object] = []

    monkeypatch.setattr(runtime_module, "get_settings", lambda: settings)
    monkeypatch.setattr(runtime_module, "configure_console_logging", lambda level: None)
    monkeypatch.setattr(
        runtime_module,
        "create_engine_and_session_factory",
        lambda _: (engine, session_factory),
    )
    monkeypatch.setattr(runtime_module, "ProviderRegistry", _FakeProviderRegistry)
    monkeypatch.setattr(runtime_module, "NovaTaskInternalClient", lambda _: "internal-client")
    monkeypatch.setattr(runtime_module, "PromptRegistry", lambda _: "prompt-registry")
    monkeypatch.setattr(runtime_module, "RetrievalService", _FakeRetrievalService)
    monkeypatch.setattr(runtime_module, "WorkflowService", _FakeWorkflowService)
    monkeypatch.setattr(
        runtime_module.Base.metadata,
        "create_all",
        lambda current_engine: create_all_calls.append(current_engine),
    )

    runtime = runtime_module.ServiceRuntime()
    runtime.initialize()

    assert runtime.provider_registry.validate_calls == 1
    # initialize() now opens three transactions: CREATE EXTENSION, the
    # bootstrap constraint DDL block, and the post-bootstrap verification.
    assert engine.begin_calls == 3
    assert create_all_calls == [engine]
    assert any("CREATE EXTENSION IF NOT EXISTS vector" in statement for statement in engine.connection.executed)
    assert any("uq_documents_project_entity" in statement for statement in engine.connection.executed)


def test_get_runtime_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"init": 0, "initialize": 0}

    class _FakeRuntime:
        def __init__(self) -> None:
            calls["init"] += 1

        def initialize(self) -> None:
            calls["initialize"] += 1

    runtime_module.get_runtime.cache_clear()
    monkeypatch.setattr(runtime_module, "ServiceRuntime", _FakeRuntime)

    first = runtime_module.get_runtime()
    second = runtime_module.get_runtime()

    assert first is second
    assert calls == {"init": 1, "initialize": 1}

    runtime_module.get_runtime.cache_clear()


def _base_runtime_for_main() -> SimpleNamespace:
    return SimpleNamespace(
        settings=SimpleNamespace(
            environment="test",
            chat_provider_default="ollama",
            chat_model_fast="qwen3:8b",
            chat_model_reasoning="qwen3:8b",
            embedding_model="nomic-embed-text",
        ),
        event_dispatch_executor=SimpleNamespace(shutdown=lambda wait=True: None),
    )


def test_create_app_handles_service_http_and_unhandled_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        main_module,
        "get_settings",
        lambda: SimpleNamespace(app_name="Test App", log_level="INFO"),
    )
    monkeypatch.setattr(main_module, "configure_console_logging", lambda level: None)
    monkeypatch.setattr(main_module, "get_runtime", _base_runtime_for_main)

    app = main_module.create_app()

    @app.get("/raise-service")
    async def raise_service() -> None:
        raise ServiceError(
            status_code=422,
            error="service_error",
            detail="service exploded",
            retryable=True,
            service="ollama",
            upstream_status=503,
            extra={"feature": "semantic-search"},
        )

    @app.get("/raise-http")
    async def raise_http() -> None:
        raise HTTPException(status_code=400, detail="bad request")

    @app.get("/raise-unhandled")
    async def raise_unhandled() -> None:
        raise RuntimeError("boom")

    @app.get("/ok")
    async def ok() -> dict[str, bool]:
        return {"ok": True}

    with TestClient(app, raise_server_exceptions=False) as client:
        service_response = client.get("/raise-service", headers={"X-Request-Id": "req-service-1"})
        assert service_response.status_code == 422
        assert service_response.headers["X-Request-Id"] == "req-service-1"
        assert service_response.json() == {
            "error": "service_error",
            "detail": "service exploded",
            "requestId": "req-service-1",
            "retryable": True,
            "service": "ollama",
            "upstreamStatus": 503,
            "feature": "semantic-search",
        }

        http_response = client.get("/raise-http")
        assert http_response.status_code == 400
        assert http_response.json()["error"] == "http_error"
        assert http_response.json()["detail"] == "bad request"
        assert http_response.headers["X-Request-Id"]

        unhandled_response = client.get("/raise-unhandled")
        assert unhandled_response.status_code == 500
        assert unhandled_response.json()["error"] == "internal_error"
        assert unhandled_response.json()["retryable"] is False

        ok_response = client.get("/ok", headers={"X-Request-Id": "req-ok-1"})
        assert ok_response.status_code == 200
        assert ok_response.headers["X-Request-Id"] == "req-ok-1"
        assert ok_response.json() == {"ok": True}


def test_run_invokes_uvicorn_with_expected_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        main_module,
        "get_settings",
        lambda: SimpleNamespace(log_level="WARNING"),
    )

    def fake_run(*args: object, **kwargs: object) -> None:
        captured["args"] = args
        captured["kwargs"] = kwargs

    monkeypatch.setattr(main_module.uvicorn, "run", fake_run)

    main_module.run()

    assert captured["args"] == ("app.main:app",)
    assert captured["kwargs"] == {
        "host": "0.0.0.0",
        "port": 8081,
        "reload": False,
        "log_level": "warning",
    }
