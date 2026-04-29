from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import app.api.dependencies as dependencies_module
from app.core.exceptions import ServiceError
from app.schemas.contracts import AiActorDto


@dataclass
class _FakeSession:
    committed: bool = False
    rolled_back: bool = False
    closed: bool = False

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True

    def close(self) -> None:
        self.closed = True


def _runtime_with_session(session: _FakeSession) -> SimpleNamespace:
    settings = SimpleNamespace(
        trusted_caller_service_name="novatask-backend",
        trusted_caller_api_key="secret",
    )
    return SimpleNamespace(settings=settings, session_factory=lambda: session)


def test_get_service_runtime_returns_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = SimpleNamespace(name="runtime")
    monkeypatch.setattr(dependencies_module, "_get_runtime_or_raise", lambda: runtime)

    assert dependencies_module.get_service_runtime() is runtime


def test_get_db_session_commits_and_closes(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _FakeSession()
    monkeypatch.setattr(
        dependencies_module,
        "_get_runtime_or_raise",
        lambda: _runtime_with_session(session),
    )

    session_gen = dependencies_module.get_db_session()
    yielded = next(session_gen)
    assert yielded is session

    with pytest.raises(StopIteration):
        next(session_gen)

    assert session.committed is True
    assert session.rolled_back is False
    assert session.closed is True


def test_get_db_session_rolls_back_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _FakeSession()
    monkeypatch.setattr(
        dependencies_module,
        "_get_runtime_or_raise",
        lambda: _runtime_with_session(session),
    )

    session_gen = dependencies_module.get_db_session()
    assert next(session_gen) is session

    with pytest.raises(RuntimeError, match="boom"):
        session_gen.throw(RuntimeError("boom"))

    assert session.committed is False
    assert session.rolled_back is True
    assert session.closed is True


def test_verify_internal_auth_allows_valid_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = SimpleNamespace(
        settings=SimpleNamespace(
            trusted_caller_service_name="novatask-backend",
            trusted_caller_api_key="secret",
        ),
    )
    monkeypatch.setattr(dependencies_module, "_get_runtime_or_raise", lambda: runtime)

    dependencies_module.verify_internal_auth(
        x_internal_service_name="novatask-backend",
        x_internal_service_key="secret",
    )


def test_verify_internal_auth_rejects_invalid_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = SimpleNamespace(
        settings=SimpleNamespace(
            trusted_caller_service_name="novatask-backend",
            trusted_caller_api_key="secret",
        ),
    )
    monkeypatch.setattr(dependencies_module, "_get_runtime_or_raise", lambda: runtime)

    with pytest.raises(HTTPException) as exc_info:
        dependencies_module.verify_internal_auth(
            x_internal_service_name="wrong",
            x_internal_service_key="bad",
        )

    assert exc_info.value.status_code == 401
    assert exc_info.value.detail == "Invalid internal service credentials."


def test_get_search_actor_builds_actor_dto() -> None:
    actor = dependencies_module.get_search_actor(
        actor_user_id="user-1",
        actor_email="user@example.com",
        actor_display_name="User One",
        actor_global_role="ADMIN",
        actor_project_role="MANAGER",
    )

    assert actor == AiActorDto(
        user_id="user-1",
        email="user@example.com",
        display_name="User One",
        global_role="ADMIN",
        project_role="MANAGER",
    )


def test_ensure_request_id_prefers_header_value() -> None:
    assert dependencies_module.ensure_request_id("req-123") == "req-123"


def test_ensure_request_id_generates_uuid_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dependencies_module, "uuid4", lambda: "generated-id")

    assert dependencies_module.ensure_request_id(None) == "generated-id"


def test_get_runtime_or_raise_wraps_initialization_error_with_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def _raise_runtime() -> None:
        raise RuntimeError("init failed")

    def _runtime_init_error(exc: Exception, **kwargs: object) -> ServiceError:
        captured["exc"] = exc
        captured["kwargs"] = kwargs
        return ServiceError(
            status_code=503,
            error="runtime_unavailable",
            detail="wrapped runtime failure",
            retryable=True,
        )

    monkeypatch.setattr(dependencies_module, "get_runtime", _raise_runtime)
    monkeypatch.setattr(
        dependencies_module,
        "get_settings",
        lambda: SimpleNamespace(
            ollama_base_url="http://ollama.local",
            provider_request_timeout_seconds=13.5,
        ),
    )
    monkeypatch.setattr(dependencies_module, "runtime_initialization_error", _runtime_init_error)

    with pytest.raises(ServiceError) as exc_info:
        dependencies_module._get_runtime_or_raise()

    assert exc_info.value.error == "runtime_unavailable"
    assert isinstance(captured["exc"], RuntimeError)
    kwargs = captured["kwargs"]
    assert kwargs["ollama_base_url"] == "http://ollama.local"
    assert kwargs["timeout_seconds"] == 13.5


def test_get_runtime_or_raise_uses_fallback_when_settings_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def _raise_runtime() -> None:
        raise RuntimeError("runtime exploded")

    def _raise_settings() -> None:
        raise RuntimeError("settings exploded")

    def _runtime_init_error(exc: Exception, **kwargs: object) -> ServiceError:
        captured["kwargs"] = kwargs
        return ServiceError(
            status_code=503,
            error="runtime_unavailable",
            detail="wrapped fallback",
            retryable=True,
        )

    monkeypatch.setattr(dependencies_module, "get_runtime", _raise_runtime)
    monkeypatch.setattr(dependencies_module, "get_settings", _raise_settings)
    monkeypatch.setattr(dependencies_module, "runtime_initialization_error", _runtime_init_error)

    with pytest.raises(ServiceError):
        dependencies_module._get_runtime_or_raise()

    kwargs = captured["kwargs"]
    assert kwargs["ollama_base_url"] is None
    assert kwargs["timeout_seconds"] == 0
