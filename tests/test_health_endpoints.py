from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

import app.api.dependencies as dependencies_module
import app.main as main_module
from app.main import app


class _FakeEngine:
    """Engine stub whose connect() executes a recorded SELECT-style statement."""

    def __init__(self, *, raise_on_connect: bool = False) -> None:
        self.raise_on_connect = raise_on_connect
        self.executed: list[str] = []

    @contextmanager
    def connect(self) -> Iterator["_FakeEngine"]:
        if self.raise_on_connect:
            raise RuntimeError("db unreachable")
        yield self

    def execute(self, statement) -> None:
        self.executed.append(str(statement))


def _runtime_with_engine(engine: _FakeEngine) -> SimpleNamespace:
    return SimpleNamespace(engine=engine)


@pytest.fixture
def client() -> TestClient:
    # No `with` context: skip the lifespan so we don't try to build a real
    # ServiceRuntime (DB, providers, etc.) for these probe tests.
    return TestClient(app)


def test_health_returns_ok_without_runtime(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    # /health must NOT touch the runtime (so it stays cheap and tells you
    # nothing more than 'the process is alive'). Patching get_runtime to
    # raise verifies that contract.
    def _fail() -> None:
        raise AssertionError("/health should not call get_runtime")

    monkeypatch.setattr(main_module, "get_runtime", _fail)
    monkeypatch.setattr(dependencies_module, "get_runtime", _fail)

    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ready_returns_ok_when_engine_connects(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    engine = _FakeEngine()
    runtime = _runtime_with_engine(engine)
    monkeypatch.setattr(main_module, "get_runtime", lambda: runtime)

    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ready"}
    assert engine.executed, "/ready must execute the SELECT 1 probe."


def test_ready_returns_503_when_engine_fails(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = _runtime_with_engine(_FakeEngine(raise_on_connect=True))
    monkeypatch.setattr(main_module, "get_runtime", lambda: runtime)

    response = client.get("/ready")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert "db unreachable" in body["detail"]


def test_health_does_not_require_internal_auth(client: TestClient) -> None:
    # No X-Internal-Service-* headers; should still return 200.
    response = client.get("/health")
    assert response.status_code == 200


def test_ready_does_not_require_internal_auth(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = _runtime_with_engine(_FakeEngine())
    monkeypatch.setattr(main_module, "get_runtime", lambda: runtime)
    response = client.get("/ready")
    assert response.status_code == 200
