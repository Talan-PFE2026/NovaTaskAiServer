from __future__ import annotations

from collections.abc import Callable

import httpx
import pytest

from app.clients.novatask.internal_client import NovaTaskInternalClient, _retry_http_error
from app.core.config import Settings
from app.core.exceptions import ServiceError
from app.schemas.contracts import (
    AiAttachmentDownloadDto,
    AiIntakeSubmissionContextDto,
    AiIssueContextDto,
    AiPlannerContextDto,
    AiProjectMembersDto,
    AiProjectSnapshotDto,
    AiSprintContextDto,
    IndexDocumentDto,
    IndexPageDto,
)


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        NOVATASK_INTERNAL_BASE_URL="http://localhost:8080",
        NOVATASK_INTERNAL_API_KEY="change-me",
        NOVATASK_INTERNAL_SERVICE_NAME="novatask-ai-service",
        NOVATASK_INBOUND_SERVICE_NAME="novatask-backend",
        NOVATASK_INBOUND_API_KEY="change-me",
        CHAT_PROVIDER_DEFAULT="ollama",
        CHAT_MODEL_FAST="qwen3:8b",
        CHAT_MODEL_REASONING="qwen3:8b",
        EMBEDDING_PROVIDER="ollama",
        EMBEDDING_MODEL="nomic-embed-text",
    )


def test_retry_http_error_matches_retryable_failures() -> None:
    request = httpx.Request("GET", "http://localhost/test")
    response_503 = httpx.Response(503, request=request, text="server error")
    response_400 = httpx.Response(400, request=request, text="bad request")

    assert _retry_http_error(
        httpx.HTTPStatusError("failed", request=request, response=response_503),
    ) is True
    assert _retry_http_error(
        httpx.HTTPStatusError("failed", request=request, response=response_400),
    ) is False
    assert _retry_http_error(
        ServiceError(status_code=502, error="x", detail="y", retryable=True),
    ) is True
    assert _retry_http_error(
        ServiceError(status_code=502, error="x", detail="y", retryable=False),
    ) is False


def test_get_sends_required_headers_and_optional_request_id() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, request=request, json={"ok": True})

    client = NovaTaskInternalClient(_settings())
    client._client = httpx.Client(
        base_url="http://localhost:8080",
        transport=httpx.MockTransport(handler),
        timeout=8.0,
    )

    first = client._get("/internal/test", "req-1", params={"page": 3})
    second = client._get("/internal/test", None)

    assert first == {"ok": True}
    assert second == {"ok": True}

    first_request = captured[0]
    assert first_request.headers["X-Internal-Service-Name"] == "novatask-ai-service"
    assert first_request.headers["X-Internal-Service-Key"] == "change-me"
    assert first_request.headers["X-Request-Id"] == "req-1"
    assert "page=3" in str(first_request.url)

    second_request = captured[1]
    assert "X-Request-Id" not in second_request.headers


def test_get_wraps_http_failure_in_service_error_after_retries() -> None:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(503, request=request, text="backend unavailable")

    client = NovaTaskInternalClient(_settings())
    client._client = httpx.Client(
        base_url="http://localhost:8080",
        transport=httpx.MockTransport(handler),
        timeout=8.0,
    )

    with pytest.raises(ServiceError) as exc_info:
        client._get("/internal/failure", "req-fail")

    error = exc_info.value
    assert error.error == "internal_service_http_error"
    assert error.status_code == 502
    assert error.retryable is True
    assert error.upstream_status == 503
    assert calls["count"] == 3


def _patch_model_validate(monkeypatch: pytest.MonkeyPatch, cls: type) -> None:
    def _validator(inner_cls: type, value: dict[str, object]) -> dict[str, object]:
        return {"cls": inner_cls.__name__, "value": value}

    monkeypatch.setattr(cls, "model_validate", classmethod(_validator))


def test_wrapper_methods_call_expected_paths_and_params(monkeypatch: pytest.MonkeyPatch) -> None:
    client = NovaTaskInternalClient(_settings())
    calls: list[tuple[str, str | None, dict[str, object] | None]] = []

    def fake_get(path: str, request_id: str | None, *, params: dict[str, object] | None = None) -> dict[str, object]:
        calls.append((path, request_id, params))
        return {"path": path, "params": params}

    monkeypatch.setattr(client, "_get", fake_get)

    for dto in [
        AiProjectSnapshotDto,
        AiProjectMembersDto,
        AiPlannerContextDto,
        AiIssueContextDto,
        AiSprintContextDto,
        AiIntakeSubmissionContextDto,
        AiAttachmentDownloadDto,
        IndexPageDto,
        IndexDocumentDto,
    ]:
        _patch_model_validate(monkeypatch, dto)

    assert client.get_project_snapshot("p1", "req") == {
        "cls": "AiProjectSnapshotDto",
        "value": {"path": "/internal/ai/projects/p1", "params": None},
    }
    assert client.get_project_members("p1", "req")["cls"] == "AiProjectMembersDto"
    assert client.get_planner_context("p1", "req")["cls"] == "AiPlannerContextDto"
    assert client.get_issue_context("p1", "i1", "req")["cls"] == "AiIssueContextDto"
    assert client.get_sprint_context("p1", "s1", "req")["cls"] == "AiSprintContextDto"
    assert client.get_intake_submission("sub-1", "req")["cls"] == "AiIntakeSubmissionContextDto"
    assert client.get_attachment_download_url("att-1", "req")["cls"] == "AiAttachmentDownloadDto"
    assert client.export_index_page("p1", "ISSUE", "req", page=2, size=50)["cls"] == "IndexPageDto"
    assert client.get_index_document("p1", "ISSUE", "i1", "req")["cls"] == "IndexDocumentDto"
    assert client.export_index_documents("p1", "ISSUE", "req", page=1, size=20)["cls"] == "IndexPageDto"

    assert calls == [
        ("/internal/ai/projects/p1", "req", None),
        (
            "/internal/ai/projects/p1/members",
            "req",
            {"include": "skills,workload"},
        ),
        ("/internal/ai/projects/p1/planner-context", "req", None),
        ("/internal/ai/projects/p1/issues/i1", "req", None),
        ("/internal/ai/projects/p1/sprints/s1", "req", None),
        ("/internal/ai/intake-submissions/sub-1", "req", None),
        ("/internal/ai/attachments/att-1/download-url", "req", None),
        (
            "/internal/ai/projects/p1/index/ISSUE",
            "req",
            {"page": 2, "size": 50},
        ),
        (
            "/internal/ai/projects/p1/index-documents/ISSUE/i1",
            "req",
            None,
        ),
        (
            "/internal/ai/projects/p1/index-documents",
            "req",
            {"entityType": "ISSUE", "page": 1, "size": 20},
        ),
    ]
