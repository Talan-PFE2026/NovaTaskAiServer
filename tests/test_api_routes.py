from __future__ import annotations

from contextlib import contextmanager
from decimal import Decimal
from types import SimpleNamespace
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

import app.api.dependencies as dependencies_module
import app.api.routes as routes_module
import app.main as main_module
from app.api.dependencies import get_db_session
from app.main import app
from app.schemas.contracts import (
    AiActorDto,
    AiExecuteRequest,
    AiExecuteResponse,
    AiIndexSyncEventDto,
    CommentSummaryDto,
    DeveloperOverloadExplainRequest,
    DeveloperOverloadExplanationDto,
    IssueSummaryRequest,
    SemanticSearchDto,
    SemanticSearchResultDto,
    SprintOverloadExplainRequest,
    SprintOverloadExplanationDto,
    SearchQueryRequest,
    StoryPointEstimateRequest,
    StoryPointEstimateResultDto,
)


class RecordingWorkflowService:
    def __init__(self) -> None:
        self.semantic_search_calls: list[tuple[object, AiExecuteRequest[SearchQueryRequest]]] = []
        self.comment_summary_calls: list[tuple[object, AiExecuteRequest[IssueSummaryRequest], str]] = []
        self.story_point_calls: list[tuple[object, AiExecuteRequest[StoryPointEstimateRequest]]] = []
        self.developer_overload_explain_calls: list[tuple[object, AiExecuteRequest[DeveloperOverloadExplainRequest]]] = []
        self.sprint_overload_explain_calls: list[tuple[object, AiExecuteRequest[SprintOverloadExplainRequest]]] = []

    def execute_semantic_search(
        self,
        db: object,
        request: AiExecuteRequest[SearchQueryRequest],
    ) -> AiExecuteResponse[SemanticSearchDto]:
        self.semantic_search_calls.append((db, request))
        return AiExecuteResponse[SemanticSearchDto](
            suggestion_id="suggestion-search-1",
            feature="semantic-search",
            status="READY",
            provider="nvidia",
            model="search-model",
            prompt_version="v1",
            result=SemanticSearchDto(
                query=request.payload.query,
                answer="I found two relevant documents.",
                results=[
                    SemanticSearchResultDto(
                        entity_type="ISSUE",
                        entity_id="issue-1",
                        title="Login fails for expired tokens",
                        snippet="The login flow rejects expired sessions.",
                        score=Decimal("0.92"),
                    )
                ],
            ),
        )

    def execute_comment_summary(
        self,
        db: object,
        request: AiExecuteRequest[IssueSummaryRequest],
        issue_id: str,
    ) -> AiExecuteResponse[CommentSummaryDto]:
        self.comment_summary_calls.append((db, request, issue_id))
        return AiExecuteResponse[CommentSummaryDto](
            suggestion_id="suggestion-comment-summary-1",
            feature="comment-summary",
            status="READY",
            provider="nvidia",
            model="summary-model",
            prompt_version="v1",
            result=CommentSummaryDto(
                issue_id=issue_id,
                headline="Comment thread summary",
                summary="The comments mainly discuss validation and deployment timing.",
                decisions=["Validation approach agreed"],
                blockers=["Deployment timing is still open"],
                next_actions=["Confirm the deployment window"],
            ),
        )

    def execute_story_point_estimate(
        self,
        db: object,
        request: AiExecuteRequest[StoryPointEstimateRequest],
    ) -> AiExecuteResponse[StoryPointEstimateResultDto]:
        self.story_point_calls.append((db, request))
        return AiExecuteResponse[StoryPointEstimateResultDto](
            suggestion_id="suggestion-story-points-1",
            feature="story-point-estimate",
            status="READY",
            provider="nvidia",
            model="estimator-model",
            prompt_version="v1",
            result=StoryPointEstimateResultDto(
                estimated_points=5,
                reasoning="The endpoint touches routing, validation, and persistence.",
                confidence="HIGH",
            ),
        )

    def execute_developer_overload_explain(
        self,
        db: object,
        request: AiExecuteRequest[DeveloperOverloadExplainRequest],
    ) -> AiExecuteResponse[DeveloperOverloadExplanationDto]:
        self.developer_overload_explain_calls.append((db, request))
        return AiExecuteResponse[DeveloperOverloadExplanationDto](
            suggestion_id="suggestion-developer-overload-1",
            feature="developer-overload-explain",
            status="READY",
            provider="nvidia",
            model="explain-model",
            prompt_version="v1",
            result=DeveloperOverloadExplanationDto(
                summary="Maya is overloaded mainly because committed work exceeds recent velocity.",
                top_causes=["Assigned story points exceed recent velocity."],
                recommendations=["Rebalance one high-priority issue before adding more work."],
            ),
        )

    def execute_sprint_overload_explain(
        self,
        db: object,
        request: AiExecuteRequest[SprintOverloadExplainRequest],
    ) -> AiExecuteResponse[SprintOverloadExplanationDto]:
        self.sprint_overload_explain_calls.append((db, request))
        return AiExecuteResponse[SprintOverloadExplanationDto](
            suggestion_id="suggestion-sprint-overload-1",
            feature="sprint-overload-explain",
            status="READY",
            provider="nvidia",
            model="explain-model",
            prompt_version="v1",
            result=SprintOverloadExplanationDto(
                summary="The sprint is overloaded because planned work is above recent team velocity.",
                top_causes=["Planned story points exceed average team velocity."],
                recommendations=["Move lower-priority work out before starting the sprint."],
            ),
        )


@pytest.fixture(autouse=True)
def clear_dependency_overrides() -> Iterator[None]:
    app.dependency_overrides.clear()
    yield
    app.dependency_overrides.clear()


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch) -> tuple[SimpleNamespace, RecordingWorkflowService]:
    workflow_service = RecordingWorkflowService()
    settings = SimpleNamespace(
        environment="test",
        chat_provider_default="nvidia",
        chat_model_fast="fast-model",
        chat_model_reasoning="reasoning-model",
        embedding_model="embedding-model",
        trusted_caller_service_name="novatask-backend",
        trusted_caller_api_key="super-secret",
        event_dispatch_max_pending=512,
    )
    fake_runtime = SimpleNamespace(
        settings=settings,
        workflow_service=workflow_service,
        session_factory=lambda: object(),
        # Inline executor so background submissions run synchronously in tests
        # — keeps assertions about dispatch deterministic.
        event_dispatch_executor=SimpleNamespace(
            submit=lambda fn, *args, **kwargs: fn(*args, **kwargs),
            shutdown=lambda wait=True: None,
        ),
        event_dispatch_pending_count=lambda: 0,
    )
    monkeypatch.setattr(main_module, "get_runtime", lambda: fake_runtime)
    monkeypatch.setattr(dependencies_module, "get_runtime", lambda: fake_runtime)
    return fake_runtime, workflow_service


@contextmanager
def _client(db_session: object) -> Iterator[TestClient]:
    app.dependency_overrides[get_db_session] = lambda: db_session
    with TestClient(app) as client:
        yield client


def _internal_headers() -> dict[str, str]:
    return {
        "X-Internal-Service-Name": "novatask-backend",
        "X-Internal-Service-Key": "super-secret",
    }


def test_internal_auth_rejects_invalid_credentials(runtime: tuple[SimpleNamespace, RecordingWorkflowService]) -> None:
    _, workflow_service = runtime
    request = AiExecuteRequest[SearchQueryRequest](
        request_id="req-search-1",
        feature="semantic-search",
        project_id="project-1",
        actor=AiActorDto(user_id="user-1", email="user@example.com"),
        payload=SearchQueryRequest(query="login", limit=3),
    )
    db_session = object()

    with _client(db_session=db_session) as client:
        response = client.get(
            "/v1/search",
            params={
                "projectId": request.project_id,
                "q": request.payload.query,
                "limit": request.payload.limit,
                "actorUserId": request.actor.user_id,
                "actorEmail": request.actor.email,
            },
            headers={
                "X-Internal-Service-Name": "wrong-service",
                "X-Internal-Service-Key": "wrong-key",
            },
        )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid internal service credentials."
    assert workflow_service.semantic_search_calls == []


def test_search_builds_execute_request_from_query_actor_and_request_id(
    runtime: tuple[SimpleNamespace, RecordingWorkflowService],
) -> None:
    _, workflow_service = runtime
    db_session = object()

    with _client(db_session=db_session) as client:
        response = client.get(
            "/v1/search",
            params={
                "projectId": "project-17",
                "q": "Critical login timeout",
                "limit": 7,
                "actorUserId": "user-1",
                "actorEmail": "user@example.com",
                "actorDisplayName": "User One",
                "actorGlobalRole": "ADMIN",
                "actorProjectRole": "MANAGER",
            },
            headers={
                **_internal_headers(),
                "X-Request-Id": "req-search-123",
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["feature"] == "semantic-search"
    assert body["status"] == "READY"
    assert body["result"]["query"] == "Critical login timeout"
    assert body["result"]["results"][0]["entityId"] == "issue-1"

    assert len(workflow_service.semantic_search_calls) == 1
    db, request = workflow_service.semantic_search_calls[0]
    assert db is db_session
    assert request.request_id == "req-search-123"
    assert request.feature == "semantic-search"
    assert request.project_id == "project-17"
    assert request.actor == AiActorDto(
        user_id="user-1",
        email="user@example.com",
        display_name="User One",
        global_role="ADMIN",
        project_role="MANAGER",
    )
    assert request.payload == SearchQueryRequest(query="Critical login timeout", limit=7)
    assert request.context_hints is None
    assert db is not None


def test_comment_summary_with_path_merges_issue_id_into_payload(
    runtime: tuple[SimpleNamespace, RecordingWorkflowService],
) -> None:
    _, workflow_service = runtime
    db_session = object()
    request = AiExecuteRequest[IssueSummaryRequest](
        request_id="req-comment-1",
        feature="comment-summary",
        project_id="project-22",
        actor=AiActorDto(user_id="user-2", email="reviewer@example.com"),
        payload=IssueSummaryRequest(issue_id="body-issue-1", include_attachments=True),
    )

    with _client(db_session=db_session) as client:
        response = client.post(
            "/v1/issues/path-issue-99/comment-summary",
            headers=_internal_headers(),
            json=request.model_dump(by_alias=True, exclude_none=True),
        )

    assert response.status_code == 200
    body = response.json()
    assert body["result"]["issueId"] == "path-issue-99"
    assert body["result"]["headline"] == "Comment thread summary"

    assert len(workflow_service.comment_summary_calls) == 1
    db, merged_request, issue_id = workflow_service.comment_summary_calls[0]
    assert db is db_session
    assert issue_id == "path-issue-99"
    assert merged_request.payload.issue_id == "path-issue-99"
    assert merged_request.payload.include_attachments is True
    assert merged_request.request_id == "req-comment-1"


def test_events_index_sync_returns_accepted_and_dispatches_event(
    runtime: tuple[SimpleNamespace, RecordingWorkflowService],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dispatched: list[AiIndexSyncEventDto] = []
    monkeypatch.setattr(routes_module, "safe_dispatch_domain_event", lambda event: dispatched.append(event))

    event = AiIndexSyncEventDto(
        event_id="event-1",
        op="UPSERT",
        project_id="project-31",
        entity_type="ISSUE",
        entity_id="issue-77",
    )

    with _client(db_session=object()) as client:
        response = client.post(
            "/v1/events/index-sync",
            headers=_internal_headers(),
            json=event.model_dump(by_alias=True, exclude_none=True),
        )

    assert response.status_code == 202
    assert response.json() is None
    assert dispatched == [event]


def test_reindex_project_documents_queues_job_with_request_id(
    runtime: tuple[SimpleNamespace, RecordingWorkflowService],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queued_calls: list[tuple[object, str, str]] = []
    monkeypatch.setattr(
        routes_module,
        "queue_reindex_project",
        lambda db, project_id, request_id: queued_calls.append((db, project_id, request_id)),
    )
    db_session = object()

    with _client(db_session=db_session) as client:
        response = client.post(
            "/v1/index/projects/project-44/reindex",
            headers={
                **_internal_headers(),
                "X-Request-Id": "req-reindex-44",
            },
        )

    assert response.status_code == 202
    assert response.json() == {
        "status": "QUEUED",
        "message": "Queued semantic reindex for project project-44.",
    }
    assert queued_calls == [(db_session, "project-44", "req-reindex-44")]


def test_story_point_estimate_routes_request_to_workflow(
    runtime: tuple[SimpleNamespace, RecordingWorkflowService],
) -> None:
    _, workflow_service = runtime
    db_session = object()
    request = AiExecuteRequest[StoryPointEstimateRequest](
        request_id="req-story-9",
        feature="story-point-estimate",
        project_id="project-7",
        actor=AiActorDto(user_id="user-7", email="builder@example.com"),
        payload=StoryPointEstimateRequest(
            title="Add AI route tests",
            description="Cover route wiring and auth behavior.",
            acceptance_criteria="Returns a deterministic estimate response.",
        ),
    )

    with _client(db_session=db_session) as client:
        response = client.post(
            "/v1/stories/estimate-points",
            headers=_internal_headers(),
            json=request.model_dump(by_alias=True, exclude_none=True),
        )

    assert response.status_code == 200
    body = response.json()
    assert body["feature"] == "story-point-estimate"
    assert body["result"] == {
        "estimatedPoints": 5,
        "reasoning": "The endpoint touches routing, validation, and persistence.",
        "confidence": "HIGH",
    }

    assert len(workflow_service.story_point_calls) == 1
    db, captured_request = workflow_service.story_point_calls[0]
    assert db is db_session
    assert captured_request.request_id == "req-story-9"
    assert captured_request.payload == StoryPointEstimateRequest(
        title="Add AI route tests",
        description="Cover route wiring and auth behavior.",
        acceptance_criteria="Returns a deterministic estimate response.",
    )


def test_developer_overload_explain_routes_request_to_workflow(
    runtime: tuple[SimpleNamespace, RecordingWorkflowService],
) -> None:
    _, workflow_service = runtime
    db_session = object()
    request = AiExecuteRequest[DeveloperOverloadExplainRequest](
        request_id="req-dev-overload-1",
        feature="developer-overload-explain",
        project_id="project-7",
        actor=AiActorDto(user_id="manager-1", email="manager@example.com", project_role="MANAGER"),
        payload=DeveloperOverloadExplainRequest(
            developer_name="Maya Chen",
            overload_status="OVERLOADED",
            overload_score=Decimal("82.5"),
            confidence="MEDIUM",
            assigned_story_points=21,
            personal_average_velocity=Decimal("8.67"),
            active_issue_count=4,
            in_progress_issue_count=2,
            high_priority_issue_count=2,
            blocked_issue_count=1,
            overdue_issue_count=0,
            global_workload_status="OVERLOADED",
            sprint_workload_status="OVERLOADED",
            reasons=["Assigned 21 story points against an average velocity of 8.67 story points."],
        ),
    )

    with _client(db_session=db_session) as client:
        response = client.post(
            "/v1/workload/developer/explain",
            headers=_internal_headers(),
            json=request.model_dump(by_alias=True, exclude_none=True, mode="json"),
        )

    assert response.status_code == 200
    body = response.json()
    assert body["feature"] == "developer-overload-explain"
    assert body["result"] == {
        "summary": "Maya is overloaded mainly because committed work exceeds recent velocity.",
        "topCauses": ["Assigned story points exceed recent velocity."],
        "recommendations": ["Rebalance one high-priority issue before adding more work."],
    }

    assert len(workflow_service.developer_overload_explain_calls) == 1
    db, captured_request = workflow_service.developer_overload_explain_calls[0]
    assert db is db_session
    assert captured_request.request_id == "req-dev-overload-1"
    assert captured_request.payload.developer_name == "Maya Chen"
    assert captured_request.payload.overload_score == Decimal("82.5")


def test_sprint_overload_explain_routes_request_to_workflow(
    runtime: tuple[SimpleNamespace, RecordingWorkflowService],
) -> None:
    _, workflow_service = runtime
    db_session = object()
    request = AiExecuteRequest[SprintOverloadExplainRequest](
        request_id="req-sprint-overload-1",
        feature="sprint-overload-explain",
        project_id="project-7",
        actor=AiActorDto(user_id="manager-1", email="manager@example.com", project_role="MANAGER"),
        payload=SprintOverloadExplainRequest(
            sprint_id="sprint-1",
            sprint_name="Overload Detection Sprint",
            project_name="NovaTask",
            overload_status="OVERLOADED",
            overload_score=Decimal("82.5"),
            confidence="MEDIUM",
            planned_story_points=42,
            average_team_velocity=Decimal("20.0"),
            load_ratio=Decimal("2.10"),
            total_issue_count=6,
            overloaded_developer_count=2,
            total_developer_count=2,
            overloaded_developer_ratio=Decimal("1.0"),
            blocked_issue_count=1,
            blocked_issue_ratio=Decimal("0.17"),
            dependency_issue_count=2,
            dependency_issue_ratio=Decimal("0.33"),
            carryover_issue_count=None,
            carryover_ratio=None,
            high_priority_issue_count=3,
            high_priority_ratio=Decimal("0.50"),
            wip_issue_count=2,
            wip_ratio=Decimal("0.33"),
            reasons=["Planned 42 story points against an average team velocity of 20.0 story points."],
        ),
    )

    with _client(db_session=db_session) as client:
        response = client.post(
            "/v1/workload/sprint/explain",
            headers=_internal_headers(),
            json=request.model_dump(by_alias=True, exclude_none=True, mode="json"),
        )

    assert response.status_code == 200
    body = response.json()
    assert body["feature"] == "sprint-overload-explain"
    assert body["result"] == {
        "summary": "The sprint is overloaded because planned work is above recent team velocity.",
        "topCauses": ["Planned story points exceed average team velocity."],
        "recommendations": ["Move lower-priority work out before starting the sprint."],
    }

    assert len(workflow_service.sprint_overload_explain_calls) == 1
    db, captured_request = workflow_service.sprint_overload_explain_calls[0]
    assert db is db_session
    assert captured_request.request_id == "req-sprint-overload-1"
    assert captured_request.payload.sprint_name == "Overload Detection Sprint"
    assert captured_request.payload.carryover_issue_count is None
