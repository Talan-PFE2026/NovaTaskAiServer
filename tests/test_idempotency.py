from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.db.models import AIRun, AISuggestion, Base, IdempotencyRecord
from app.llm.base import ChatGenerationOptions, ChatModel, PromptMessage, ProviderCapabilities
from app.llm.registry import ResolvedChatModel
from app.schemas.contracts import (
    AiActorDto,
    AiExecuteRequest,
    StoryPointEstimateRequest,
    StoryPointEstimateResultDto,
)
from app.workflows import idempotency
from app.workflows.service import WorkflowService


def _session() -> Session:
    engine = create_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(
        engine,
        tables=[
            AIRun.__table__,
            AISuggestion.__table__,
            IdempotencyRecord.__table__,
        ],
    )
    return Session(engine)


class _CountingChatModel(ChatModel):
    provider = "nvidia"
    capabilities = ProviderCapabilities(
        supports_chat=True,
        supports_structured_output=True,
        supports_embeddings=False,
        supports_vision=False,
    )

    def __init__(self) -> None:
        self.call_count = 0

    def generate_text(self, messages, options):  # pragma: no cover - unused
        raise AssertionError("Story point estimation should call generate_structured.")

    def generate_structured(
        self,
        messages: list[PromptMessage],
        schema: type[StoryPointEstimateResultDto],
        options: ChatGenerationOptions,
        *,
        repair_model: ChatModel | None = None,
        repair_options: ChatGenerationOptions | None = None,
    ) -> StoryPointEstimateResultDto:
        self.call_count += 1
        return StoryPointEstimateResultDto(
            estimated_points=5,
            reasoning="Touches API, validation, and prompt alignment.",
            confidence="HIGH",
        )


class _StubProviderRegistry:
    def __init__(self, model: ChatModel) -> None:
        self._model = model

    def resolve_chat_model(self, feature: str, tier: str) -> ResolvedChatModel:
        return ResolvedChatModel(
            provider_name="nvidia",
            model_name="fast-model" if tier == "fast" else "reasoning-model",
            model=self._model,
        )


class _StubPromptRegistry:
    def render(self, feature: str, version: str, context: dict[str, object]) -> tuple[str, str, str]:
        return ("system text", "user text", version)


def _request(request_id: str) -> AiExecuteRequest[StoryPointEstimateRequest]:
    return AiExecuteRequest[StoryPointEstimateRequest](
        request_id=request_id,
        feature="story-point-estimate",
        project_id="project-123",
        actor=AiActorDto(user_id="user-1", email="user@example.com"),
        payload=StoryPointEstimateRequest(
            title="Implement story point estimator",
            description="Estimate complexity for a new AI-assisted endpoint.",
            acceptance_criteria="Returns Fibonacci points with reasoning and confidence.",
        ),
    )


def _build_service(model: ChatModel) -> WorkflowService:
    return WorkflowService(
        internal_client=SimpleNamespace(),
        provider_registry=_StubProviderRegistry(model),
        prompt_registry=_StubPromptRegistry(),
        retrieval_service=SimpleNamespace(),
    )


@pytest.fixture(autouse=True)
def _reset_idempotency_context():
    idempotency.set_current_idempotency_key(None)
    yield
    idempotency.set_current_idempotency_key(None)


def test_lookup_returns_none_when_key_missing() -> None:
    session = _session()
    assert idempotency.lookup(session, feature="story-point-estimate", key=None) is None
    assert idempotency.lookup(session, feature="story-point-estimate", key="missing") is None
    session.close()


def test_store_and_lookup_round_trip() -> None:
    session = _session()
    payload = {"hello": "world"}
    idempotency.store(
        session,
        feature="story-point-estimate",
        key="abc",
        response_json=payload,
    )
    assert idempotency.lookup(session, feature="story-point-estimate", key="abc") == payload
    session.close()


def test_lookup_treats_different_feature_as_miss() -> None:
    session = _session()
    idempotency.store(
        session,
        feature="story-point-estimate",
        key="abc",
        response_json={"hello": "world"},
    )
    assert idempotency.lookup(session, feature="chat-respond", key="abc") is None
    session.close()


def test_lookup_treats_expired_record_as_miss() -> None:
    session = _session()
    now = datetime.now(UTC)
    session.add(
        IdempotencyRecord(
            key="abc",
            feature="story-point-estimate",
            response_json={"hello": "world"},
            status_code=200,
            created_at=now - timedelta(seconds=10),
            expires_at=now - timedelta(seconds=1),
        ),
    )
    session.commit()
    assert idempotency.lookup(session, feature="story-point-estimate", key="abc") is None
    session.close()


def test_store_overwrites_existing_record_for_same_key() -> None:
    session = _session()
    idempotency.store(
        session,
        feature="story-point-estimate",
        key="abc",
        response_json={"v": 1},
    )
    idempotency.store(
        session,
        feature="story-point-estimate",
        key="abc",
        response_json={"v": 2},
    )
    rows = session.execute(select(IdempotencyRecord)).scalars().all()
    assert len(rows) == 1
    assert rows[0].response_json == {"v": 2}
    session.close()


def test_execute_short_circuits_on_second_call_with_same_key() -> None:
    session = _session()
    model = _CountingChatModel()
    service = _build_service(model)

    idempotency.set_current_idempotency_key("dedupe-key-1")
    first = service.execute_story_point_estimate(session, _request("req-1"))
    second = service.execute_story_point_estimate(session, _request("req-2"))

    assert model.call_count == 1, "Second call should hit the idempotency cache, not the LLM."
    assert second == first

    runs = session.execute(select(AIRun)).scalars().all()
    assert len(runs) == 1, "Cache hit must skip AIRun creation."

    session.close()


def test_execute_runs_normally_when_no_key_is_set() -> None:
    session = _session()
    model = _CountingChatModel()
    service = _build_service(model)

    service.execute_story_point_estimate(session, _request("req-1"))
    service.execute_story_point_estimate(session, _request("req-2"))

    assert model.call_count == 2
    assert len(session.execute(select(IdempotencyRecord)).scalars().all()) == 0
    session.close()


def test_execute_does_not_store_record_on_failure() -> None:
    session = _session()

    class _FailingModel(ChatModel):
        provider = "nvidia"
        capabilities = ProviderCapabilities(
            supports_chat=True,
            supports_structured_output=True,
            supports_embeddings=False,
            supports_vision=False,
        )

        def generate_text(self, messages, options):  # pragma: no cover
            raise AssertionError("unused")

        def generate_structured(self, messages, schema, options, *, repair_model=None, repair_options=None):
            raise RuntimeError("provider exploded")

    service = _build_service(_FailingModel())

    idempotency.set_current_idempotency_key("fail-key")
    with pytest.raises(Exception):
        service.execute_story_point_estimate(session, _request("req-1"))

    assert session.execute(select(IdempotencyRecord)).scalars().all() == []
    session.close()
