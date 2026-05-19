from __future__ import annotations

from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.models import AIRun, AISuggestion, Base, IdempotencyRecord
from app.llm.base import ChatGenerationOptions, ChatModel, PromptMessage, ProviderCapabilities
from app.llm.registry import ResolvedChatModel
from app.schemas.contracts import (
    AiActorDto,
    AiExecuteRequest,
    StoryPointEstimateRequest,
)
from app.workflows.service import WorkflowService


class _ExplodingChatModel(ChatModel):
    provider = "nvidia"
    capabilities = ProviderCapabilities(
        supports_chat=True,
        supports_structured_output=True,
        supports_embeddings=False,
        supports_vision=False,
    )

    def __init__(self, message: str = "provider exploded") -> None:
        self._message = message

    def generate_text(self, messages, options):  # pragma: no cover - unused
        raise AssertionError("Use generate_structured")

    def generate_structured(
        self,
        messages,
        schema,
        options,
        *,
        repair_model=None,
        repair_options=None,
    ):
        raise RuntimeError(self._message)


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


def _shared_engine_session_factory() -> tuple[sessionmaker, object]:
    # StaticPool keeps a single underlying connection so both the request
    # session and the fresh-session audit fallback see the same in-memory DB.
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(
        engine,
        tables=[
            AIRun.__table__,
            AISuggestion.__table__,
            IdempotencyRecord.__table__,
        ],
    )
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    return factory, engine


def _request(request_id: str = "req-failure-1") -> AiExecuteRequest[StoryPointEstimateRequest]:
    return AiExecuteRequest[StoryPointEstimateRequest](
        request_id=request_id,
        feature="story-point-estimate",
        project_id="project-123",
        actor=AiActorDto(user_id="user-1", email="user@example.com"),
        payload=StoryPointEstimateRequest(
            title="Test story",
            description="Description for failure-path coverage.",
            acceptance_criteria="AC.",
        ),
    )


def _build_service(model: ChatModel, session_factory) -> WorkflowService:
    return WorkflowService(
        internal_client=SimpleNamespace(),
        provider_registry=_StubProviderRegistry(model),
        prompt_registry=_StubPromptRegistry(),
        retrieval_service=SimpleNamespace(),
        session_factory=session_factory,
    )


def test_in_session_failure_commit_marks_airun_failed() -> None:
    factory, _engine = _shared_engine_session_factory()
    service = _build_service(_ExplodingChatModel("boom"), factory)
    session = factory()

    with pytest.raises(RuntimeError, match="boom"):
        service.execute_story_point_estimate(session, _request())
    session.close()

    with factory() as verify:
        rows = verify.execute(select(AIRun)).scalars().all()
        assert len(rows) == 1, "Exactly one AIRun audit row should exist."
        row = rows[0]
        assert row.status == "FAILED"
        assert row.feature == "story-point-estimate"
        assert row.provider == "nvidia"
        assert row.error_message == "boom"
        assert row.completed_at is not None


def test_fresh_session_fallback_fires_when_in_session_commit_fails() -> None:
    factory, _engine = _shared_engine_session_factory()
    service = _build_service(_ExplodingChatModel("kapow"), factory)

    # A session that's been closed before the workflow rolls back will fail
    # the in-session FAILED commit, forcing the fresh-session audit fallback
    # via _persist_run_failure.
    session = factory()
    # Pre-create the STARTED row so _execute_structured can find a run_id to
    # rollback. Then close the session so the rollback path fails.
    # Easier: monkeypatch session.commit to raise on the failure path. We do
    # this by wrapping the session.
    original_commit = session.commit
    commit_calls = {"count": 0}

    def _failing_commit():
        commit_calls["count"] += 1
        if commit_calls["count"] == 1:
            # Let the STARTED commit succeed so an AIRun row exists.
            return original_commit()
        # Subsequent commits (the in-session FAILED commit) blow up,
        # forcing the fresh-session fallback.
        raise RuntimeError("session is dead")

    session.commit = _failing_commit  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="kapow"):
        service.execute_story_point_estimate(session, _request())
    session.close()

    # The fresh-session fallback inserts a *separate* FAILED AIRun row.
    # The original STARTED row remains as-is (its in-session FAILED update
    # was rolled back), so we expect at least one FAILED row from the audit.
    with factory() as verify:
        failed = verify.execute(
            select(AIRun).where(AIRun.status == "FAILED")
        ).scalars().all()
        assert len(failed) >= 1, "Fresh-session fallback should have written a FAILED audit row."
        audit = failed[0]
        assert audit.feature == "story-point-estimate"
        assert audit.error_message == "kapow"
        assert audit.provider == "nvidia"


def test_failure_error_message_is_truncated_to_max_chars() -> None:
    factory, _engine = _shared_engine_session_factory()
    long_message = "x" * 5_000
    service = _build_service(_ExplodingChatModel(long_message), factory)
    session = factory()

    with pytest.raises(RuntimeError):
        service.execute_story_point_estimate(session, _request())
    session.close()

    with factory() as verify:
        row = verify.execute(select(AIRun)).scalar_one()
        assert row.status == "FAILED"
        assert row.error_message is not None
        # _MAX_RUN_ERROR_MESSAGE_CHARS is 2000.
        assert len(row.error_message) == WorkflowService._MAX_RUN_ERROR_MESSAGE_CHARS
        assert row.error_message == "x" * WorkflowService._MAX_RUN_ERROR_MESSAGE_CHARS


def test_persist_run_failure_is_a_noop_without_session_factory() -> None:
    # Defensive: _persist_run_failure must silently do nothing when the
    # service was constructed without a session_factory (e.g., test setups).
    service = WorkflowService(
        internal_client=SimpleNamespace(),
        provider_registry=_StubProviderRegistry(_ExplodingChatModel()),
        prompt_registry=_StubPromptRegistry(),
        retrieval_service=SimpleNamespace(),
        session_factory=None,
    )
    service._persist_run_failure(  # noqa: SLF001 - guards an internal contract
        feature="story-point-estimate",
        project_id="project-1",
        actor_id="user-1",
        provider="nvidia",
        model="fast-model",
        prompt_version="v1",
        error=RuntimeError("ignored"),
    )
