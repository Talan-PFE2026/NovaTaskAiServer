from __future__ import annotations

from types import SimpleNamespace

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.db.models import AIRun, AISuggestion, Base
from app.llm.base import ChatGenerationOptions, ChatModel, PromptMessage, ProviderCapabilities
from app.llm.registry import ResolvedChatModel
from app.schemas.contracts import AiActorDto, AiExecuteRequest, StoryPointEstimateRequest, StoryPointEstimateResultDto
from app.workflows.service import WorkflowService


class _FakeChatModel(ChatModel):
    provider = "nvidia"
    capabilities = ProviderCapabilities(
        supports_chat=True,
        supports_structured_output=True,
        supports_embeddings=False,
        supports_vision=False,
    )

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def generate_text(
        self,
        messages: list[PromptMessage],
        options: ChatGenerationOptions,
    ) -> str:
        raise AssertionError("Story point estimation should use generate_structured directly.")

    def generate_structured(
        self,
        messages: list[PromptMessage],
        schema: type[StoryPointEstimateResultDto],
        options: ChatGenerationOptions,
        *,
        repair_model: ChatModel | None = None,
        repair_options: ChatGenerationOptions | None = None,
    ) -> StoryPointEstimateResultDto:
        self.calls.append(
            {
                "messages": messages,
                "schema": schema,
                "options": options,
                "repair_model": repair_model,
                "repair_options": repair_options,
            }
        )
        return StoryPointEstimateResultDto(
            estimated_points=5,
            reasoning="Touches API, validation, and prompt alignment.",
            confidence="HIGH",
        )


class _FakeProviderRegistry:
    def __init__(self, fast_model: ChatModel, reasoning_model: ChatModel) -> None:
        self.fast_model = fast_model
        self.reasoning_model = reasoning_model
        self.calls: list[tuple[str, str]] = []

    def resolve_chat_model(self, feature: str, tier: str) -> ResolvedChatModel:
        self.calls.append((feature, tier))
        if tier == "reasoning":
            return ResolvedChatModel(
                provider_name="nvidia",
                model_name="reasoning-model",
                model=self.reasoning_model,
            )
        return ResolvedChatModel(
            provider_name="nvidia",
            model_name="fast-model",
            model=self.fast_model,
        )


class _FakePromptRegistry:
    def render(self, feature: str, version: str, context: dict[str, object]) -> tuple[str, str, str]:
        assert feature == "story_point_estimate"
        assert version == "v1"
        story = context["story"]
        assert isinstance(story, dict)
        assert story["title"] == "Implement story point estimator"
        assert context["payload"] == story
        return (
            "Estimate the story and return structured JSON.",
            f"Title: {story['title']}",
            "v1",
        )


def _session() -> Session:
    engine = create_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(engine, tables=[AIRun.__table__, AISuggestion.__table__])
    return Session(engine)


def test_execute_story_point_estimate_uses_structured_generation_and_persists_result() -> None:
    session = _session()
    fast_model = _FakeChatModel()
    reasoning_model = _FakeChatModel()
    provider_registry = _FakeProviderRegistry(fast_model, reasoning_model)
    service = WorkflowService(
        internal_client=SimpleNamespace(),
        provider_registry=provider_registry,
        prompt_registry=_FakePromptRegistry(),
        retrieval_service=SimpleNamespace(),
    )
    request = AiExecuteRequest[StoryPointEstimateRequest](
        request_id="req-story-1",
        feature="story-point-estimate",
        project_id="project-123",
        actor=AiActorDto(user_id="user-1", email="user@example.com"),
        payload=StoryPointEstimateRequest(
            title="Implement story point estimator",
            description="Estimate complexity for a new AI-assisted endpoint.",
            acceptance_criteria="Returns Fibonacci points with reasoning and confidence.",
        ),
    )

    response = service.execute_story_point_estimate(session, request)
    session.commit()

    assert response.feature == "story-point-estimate"
    assert response.status == "READY"
    assert response.provider == "nvidia"
    assert response.model == "fast-model"
    assert response.prompt_version == "v1"
    assert response.result == StoryPointEstimateResultDto(
        estimated_points=5,
        reasoning="Touches API, validation, and prompt alignment.",
        confidence="HIGH",
    )

    assert provider_registry.calls == [
        ("story-point-estimate", "fast"),
        ("story-point-estimate", "fast"),
        ("story-point-estimate", "reasoning"),
    ]
    assert len(fast_model.calls) == 1
    call = fast_model.calls[0]
    assert call["schema"] is StoryPointEstimateResultDto
    assert call["repair_model"] is reasoning_model

    options = call["options"]
    assert isinstance(options, ChatGenerationOptions)
    assert options.model == "fast-model"
    assert options.request_id == "req-story-1"
    assert options.temperature == 0.0
    assert options.max_tokens == 220

    repair_options = call["repair_options"]
    assert isinstance(repair_options, ChatGenerationOptions)
    assert repair_options.model == "reasoning-model"
    assert repair_options.request_id == "req-story-1"

    messages = call["messages"]
    assert messages == [
        PromptMessage(role="system", content="Estimate the story and return structured JSON."),
        PromptMessage(role="user", content="Title: Implement story point estimator"),
    ]

    run = session.execute(select(AIRun)).scalar_one()
    assert run.feature == "story-point-estimate"
    assert run.status == "READY"
    assert run.provider == "nvidia"
    assert run.model == "fast-model"
    assert run.prompt_version == "v1"

    suggestion = session.execute(select(AISuggestion)).scalar_one()
    assert suggestion.feature == "story-point-estimate"
    assert suggestion.entity_type == "STORY"
    assert suggestion.entity_id == "req-story-1"
    assert suggestion.result_json == {
        "estimatedPoints": 5,
        "reasoning": "Touches API, validation, and prompt alignment.",
        "confidence": "HIGH",
    }

    session.close()
