from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.db.models import AIRun, AISuggestion, Base
from app.llm.base import ChatGenerationOptions, ChatModel, PromptMessage, ProviderCapabilities
from app.llm.registry import ResolvedChatModel
from app.schemas.contracts import (
    AiActorDto,
    AiBriefingFocusIssueDto,
    AiBriefingProjectDto,
    AiBriefingTeammateCandidateDto,
    AiBriefingWatchOutDto,
    AiExecuteRequest,
    AiOnboardingContextDto,
    BriefingBulletDto,
    EpicBriefDto,
    OnboardingBriefingDto,
    OnboardingBriefingRequest,
    TeammatePointerDto,
    WatchOutDto,
    YourFocusDto,
)
from app.workflows.service import WorkflowService


class _StubChatModel(ChatModel):
    provider = "ollama"
    capabilities = ProviderCapabilities(
        supports_chat=True,
        supports_structured_output=True,
        supports_embeddings=False,
        supports_vision=False,
    )

    def __init__(self, response: OnboardingBriefingDto) -> None:
        self._response = response
        self.calls: list[dict[str, object]] = []

    def generate_text(self, messages, options):
        raise AssertionError("Briefing should use structured generation.")

    def generate_structured(
        self,
        messages,
        schema,
        options,
        *,
        repair_model=None,
        repair_options=None,
    ):
        self.calls.append({"messages": messages, "schema": schema, "options": options})
        return self._response


class _StubProviderRegistry:
    def __init__(self, fast: ChatModel, reasoning: ChatModel) -> None:
        self._fast = fast
        self._reasoning = reasoning
        self.settings = SimpleNamespace(chat_provider_default="ollama", chat_model_fast="fast-stub")

    def resolve_chat_model(self, feature: str, tier: str) -> ResolvedChatModel:
        if tier == "reasoning":
            return ResolvedChatModel(provider_name="ollama", model_name="reasoning-stub", model=self._reasoning)
        return ResolvedChatModel(provider_name="ollama", model_name="fast-stub", model=self._fast)


class _StubPromptRegistry:
    def render(self, feature, version, context):
        return ("system text", "user text", version)


class _BrokenPromptRegistry:
    def render(self, feature, version, context):
        raise RuntimeError("template unavailable")


class _StubInternalClient:
    def __init__(self, context: AiOnboardingContextDto) -> None:
        self._context = context

    def get_onboarding_context(self, project_id: str, member_id: str, request_id: str | None) -> AiOnboardingContextDto:
        return self._context


def _session() -> Session:
    engine = create_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(engine, tables=[AIRun.__table__, AISuggestion.__table__])
    return Session(engine)


def _request(member_id: str, audience: str = "SELF") -> AiExecuteRequest[OnboardingBriefingRequest]:
    return AiExecuteRequest[OnboardingBriefingRequest](
        request_id="req-briefing-1",
        feature="onboarding-briefing",
        project_id="project-1",
        actor=AiActorDto(user_id="user-1", email="u@example.com"),
        payload=OnboardingBriefingRequest(
            project_id="project-1",
            member_id=member_id,
            audience=audience,
        ),
    )


def _empty_context(member_id: str) -> AiOnboardingContextDto:
    return AiOnboardingContextDto(
        project=AiBriefingProjectDto(id="project-1", name="Empty Project", description=None),
        member_id=member_id,
        member_display_name="Briefed Member",
        member_project_role="CONTRIBUTOR",
        member_skills=[],
        active_sprint=None,
        active_epics=[],
        member_focus=[],
        recent_audit=[],
        top_commenters=[],
        team_pointer_candidates=[],
        project_maturity="EMPTY",
    )


def _briefing(maturity: str = "EMPTY", team_pointers: list[TeammatePointerDto] | None = None) -> OnboardingBriefingDto:
    return OnboardingBriefingDto(
        headline="Welcome",
        project_summary="A short summary.",
        active_sprint=None,
        active_epics=[],
        recent_updates=[],
        your_focus=None,
        team_pointers=team_pointers or [],
        suggested_next_steps=[
            BriefingBulletDto(text="Add the first epic", source="INFERRED"),
        ],
        source_warnings=["Project has no real activity yet."],
        project_maturity=maturity,
        audience="SELF",
        generated_at="",
    )


def test_pydantic_rejects_inferred_in_recent_updates() -> None:
    with pytest.raises(ValidationError) as excinfo:
        OnboardingBriefingDto(
            headline="Welcome",
            project_summary="Summary",
            recent_updates=[BriefingBulletDto(text="Made up", source="INFERRED")],
        )
    assert "INFERRED" in str(excinfo.value)


def test_prompt_context_normalizes_camel_case_contract_keys_for_template() -> None:
    member_id = "member-99"
    context = _empty_context(member_id)
    service = WorkflowService(
        internal_client=_StubInternalClient(context),
        provider_registry=_StubProviderRegistry(_StubChatModel(_briefing()), _StubChatModel(_briefing())),
        prompt_registry=_StubPromptRegistry(),
        retrieval_service=SimpleNamespace(),
    )

    render_context = service._build_prompt_render_context(  # noqa: SLF001 - guard the prompt contract.
        _request(member_id),
        {
            "context": context.as_dict(),
            "audience": "SELF",
            "project_maturity": context.project_maturity,
        },
    )

    assert render_context["context"]["member_display_name"] == "Briefed Member"
    assert "memberDisplayName" not in render_context["context"]


def test_empty_context_returns_setup_oriented_briefing_without_fabrication() -> None:
    session = _session()
    member_id = "member-99"
    context = _empty_context(member_id)
    fast = _StubChatModel(_briefing(maturity="EMPTY"))
    reasoning = _StubChatModel(_briefing(maturity="EMPTY"))
    service = WorkflowService(
        internal_client=_StubInternalClient(context),
        provider_registry=_StubProviderRegistry(fast, reasoning),
        prompt_registry=_StubPromptRegistry(),
        retrieval_service=SimpleNamespace(),
    )

    response = service.execute_onboarding_briefing(session, _request(member_id))
    session.commit()

    assert response.status == "READY"
    result = response.result
    assert result.project_maturity == "EMPTY"
    assert result.active_sprint is None
    assert result.active_epics == []
    assert result.recent_updates == []
    assert result.your_focus is None
    assert result.source_warnings, "EMPTY briefings must surface a warning."
    assert all(step.source == "INFERRED" for step in result.suggested_next_steps)
    assert result.generated_at, "Server should stamp generated_at."

    session.close()


def test_result_transform_overrides_llm_team_pointer_identity_drift() -> None:
    session = _session()
    member_id = "member-1"
    truthful = AiBriefingTeammateCandidateDto(
        user_id="trusted-user-9",
        display_name="Trusted Lead",
        role="MANAGER",
        source="ROLE",
        evidence_label="Project manager",
    )
    context = _empty_context(member_id).model_copy(update={
        "project_maturity": "ACTIVE",
        "team_pointer_candidates": [truthful],
    })

    # The LLM tries to swap the user_id and role for someone else, but keeps the same trusted slot ID.
    drifted_pointer = TeammatePointerDto(
        user_id="trusted-user-9",
        display_name="Hallucinated Person",
        role="CONTRIBUTOR",
        source="EPIC_OWNER",
        reason="Friendly polished reason.",
    )
    fabricated_pointer = TeammatePointerDto(
        user_id="user-not-in-candidates",
        display_name="Imagined Friend",
        role="MANAGER",
        source="ROLE",
        reason="Fabricated.",
    )
    fast = _StubChatModel(_briefing(maturity="ACTIVE", team_pointers=[drifted_pointer, fabricated_pointer]))
    reasoning = _StubChatModel(_briefing(maturity="ACTIVE", team_pointers=[drifted_pointer, fabricated_pointer]))
    service = WorkflowService(
        internal_client=_StubInternalClient(context),
        provider_registry=_StubProviderRegistry(fast, reasoning),
        prompt_registry=_StubPromptRegistry(),
        retrieval_service=SimpleNamespace(),
    )

    response = service.execute_onboarding_briefing(session, _request(member_id))
    session.commit()

    pointers = response.result.team_pointers
    # The fabricated pointer (not in candidates) was dropped.
    assert len(pointers) == 1
    pinned = pointers[0]
    # Identity columns are forced back to the candidate-list truth.
    assert pinned.user_id == "trusted-user-9"
    assert pinned.display_name == "Trusted Lead"
    assert pinned.role == "MANAGER"
    assert pinned.source == "ROLE"
    # Reason is allowed to be the LLM's polished phrasing.
    assert pinned.reason == "Friendly polished reason."

    session.close()


def test_briefing_audience_is_overwritten_from_request() -> None:
    session = _session()
    member_id = "member-2"
    context = _empty_context(member_id).model_copy(update={"project_maturity": "EARLY"})
    # The LLM sets audience=SELF on its own; the workflow should pin it back to ON_BEHALF_OF.
    fast = _StubChatModel(_briefing(maturity="EARLY"))
    reasoning = _StubChatModel(_briefing(maturity="EARLY"))
    service = WorkflowService(
        internal_client=_StubInternalClient(context),
        provider_registry=_StubProviderRegistry(fast, reasoning),
        prompt_registry=_StubPromptRegistry(),
        retrieval_service=SimpleNamespace(),
    )

    response = service.execute_onboarding_briefing(session, _request(member_id, audience="ON_BEHALF_OF"))
    session.commit()

    assert response.result.audience == "ON_BEHALF_OF"
    assert response.result.project_maturity == "EARLY"

    session.close()


def test_source_refs_are_sanitized_against_context() -> None:
    session = _session()
    member_id = "member-3"
    issue = AiBriefingFocusIssueDto(
        issue_id="issue-1",
        title="Grounded task",
        description=None,
        status="TODO",
        priority="HIGH",
        type="TASK",
    )
    context = _empty_context(member_id).model_copy(update={
        "project_maturity": "ACTIVE",
        "member_focus": [issue],
        "watch_outs": [
            AiBriefingWatchOutDto(
                text="One high priority issue needs attention.",
                severity="INFO",
                source="ISSUE",
                source_refs=["issue-1"],
            ),
        ],
    })
    generated = _briefing(maturity="ACTIVE").model_copy(update={
        "recent_updates": [
            BriefingBulletDto(text="Fake issue update", source="ISSUE", source_refs=["made-up"]),
        ],
        "suggested_next_steps": [
            BriefingBulletDto(text="Open the grounded task", source="ISSUE", source_refs=["made-up", "issue-1"]),
        ],
        "watch_outs": [
            WatchOutDto(text="Check the grounded task", severity="INFO", source="ISSUE", source_refs=["made-up", "issue-1"]),
        ],
    })
    fast = _StubChatModel(generated)
    reasoning = _StubChatModel(generated)
    service = WorkflowService(
        internal_client=_StubInternalClient(context),
        provider_registry=_StubProviderRegistry(fast, reasoning),
        prompt_registry=_StubPromptRegistry(),
        retrieval_service=SimpleNamespace(),
    )

    response = service.execute_onboarding_briefing(session, _request(member_id))
    session.commit()

    assert response.result.recent_updates == []
    assert response.result.suggested_next_steps[0].source_refs == ["issue-1"]
    assert response.result.watch_outs[0].source_refs == ["issue-1"]
    assert any("source links were removed" in warning for warning in response.result.source_warnings)

    session.close()


def test_generation_failure_returns_deterministic_fallback() -> None:
    session = _session()
    member_id = "member-4"
    context = _empty_context(member_id)
    fast = _StubChatModel(_briefing(maturity="EMPTY"))
    reasoning = _StubChatModel(_briefing(maturity="EMPTY"))
    service = WorkflowService(
        internal_client=_StubInternalClient(context),
        provider_registry=_StubProviderRegistry(fast, reasoning),
        prompt_registry=_BrokenPromptRegistry(),
        retrieval_service=SimpleNamespace(),
    )

    response = service.execute_onboarding_briefing(session, _request(member_id))
    session.commit()

    assert response.status == "READY"
    assert response.result.headline == "Welcome to Empty Project"
    assert "AI generation failed" in response.warnings[0]
    assert response.result.source_warnings

    session.close()
