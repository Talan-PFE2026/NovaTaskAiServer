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
    AiBriefingEpicDto,
    AiBriefingFocusIssueDto,
    AiBriefingProjectDto,
    AiBriefingQuickWinDto,
    AiBriefingTeammateCandidateDto,
    AiBriefingWatchOutDto,
    AiExecuteRequest,
    AiOnboardingContextDto,
    BriefingBulletDto,
    ChecklistItemDto,
    EpicBriefDto,
    OnboardingBriefingDto,
    OnboardingBriefingLlmDto,
    OnboardingBriefingRequest,
    QuickWinDto,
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

    def __init__(self, response: OnboardingBriefingLlmDto) -> None:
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


def _request(member_id: str) -> AiExecuteRequest[OnboardingBriefingRequest]:
    return AiExecuteRequest[OnboardingBriefingRequest](
        request_id="req-briefing-1",
        feature="onboarding-briefing",
        project_id="project-1",
        actor=AiActorDto(user_id="user-1", email="u@example.com"),
        payload=OnboardingBriefingRequest(
            project_id="project-1",
            member_id=member_id,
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


def _briefing(
    maturity: str = "EMPTY",
    team_pointers: list[TeammatePointerDto] | None = None,
    quick_wins: list[QuickWinDto] | None = None,
) -> OnboardingBriefingLlmDto:
    # `maturity` is preserved on the public DTO assembled by the workflow; the LLM contract no
    # longer carries project_maturity, so we ignore the argument here aside from upstream callers
    # that only use it to thread context through stubs.
    del maturity
    return OnboardingBriefingLlmDto(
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
        quick_wins=quick_wins or [],
        source_warnings=["Project has no real activity yet."],
    )


def test_pydantic_rejects_inferred_in_recent_updates() -> None:
    with pytest.raises(ValidationError) as excinfo:
        OnboardingBriefingLlmDto(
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


def test_suggested_next_steps_are_suppressed_when_checklist_exists() -> None:
    session = _session()
    member_id = "member-checklist"
    context = _empty_context(member_id).model_copy(update={
        "project_maturity": "EARLY",
        "checklist_seed": [
            ChecklistItemDto(
                id="first-epic",
                label="Review the first epic",
                deep_link="/projects/project-1/epics",
                kind="EPIC",
            )
        ],
    })
    fast = _StubChatModel(_briefing(maturity="EARLY"))
    reasoning = _StubChatModel(_briefing(maturity="EARLY"))
    service = WorkflowService(
        internal_client=_StubInternalClient(context),
        provider_registry=_StubProviderRegistry(fast, reasoning),
        prompt_registry=_StubPromptRegistry(),
        retrieval_service=SimpleNamespace(),
    )

    response = service.execute_onboarding_briefing(session, _request(member_id))
    session.commit()

    assert response.result.checklist
    assert response.result.suggested_next_steps == []

    session.close()


def test_active_epic_reasons_replace_issue_count_summaries() -> None:
    session = _session()
    member_id = "member-epic"
    context = _empty_context(member_id).model_copy(update={
        "project_maturity": "ACTIVE",
        "active_epics": [
            AiBriefingEpicDto(
                id="epic-1",
                title="Checkout recovery",
                status="IN_PROGRESS",
                open_issue_count=3,
                assignee_display_name="Amina Lead",
            )
        ],
    })
    generated = _briefing(maturity="ACTIVE").model_copy(update={
        "active_epics": [
            EpicBriefDto(
                id="epic-1",
                title="Wrong title",
                status="DONE",
                why_it_matters="3 open issues in this epic",
            )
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

    epic = response.result.active_epics[0]
    assert epic.title == "Checkout recovery"
    assert epic.status == "IN_PROGRESS"
    assert "open issue" not in epic.why_it_matters.lower()
    assert "Amina Lead" in epic.why_it_matters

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


def test_quick_wins_invented_by_llm_are_dropped_and_identity_locked() -> None:
    session = _session()
    member_id = "member-quick-win"
    truthful_quick_win = AiBriefingQuickWinDto(
        issue_id="issue-quick-1",
        title="Wire up retry banner",
        type="TASK",
        priority="MEDIUM",
        status="TODO",
        story_points=2,
        effort_label="Small",
        epic_id=None,
        epic_title="Onboarding polish",
    )
    context = _empty_context(member_id).model_copy(update={
        "project_maturity": "ACTIVE",
        "quick_wins": [truthful_quick_win],
    })

    drifted_quick_win = QuickWinDto(
        issue_id="issue-quick-1",
        title="Hallucinated title",
        type="BUG",
        priority="HIGHEST",
        story_points=99,
        effort_label="Mega",
        epic_title="Made up epic",
        why_pick_it="Because the LLM said so.",
    )
    fabricated_quick_win = QuickWinDto(
        issue_id="issue-not-in-candidates",
        title="Invented",
        type="TASK",
        priority="LOW",
        story_points=1,
        effort_label="Tiny",
        epic_title=None,
        why_pick_it="Made up.",
    )
    fast = _StubChatModel(_briefing(maturity="ACTIVE", quick_wins=[drifted_quick_win, fabricated_quick_win]))
    reasoning = _StubChatModel(_briefing(maturity="ACTIVE", quick_wins=[drifted_quick_win, fabricated_quick_win]))
    service = WorkflowService(
        internal_client=_StubInternalClient(context),
        provider_registry=_StubProviderRegistry(fast, reasoning),
        prompt_registry=_StubPromptRegistry(),
        retrieval_service=SimpleNamespace(),
    )

    response = service.execute_onboarding_briefing(session, _request(member_id))
    session.commit()

    quick_wins = response.result.quick_wins
    # Fabricated quick win (issue_id not in context) was dropped.
    assert len(quick_wins) == 1
    pinned = quick_wins[0]
    # Identity columns are forced back to the candidate-list truth.
    assert pinned.issue_id == "issue-quick-1"
    assert pinned.title == "Wire up retry banner"
    assert pinned.type == "TASK"
    assert pinned.priority == "MEDIUM"
    assert pinned.story_points == 2
    assert pinned.effort_label == "Small"
    assert pinned.epic_title == "Onboarding polish"
    # The narrative reason is allowed to be the LLM's polished phrasing.
    assert pinned.why_pick_it == "Because the LLM said so."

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
        "project_maturity": "EARLY",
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


def test_generation_failure_propagates_error() -> None:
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

    with pytest.raises(RuntimeError, match="template unavailable"):
        service.execute_onboarding_briefing(session, _request(member_id))

    session.close()
