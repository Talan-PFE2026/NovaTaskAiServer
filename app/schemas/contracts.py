from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any, Generic, Literal, TypeVar
from uuid import uuid4

from pydantic import AliasChoices, ConfigDict, Field, field_validator, model_validator

from app.schemas.base import NovaTaskBaseModel

FeatureName = Literal[
    "chat-respond",
    "plan-generate",
    "plan-revise",
    "issue-summary",
    "comment-summary",
    "discussion-summary",
    "semantic-search",
    "assignment-suggest",
    "intake-triage",
    "intake-form-draft",
    "sprint-summary",
    "sprint-report",
    "project-draft",
    "project-copilot",
    "issue-draft",
    "story-point-estimate",
    "estimate-story-points",
    "suggest-sprint-scope",
    "developer-overload-explain",
    "sprint-overload-explain",
    "onboarding-briefing",
]
ProviderName = Literal["ollama", "nvidia", "groq", "cloudflare"]


def _draft_client_id(prefix: str) -> str:
    return f"{prefix}-{uuid4().hex[:10]}"


class AiActorDto(NovaTaskBaseModel):
    user_id: str
    email: str
    display_name: str | None = None
    global_role: str | None = None
    project_role: str | None = None


PayloadT = TypeVar("PayloadT")
ResultT = TypeVar("ResultT")


class AiExecuteRequest(NovaTaskBaseModel, Generic[PayloadT]):
    request_id: str
    feature: FeatureName
    project_id: str | None = None
    actor: AiActorDto
    payload: PayloadT
    context_hints: dict[str, str] | None = None


class AiExecuteResponse(NovaTaskBaseModel, Generic[ResultT]):
    suggestion_id: str
    feature: FeatureName
    status: Literal["READY", "FAILED"]
    provider: ProviderName
    model: str
    prompt_version: str
    warnings: list[str] = Field(default_factory=list)
    result: ResultT


class OperationAcceptedDto(NovaTaskBaseModel):
    status: Literal["QUEUED"]
    message: str


class AiApplyMetadataDto(NovaTaskBaseModel):
    suggestion_id: str
    provider: str
    model: str
    prompt_version: str
    accepted_by_user_id: str


class PlannerAttachmentDto(NovaTaskBaseModel):
    name: str
    mime_type: str | None = None
    file_size: int | None = None
    extracted_text: str | None = None
    extraction_status: Literal["TEXT_EXTRACTED", "METADATA_ONLY"] = "METADATA_ONLY"


class DraftProjectRequest(NovaTaskBaseModel):
    prompt: str


class ProjectCopilotConversationTurnDto(NovaTaskBaseModel):
    role: Literal["USER", "ASSISTANT"]
    content: str


class ProjectCopilotAttachmentDto(NovaTaskBaseModel):
    name: str
    mime_type: str | None = None
    file_size: int | None = None
    extracted_text: str | None = None
    extraction_status: Literal["TEXT_EXTRACTED", "METADATA_ONLY"] = "METADATA_ONLY"


class ProjectCopilotChatRequest(NovaTaskBaseModel):
    mode: Literal["ASK", "AGENT"]
    message: str
    conversation: list[ProjectCopilotConversationTurnDto] = Field(default_factory=list)
    attachments: list[ProjectCopilotAttachmentDto] = Field(default_factory=list)


class DraftIssueRequest(NovaTaskBaseModel):
    prompt: str
    parent_issue_id: str | None = None
    epic_id: str | None = None
    sprint_id: str | None = None


class AssignmentSuggestionRequest(NovaTaskBaseModel):
    issue_id: str


class SprintSummaryRequest(NovaTaskBaseModel):
    sprint_id: str | None = None
    audience: Literal["TEAM", "MANAGER"]


class SprintReportMemberMetricDto(NovaTaskBaseModel):
    user_id: str
    display_name: str
    completed_issues: int | None = None
    carried_over_issues: int | None = None
    completed_story_points: int | None = None
    carried_over_story_points: int | None = None


class SprintReportMetricsDto(NovaTaskBaseModel):
    total_issues: int | None = None
    completed_issues: int | None = None
    carried_over_issues: int | None = None
    completion_rate: Decimal | None = None
    planned_story_points: int | None = None
    completed_story_points: int | None = None
    carried_over_story_points: int | None = None
    story_points_completion_rate: Decimal | None = None
    total_estimated_minutes: int | None = None
    total_logged_minutes: int | None = None
    blocked_issue_count: int | None = None
    high_priority_carry_over_count: int | None = None
    unique_assignee_count: int | None = None
    carried_over_issue_titles: list[str] = Field(default_factory=list)
    member_summaries: list[SprintReportMemberMetricDto] = Field(default_factory=list)


class SprintReportRequest(NovaTaskBaseModel):
    sprint_id: str | None = None
    metrics: SprintReportMetricsDto


class IntakeTriageRequest(NovaTaskBaseModel):
    submission_id: str | None = None


class IssueEstimateInput(NovaTaskBaseModel):
    id: str
    title: str
    description: str | None = None
    type: str


class EstimateSimilarIssue(NovaTaskBaseModel):
    id: str
    title: str
    story_points: int | None = None
    status: str | None = None
    sprint_name: str | None = None
    similarity: float | None = None
    why_similar: str = ""


class EstimateSignals(NovaTaskBaseModel):
    comparable_count: int = 0
    history_coverage: str = "NONE"
    used_fallback_scale: bool = False


class IssueEstimate(NovaTaskBaseModel):
    id: str
    story_points: int | None = None
    reasoning: str = ""
    confidence: Literal["LOW", "MEDIUM", "HIGH"] = "LOW"
    similar_issues: list[EstimateSimilarIssue] = Field(default_factory=list)
    signals: EstimateSignals = Field(default_factory=EstimateSignals)


class EstimatePointsRequest(NovaTaskBaseModel):
    issues: list[IssueEstimateInput]
    estimate_history: list[dict[str, Any]] = Field(default_factory=list)


class EstimatePointsResultDto(NovaTaskBaseModel):
    estimates: list[IssueEstimate]


class SuggestSprintScopeRequest(NovaTaskBaseModel):
    sprint_id: str | None = None
    sprint_goal: str | None = None
    capacity_target: int
    current_points: int = 0
    velocity_history: list[dict[str, Any]] = Field(default_factory=list)
    candidates: list[dict[str, Any]] = Field(default_factory=list)
    member_load: list[dict[str, Any]] = Field(default_factory=list)
    deterministic_warnings: list[str] = Field(default_factory=list)


class ScopeCandidate(NovaTaskBaseModel):
    issue_id: str
    title: str | None = None
    story_points: int | None = None
    rank: int
    reasoning: str
    already_estimated: bool = False
    deterministic_signals: list[str] = Field(default_factory=list)
    fit: dict[str, int] | None = None
    blocked_by: list[str] = Field(default_factory=list)
    unblocks: list[str] = Field(default_factory=list)
    selection_source: Literal["DETERMINISTIC_AND_LLM", "DETERMINISTIC_FALLBACK"] = "DETERMINISTIC_AND_LLM"

    @field_validator("deterministic_signals", "blocked_by", "unblocks", mode="before")
    @classmethod
    def null_list_fields_default_to_empty(cls, value: Any) -> Any:
        return [] if value is None else value


class SuggestSprintScopeResultDto(NovaTaskBaseModel):
    headline: str
    suggestions: list[ScopeCandidate]
    projected_points: int
    warnings: list[str] = Field(default_factory=list)


class IssueSummaryRequest(NovaTaskBaseModel):
    issue_id: str | None = None
    include_attachments: bool = False


class ChatConversationTurnDto(NovaTaskBaseModel):
    role: Literal["USER", "ASSISTANT", "SYSTEM"]
    content: str


class ChatRespondRequest(NovaTaskBaseModel):
    message: str
    conversation: list[ChatConversationTurnDto] = Field(default_factory=list)
    attachments: list[PlannerAttachmentDto] = Field(default_factory=list)
    current_draft: BacklogPlanDraftDto | None = None
    mode: Literal["ASK", "AGENT"] = "AGENT"
    intent: Literal[
        "CLARIFY_REQUIREMENTS",
        "NO_PROPOSAL",
        "CREATE_SPRINT",
        "CREATE_EPIC",
        "CREATE_TASK",
        "CREATE_SUBTASK",
        "FULL_PLAN",
        "REVISE_PROPOSAL",
    ] | None = None


class SearchQueryRequest(NovaTaskBaseModel):
    query: str
    limit: int | None = None


class PlanGenerateRequest(NovaTaskBaseModel):
    prompt: str
    attachments: list[PlannerAttachmentDto] = Field(default_factory=list)


class BacklogPlanSprintDraftDto(NovaTaskBaseModel):
    operation: Literal["CREATE", "UPDATE"] = "CREATE"
    target_id: str | None = None
    name: str
    goal: str | None = None
    start_date: str | None = None
    end_date: str | None = None


class BacklogPlanIssueDraftDto(NovaTaskBaseModel):
    client_id: str
    operation: Literal["CREATE", "UPDATE"] = "CREATE"
    target_id: str | None = None
    title: str
    description: str | None = None
    type: Literal["TASK", "STORY", "BUG", "SUBTASK"] = "TASK"
    priority: str = "MEDIUM"
    story_points: int | None = None
    acceptance_criteria: list[str] = Field(default_factory=list)
    subtasks: list["BacklogPlanIssueDraftDto"] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def ensure_generated_client_id(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        data = dict(value)
        if not data.get("clientId") and not data.get("client_id"):
            data["clientId"] = _draft_client_id("issue")
        return data


class BacklogPlanEpicDraftDto(NovaTaskBaseModel):
    client_id: str
    operation: Literal["CREATE", "UPDATE"] = "CREATE"
    target_id: str | None = None
    title: str
    description: str | None = None
    issues: list[BacklogPlanIssueDraftDto] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def ensure_generated_client_id(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        data = dict(value)
        if not data.get("clientId") and not data.get("client_id"):
            data["clientId"] = _draft_client_id("epic")
        return data


class BacklogPlanDraftDto(NovaTaskBaseModel):
    summary: str
    sprint: BacklogPlanSprintDraftDto | None = None
    epics: list[BacklogPlanEpicDraftDto] = Field(default_factory=list)
    backlog_items: list[BacklogPlanIssueDraftDto] = Field(default_factory=list)


class PlanReviseRequest(NovaTaskBaseModel):
    feedback: str
    current_draft: BacklogPlanDraftDto


class ChatIntentDto(NovaTaskBaseModel):
    intent: Literal[
        "CREATE_SPRINT",
        "CREATE_EPIC",
        "CREATE_TASK",
        "CREATE_SUBTASK",
        "CREATE_FULL_PLAN",
        "REVISE_DRAFT",
        "ANSWER",
        "OFF_TOPIC",
    ]
    rationale: str | None = None


class BacklogPlanIssueListDto(NovaTaskBaseModel):
    issues: list[BacklogPlanIssueDraftDto] = Field(default_factory=list)


class BacklogPlanSubtaskListDto(NovaTaskBaseModel):
    subtasks: list[BacklogPlanIssueDraftDto] = Field(default_factory=list)


class ChatRespondDto(NovaTaskBaseModel):
    intent: Literal[
        "CREATE_SPRINT",
        "CREATE_EPIC",
        "CREATE_TASK",
        "CREATE_SUBTASK",
        "CREATE_FULL_PLAN",
        "REVISE_DRAFT",
        "ANSWER",
        "OFF_TOPIC",
    ]
    reply: str
    follow_up_questions: list[str] = Field(default_factory=list)
    proposal: BacklogPlanDraftDto | None = None
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def ensure_reply_text(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value

        data = dict(value)
        if data.get("reply") is None:
            if data.get("proposal") is not None:
                data["reply"] = "I prepared a structured backlog proposal for review."
            else:
                data["reply"] = "I reviewed the request and I can keep iterating with you."
        return data


class ProjectEpicDraftDto(NovaTaskBaseModel):
    title: str
    description: str | None = None


class ProjectSprintDraftDto(NovaTaskBaseModel):
    name: str
    goal: str | None = None
    start_date: str | None = None
    end_date: str | None = None


class TaskTemplateSubtaskDraftDto(NovaTaskBaseModel):
    title: str
    description: str | None = None
    priority: str | None = None


class TaskTemplateDraftDto(NovaTaskBaseModel):
    name: str
    description: str | None = None
    issue_type: str
    acceptance_criteria: list[str] = Field(default_factory=list)
    subtasks: list[TaskTemplateSubtaskDraftDto] = Field(default_factory=list)


class ProjectDraftDto(NovaTaskBaseModel):
    name: str
    description: str | None = None
    suggested_epics: list[ProjectEpicDraftDto] = Field(default_factory=list)
    suggested_sprint: ProjectSprintDraftDto | None = None
    suggested_templates: list[TaskTemplateDraftDto] = Field(default_factory=list)


class ProjectCopilotReferencedFileDto(NovaTaskBaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    mime_type: str | None = None
    extraction_status: Literal["TEXT_EXTRACTED", "METADATA_ONLY"] = "METADATA_ONLY"


class ProjectCopilotProjectUpdateDto(NovaTaskBaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = None
    description: str | None = None
    reasoning: str | None = None


class ProjectCopilotEpicCreateDto(NovaTaskBaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str
    description: str | None = None
    reasoning: str | None = None
    issues: list["ProjectCopilotIssueCreateDto"] = Field(default_factory=list)


class ProjectCopilotIssueCreateDto(NovaTaskBaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str
    description: str | None = None
    type: str = "TASK"
    priority: str = "MEDIUM"
    story_points: int | None = None
    reasoning: str | None = None


class ProjectCopilotSprintCreateDto(NovaTaskBaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    goal: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    reasoning: str | None = None


class ProjectCopilotProposalDto(NovaTaskBaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    type: Literal["UPDATE_PROJECT", "CREATE_EPIC", "CREATE_SPRINT"]
    title: str
    summary: str
    project_update: ProjectCopilotProjectUpdateDto | None = None
    epic_create: ProjectCopilotEpicCreateDto | None = None
    sprint_create: ProjectCopilotSprintCreateDto | None = None


class ProjectCopilotResponseDto(NovaTaskBaseModel):
    model_config = ConfigDict(extra="ignore")

    mode: Literal["ASK", "AGENT"]
    reply: str = ""
    warnings: list[str] = Field(default_factory=list)
    referenced_files: list[ProjectCopilotReferencedFileDto] = Field(default_factory=list)
    proposals: list[ProjectCopilotProposalDto] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def ensure_reply_text(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value

        data = dict(value)
        if data.get("reply") is None:
            proposals = data.get("proposals") or []
            mode = data.get("mode")
            if proposals:
                data["reply"] = "I prepared reviewable project suggestions based on the current context."
            elif mode == "ASK":
                data["reply"] = "I reviewed the project context and I am ready to keep iterating with you."
            else:
                data["reply"] = "I reviewed the project context."
        return data


class IssueSubtaskDraftDto(NovaTaskBaseModel):
    title: str
    description: str | None = None
    priority: str | None = None


class IssueDraftDto(NovaTaskBaseModel):
    title: str
    description: str | None = None
    type: str
    priority: str
    story_points: int | None = None
    original_estimate_minutes: int | None = None
    epic_id: str | None = None
    sprint_id: str | None = None
    label_names: list[str] = Field(default_factory=list)
    acceptance_criteria: list[str] = Field(default_factory=list)
    subtasks: list[IssueSubtaskDraftDto] = Field(default_factory=list)


class AssignmentCandidateDto(NovaTaskBaseModel):
    user_id: str
    display_name: str
    score: Decimal
    reasoning: str
    matched_skills: list[str] = Field(default_factory=list)
    project_role: str | None = None
    open_issue_count: int | None = None
    active_sprint_issue_count: int | None = None
    availability_label: str | None = None

    @field_validator("score")
    @classmethod
    def clamp_score(cls, value: Decimal) -> Decimal:
        return max(Decimal("0"), min(Decimal("100"), value))


class AssignmentSuggestionResultDto(NovaTaskBaseModel):
    issue_id: str
    headline: str | None = None
    summary: str | None = None
    recommended_user_id: str | None = None
    required_skills: list[str] = Field(default_factory=list)
    suggestions: list[AssignmentCandidateDto] = Field(default_factory=list)


class SprintSummaryDto(NovaTaskBaseModel):
    sprint_id: str
    audience: Literal["TEAM", "MANAGER"]
    headline: str
    summary: str
    completed_highlights: list[str] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    next_actions: list[str] = Field(default_factory=list)


class SprintReportNarrativeDto(NovaTaskBaseModel):
    headline: str
    executive_summary: str
    delivery_highlights: list[str] = Field(default_factory=list)
    blockers_and_risks: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


# ──────────────────────────────────────────────────────────────────────────
# Onboarding briefing
# ──────────────────────────────────────────────────────────────────────────


BriefingBulletSource = Literal["SPRINT", "EPIC", "ISSUE", "AUDIT", "COMMENT", "INFERRED"]
TeammatePointerSource = Literal["ROLE", "EPIC_OWNER", "ASSIGNEE", "RECENT_COMMENTER", "SKILL_MATCH"]
ProjectMaturity = Literal["EMPTY", "EARLY", "ACTIVE"]
WatchOutSeverity = Literal["INFO", "WARNING", "CRITICAL"]
GlossaryEntryKind = Literal["LABEL", "EPIC"]
KeyResourceKind = Literal["BOARD", "BACKLOG", "SPRINTS", "PLANNER", "COPILOT", "MEMBERS", "INTAKE"]
ChecklistItemKind = Literal["SPRINT", "EPIC", "QUICK_WIN", "TEAMMATE", "COPILOT", "BACKLOG"]


class OnboardingBriefingRequest(NovaTaskBaseModel):
    project_id: str | None = None
    member_id: str


class BriefingBulletDto(NovaTaskBaseModel):
    text: str
    source: BriefingBulletSource
    source_refs: list[str] = Field(default_factory=list)


class TeammatePointerDto(NovaTaskBaseModel):
    user_id: str
    display_name: str
    role: str
    source: TeammatePointerSource
    reason: str


class WatchOutDto(NovaTaskBaseModel):
    text: str
    severity: WatchOutSeverity = "INFO"
    source: BriefingBulletSource
    source_refs: list[str] = Field(default_factory=list)


class YourFocusDto(NovaTaskBaseModel):
    open_issue_ids: list[str] = Field(default_factory=list)
    suggested_first_steps: list[BriefingBulletDto] = Field(default_factory=list)


class SprintBriefDto(NovaTaskBaseModel):
    id: str
    name: str
    goal: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    completion_pct: float | None = None


class EpicBriefDto(NovaTaskBaseModel):
    id: str
    title: str
    status: str
    why_it_matters: str


class QuickWinDto(NovaTaskBaseModel):
    issue_id: str
    title: str
    type: str
    priority: str
    story_points: int | None = None
    effort_label: str | None = None
    epic_title: str | None = None
    why_pick_it: str


class SprintCadenceDto(NovaTaskBaseModel):
    days_remaining: int | None = None
    sprint_length_days: int | None = None
    recent_velocities: list[int] = Field(default_factory=list)
    average_velocity: float | None = None


class SkillAlignmentDto(NovaTaskBaseModel):
    matching_skills: list[str] = Field(default_factory=list)
    suggested_skills: list[str] = Field(default_factory=list)


class GlossaryEntryDto(NovaTaskBaseModel):
    term: str
    kind: GlossaryEntryKind
    definition: str


class KeyResourceDto(NovaTaskBaseModel):
    label: str
    deep_link: str
    description: str
    kind: KeyResourceKind


class ChecklistItemDto(NovaTaskBaseModel):
    id: str
    label: str
    deep_link: str
    kind: ChecklistItemKind


class OnboardingBriefingLlmDto(NovaTaskBaseModel):
    """Slim contract for the LLM call. The five deterministic fields
    (sprint_cadence, skill_alignment, glossary, key_resources, checklist) are
    server-filled and intentionally absent here so the model has fewer fields
    to keep consistent in a single JSON response."""

    headline: str
    project_summary: str
    active_sprint: SprintBriefDto | None = None
    active_epics: list[EpicBriefDto] = Field(default_factory=list)
    recent_updates: list[BriefingBulletDto] = Field(default_factory=list)
    your_focus: YourFocusDto | None = None
    watch_outs: list[WatchOutDto] = Field(default_factory=list)
    team_pointers: list[TeammatePointerDto] = Field(default_factory=list)
    suggested_next_steps: list[BriefingBulletDto] = Field(default_factory=list)
    quick_wins: list[QuickWinDto] = Field(default_factory=list)
    source_warnings: list[str] = Field(default_factory=list)

    @field_validator("recent_updates")
    @classmethod
    def reject_inferred_recent_updates(cls, value: list[BriefingBulletDto]) -> list[BriefingBulletDto]:
        for bullet in value:
            if bullet.source == "INFERRED":
                raise ValueError("recent_updates bullets must not use the INFERRED source.")
        return value

    @field_validator(
        "active_epics",
        "recent_updates",
        "watch_outs",
        "team_pointers",
        "suggested_next_steps",
        "quick_wins",
        "source_warnings",
        mode="before",
    )
    @classmethod
    def _coerce_null_lists(cls, value: Any) -> Any:
        # Some models emit `null` instead of `[]` for empty lists.
        return [] if value is None else value


class OnboardingBriefingDto(NovaTaskBaseModel):
    headline: str
    project_summary: str
    active_sprint: SprintBriefDto | None = None
    active_epics: list[EpicBriefDto] = Field(default_factory=list)
    recent_updates: list[BriefingBulletDto] = Field(default_factory=list)
    your_focus: YourFocusDto | None = None
    watch_outs: list[WatchOutDto] = Field(default_factory=list)
    team_pointers: list[TeammatePointerDto] = Field(default_factory=list)
    suggested_next_steps: list[BriefingBulletDto] = Field(default_factory=list)
    quick_wins: list[QuickWinDto] = Field(default_factory=list)
    sprint_cadence: SprintCadenceDto | None = None
    skill_alignment: SkillAlignmentDto | None = None
    glossary: list[GlossaryEntryDto] = Field(default_factory=list)
    key_resources: list[KeyResourceDto] = Field(default_factory=list)
    checklist: list[ChecklistItemDto] = Field(default_factory=list)
    source_warnings: list[str] = Field(default_factory=list)
    project_maturity: ProjectMaturity = "EMPTY"
    generated_at: str = ""


class AiBriefingProjectDto(NovaTaskBaseModel):
    id: str
    name: str
    description: str | None = None


class AiBriefingSprintDto(NovaTaskBaseModel):
    id: str
    name: str
    goal: str | None = None
    status: str
    start_date: str | None = None
    end_date: str | None = None
    total_issue_count: int = 0
    done_issue_count: int = 0
    completion_pct: float | None = None


class AiBriefingEpicDto(NovaTaskBaseModel):
    id: str
    title: str
    description: str | None = None
    status: str
    total_issue_count: int = 0
    open_issue_count: int = 0
    assignee_id: str | None = None
    assignee_display_name: str | None = None


class AiBriefingFocusIssueDto(NovaTaskBaseModel):
    issue_id: str
    title: str
    description: str | None = None
    status: str
    priority: str
    type: str
    epic_id: str | None = None
    epic_title: str | None = None
    sprint_id: str | None = None
    due_date: str | None = None
    story_points: int | None = None


class AiBriefingAuditEntryDto(NovaTaskBaseModel):
    audit_id: str
    action: str
    entity_type: str
    entity_id: str
    entity_title: str | None = None
    field: str | None = None
    old_value: str | None = None
    new_value: str | None = None
    actor_id: str | None = None
    actor_display_name: str | None = None
    timestamp: datetime | None = None


class AiBriefingTopCommenterDto(NovaTaskBaseModel):
    user_id: str
    display_name: str | None = None
    comment_count: int = 0


class AiBriefingTeammateCandidateDto(NovaTaskBaseModel):
    user_id: str
    display_name: str | None = None
    role: str
    source: TeammatePointerSource
    evidence_label: str


class AiBriefingWatchOutDto(NovaTaskBaseModel):
    text: str
    severity: WatchOutSeverity = "INFO"
    source: BriefingBulletSource
    source_refs: list[str] = Field(default_factory=list)


class AiBriefingQuickWinDto(NovaTaskBaseModel):
    issue_id: str
    title: str
    type: str
    priority: str
    status: str
    story_points: int | None = None
    effort_label: str | None = None
    epic_id: str | None = None
    epic_title: str | None = None


class AiBriefingSprintCadenceDto(NovaTaskBaseModel):
    days_remaining: int | None = None
    sprint_length_days: int | None = None
    recent_velocities: list[int] = Field(default_factory=list)
    average_velocity: float | None = None


class AiBriefingSkillAlignmentDto(NovaTaskBaseModel):
    matching_skills: list[str] = Field(default_factory=list)
    suggested_skills: list[str] = Field(default_factory=list)


class AiBriefingGlossaryEntryDto(NovaTaskBaseModel):
    term: str
    kind: GlossaryEntryKind
    definition: str


class AiBriefingKeyResourceDto(NovaTaskBaseModel):
    label: str
    deep_link: str
    description: str
    kind: KeyResourceKind


class AiBriefingChecklistItemDto(NovaTaskBaseModel):
    id: str
    label: str
    deep_link: str
    kind: ChecklistItemKind


class AiOnboardingContextDto(NovaTaskBaseModel):
    project: AiBriefingProjectDto
    member_id: str
    member_display_name: str | None = None
    member_project_role: str
    member_skills: list[str] = Field(default_factory=list)
    active_sprint: AiBriefingSprintDto | None = None
    active_epics: list[AiBriefingEpicDto] = Field(default_factory=list)
    member_focus: list[AiBriefingFocusIssueDto] = Field(default_factory=list)
    recent_audit: list[AiBriefingAuditEntryDto] = Field(default_factory=list)
    top_commenters: list[AiBriefingTopCommenterDto] = Field(default_factory=list)
    team_pointer_candidates: list[AiBriefingTeammateCandidateDto] = Field(default_factory=list)
    watch_outs: list[AiBriefingWatchOutDto] = Field(default_factory=list)
    quick_wins: list[AiBriefingQuickWinDto] = Field(default_factory=list)
    sprint_cadence: AiBriefingSprintCadenceDto | None = None
    skill_alignment: AiBriefingSkillAlignmentDto | None = None
    glossary: list[AiBriefingGlossaryEntryDto] = Field(default_factory=list)
    key_resources: list[AiBriefingKeyResourceDto] = Field(default_factory=list)
    checklist_seed: list[AiBriefingChecklistItemDto] = Field(default_factory=list)
    project_maturity: ProjectMaturity = "EMPTY"


class IntakeFormDraftFieldDto(NovaTaskBaseModel):
    field_key: str
    label: str
    type: str
    required: bool | None = None
    placeholder: str | None = None
    help_text: str | None = None
    options: list[str] = Field(default_factory=list)


class IntakeFormDraftRuleDto(NovaTaskBaseModel):
    field_key: str
    match_value: str | None = None
    assignee_id: str | None = None
    assignee_display_name: str | None = None
    reasoning: str | None = None


class IntakeFormDraftDto(NovaTaskBaseModel):
    name: str
    description: str | None = None
    title_field_key: str | None = None
    fields: list[IntakeFormDraftFieldDto] = Field(default_factory=list)
    assignment_rules: list[IntakeFormDraftRuleDto] = Field(default_factory=list)
    rationale: str | None = None


class IntakeFormDraftRequest(NovaTaskBaseModel):
    prompt: str


class IntakeTriageDto(NovaTaskBaseModel):
    submission_id: str
    headline: str | None = None
    summary: str | None = None
    recommended_action: str | None = None
    suggested_title: str
    suggested_description: str
    suggested_priority: str
    suggested_type: str
    suggested_label_names: list[str] = Field(default_factory=list)
    suggested_epic_id: str | None = None
    suggested_assignee_id: str | None = None
    missing_information: list[str] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)
    similar_items: list[Any] = Field(default_factory=list)
    reasoning: str


class IssueSummaryDto(NovaTaskBaseModel):
    issue_id: str
    headline: str
    summary: str
    key_points: list[str] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)
    next_actions: list[str] = Field(default_factory=list)


class DiscussionSummaryDto(NovaTaskBaseModel):
    issue_id: str
    headline: str
    summary: str
    decisions: list[str] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)
    next_actions: list[str] = Field(default_factory=list)


class CommentSummaryDto(NovaTaskBaseModel):
    issue_id: str
    headline: str
    summary: str
    decisions: list[str] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)
    next_actions: list[str] = Field(default_factory=list)


class SemanticSearchResultDto(NovaTaskBaseModel):
    entity_type: str
    entity_id: str
    title: str
    snippet: str
    score: Decimal
    source_url: str | None = None
    parent_entity_id: str | None = None


class SemanticSearchDto(NovaTaskBaseModel):
    query: str
    results: list[SemanticSearchResultDto] = Field(default_factory=list)
    answer: str | None = None


class LabelDto(NovaTaskBaseModel):
    id: str | None = None
    name: str
    color: str | None = None


class EpicLiteDto(NovaTaskBaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    title: str
    description: str | None = None
    status: str | None = None


class SprintLiteDto(NovaTaskBaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    name: str
    goal: str | None = None
    status: str | None = None
    start_date: str | None = None
    end_date: str | None = None


class AiProjectSnapshotDto(NovaTaskBaseModel):
    project_id: str
    name: str
    description: str | None = None
    labels: list[LabelDto] = Field(default_factory=list)
    epics: list[EpicLiteDto] = Field(default_factory=list)
    active_sprint: SprintLiteDto | None = None


class AiPlannerIssueLiteDto(NovaTaskBaseModel):
    issue_id: str
    title: str
    description: str | None = None
    status: str
    priority: str
    type: str
    epic_id: str | None = None
    parent_id: str | None = None
    sprint_id: str | None = None
    story_points: int | None = None


class AiPlannerContextDto(NovaTaskBaseModel):
    project_id: str
    name: str
    description: str | None = None
    labels: list[LabelDto] = Field(default_factory=list)
    epics: list[EpicLiteDto] = Field(default_factory=list)
    active_sprint: SprintLiteDto | None = None
    backlog_items: list[AiPlannerIssueLiteDto] = Field(default_factory=list)


class AiMemberSnapshotDto(NovaTaskBaseModel):
    user_id: str
    display_name: str
    email: str
    project_role: str | None = None
    skills: list[str] = Field(default_factory=list)
    open_issue_count: int = 0
    active_sprint_issue_count: int = 0


class AiProjectMembersDto(NovaTaskBaseModel):
    project_id: str
    members: list[AiMemberSnapshotDto] = Field(default_factory=list)


class AiCommentDto(NovaTaskBaseModel):
    model_config = ConfigDict(extra="ignore")

    comment_id: str
    body: str = Field(validation_alias=AliasChoices("body", "content"))
    author_id: str | None = None
    author_name: str | None = Field(
        default=None,
        validation_alias=AliasChoices("authorName", "authorDisplayName"),
    )
    created_at: datetime | None = None
    updated_at: datetime | None = None
    edited: bool | None = None


class AiAttachmentMetaDto(NovaTaskBaseModel):
    model_config = ConfigDict(extra="ignore")

    attachment_id: str
    filename: str
    mime_type: str | None = None
    file_size: int | None = None
    uploader_id: str | None = None
    uploader_display_name: str | None = None
    created_at: datetime | None = None


class AiWorklogDto(NovaTaskBaseModel):
    model_config = ConfigDict(extra="ignore")

    worklog_id: str
    author_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("authorId", "userId"),
    )
    author_name: str | None = Field(
        default=None,
        validation_alias=AliasChoices("authorName", "userDisplayName"),
    )
    minutes: int = 0
    note: str | None = None
    source: str | None = None
    started_at: datetime | None = None
    ended_at: datetime | None = None
    created_at: datetime | None = None


class AiIssueLinkDto(NovaTaskBaseModel):
    model_config = ConfigDict(extra="ignore")

    type: str = Field(validation_alias=AliasChoices("type", "linkType"))
    target_issue_id: str
    target_issue_title: str | None = None
    link_id: str | None = None
    source_issue_id: str | None = None


class AiIssueContextDto(NovaTaskBaseModel):
    issue_id: str
    project_id: str
    title: str
    description: str | None = None
    status: str
    priority: str
    type: str
    epic_id: str | None = None
    sprint_id: str | None = None
    assignee_id: str | None = None
    labels: list[LabelDto] = Field(default_factory=list)
    comments: list[AiCommentDto] = Field(default_factory=list)
    attachments: list[AiAttachmentMetaDto] = Field(default_factory=list)
    worklogs: list[AiWorklogDto] = Field(default_factory=list)
    links: list[AiIssueLinkDto] = Field(default_factory=list)


class AiSprintIssueDto(NovaTaskBaseModel):
    model_config = ConfigDict(extra="ignore")

    issue_id: str
    title: str
    status: str
    priority: str
    assignee_id: str | None = None
    assignee_name: str | None = None
    story_points: int | None = None
    original_estimate_minutes: int | None = None
    total_logged_minutes: int | None = None


class AiAuditLiteDto(NovaTaskBaseModel):
    model_config = ConfigDict(extra="ignore")

    audit_id: str | None = None
    action: str | None = None
    entity_type: str | None = None
    entity_id: str | None = None
    field: str | None = None
    old_value: str | None = None
    new_value: str | None = None
    actor_id: str | None = None
    event_type: str | None = None
    message: str | None = None
    occurred_at: datetime | None = None
    timestamp: datetime | None = None


class AiSprintContextDto(NovaTaskBaseModel):
    sprint_id: str
    project_id: str
    name: str
    goal: str | None = None
    status: str
    start_date: str | None = None
    end_date: str | None = None
    issues: list[AiSprintIssueDto] = Field(default_factory=list)
    recent_activity: list[AiAuditLiteDto] = Field(default_factory=list)


class AiIntakeAnswerDto(NovaTaskBaseModel):
    model_config = ConfigDict(extra="ignore")

    question: str = Field(validation_alias=AliasChoices("question", "fieldLabel", "fieldKey"))
    answer: str = Field(validation_alias=AliasChoices("answer", "value"))


class AiIntakeRuleDto(NovaTaskBaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str = Field(validation_alias=AliasChoices("name", "fieldKey"))
    description: str | None = Field(
        default=None,
        validation_alias=AliasChoices("description", "matchValue"),
    )
    assignee_id: str | None = None
    assignee_display_name: str | None = None


class AiIntakeSubmissionContextDto(NovaTaskBaseModel):
    submission_id: str
    project_id: str
    form_name: str
    form_description: str | None = None
    submitter_name: str | None = None
    submitter_email: str | None = None
    answers: list[AiIntakeAnswerDto] = Field(default_factory=list)
    assignment_rules: list[AiIntakeRuleDto] = Field(default_factory=list)
    created_issue_id: str | None = None


class AiAttachmentDownloadDto(NovaTaskBaseModel):
    model_config = ConfigDict(extra="ignore")

    attachment_id: str
    project_id: str
    issue_id: str | None = None
    filename: str
    mime_type: str | None = None
    download_url: str
    expires_at: datetime | None = None


class IndexPageDto(NovaTaskBaseModel):
    model_config = ConfigDict(extra="ignore")

    items: list[dict[str, Any]] = Field(default_factory=list)
    page: int = 0
    size: int = 0
    total_elements: int = 0
    total_pages: int = 0
    has_next: bool = False
    next_cursor: str | None = None


class IndexDocumentDto(NovaTaskBaseModel):
    entity_type: str
    entity_id: str
    project_id: str
    parent_entity_id: str | None = None
    title: str
    body: str
    source_updated_at: datetime | None = None
    source_url: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AiIndexSyncEventDto(NovaTaskBaseModel):
    event_id: str
    op: Literal["UPSERT", "DELETE"]
    project_id: str
    entity_type: Literal["EPIC", "ISSUE", "COMMENT", "ATTACHMENT"]
    entity_id: str
    source_updated_at: datetime | None = None


class DomainEventDto(NovaTaskBaseModel):
    event_id: str
    event_type: str
    occurred_at: datetime
    project_id: str | None = None
    aggregate_type: str
    aggregate_id: str
    actor_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class StoryPointEstimateRequest(NovaTaskBaseModel):
    title: str = Field(..., description="Story title")
    description: str | None = Field(None, description="Optional story description")
    acceptance_criteria: str | None = Field(None, description="Optional acceptance criteria")


class StoryPointEstimateResultDto(NovaTaskBaseModel):
    estimated_points: int = Field(..., description="Estimated story points (Fibonacci: 1,2,3,5,8,13,21)")
    reasoning: str = Field(..., description="Reasoning behind the estimation")
    confidence: Literal["LOW", "MEDIUM", "HIGH"] = Field(..., description="Confidence level of the estimation")


class DeveloperOverloadExplainRequest(NovaTaskBaseModel):
    developer_name: str
    overload_status: str
    overload_score: Decimal
    confidence: Literal["LOW", "MEDIUM", "HIGH"]
    assigned_story_points: int
    personal_average_velocity: Decimal
    active_issue_count: int
    in_progress_issue_count: int
    high_priority_issue_count: int
    blocked_issue_count: int
    overdue_issue_count: int
    global_workload_status: str
    sprint_workload_status: str
    reasons: list[str] = Field(default_factory=list)


class DeveloperOverloadExplanationDto(NovaTaskBaseModel):
    summary: str = Field(..., max_length=280)
    top_causes: list[str] = Field(default_factory=list, max_length=3)
    recommendations: list[str] = Field(default_factory=list, max_length=3)

    @field_validator("top_causes", "recommendations")
    @classmethod
    def trim_items(cls, value: list[str]) -> list[str]:
        return [item.strip()[:180] for item in value if item and item.strip()][:3]


class SprintOverloadExplainRequest(NovaTaskBaseModel):
    sprint_id: str
    sprint_name: str
    project_name: str
    overload_status: str
    overload_score: Decimal
    confidence: Literal["LOW", "MEDIUM", "HIGH"]
    planned_story_points: int
    average_team_velocity: Decimal
    load_ratio: Decimal
    total_issue_count: int
    overloaded_developer_count: int
    total_developer_count: int
    overloaded_developer_ratio: Decimal
    blocked_issue_count: int
    blocked_issue_ratio: Decimal
    dependency_issue_count: int
    dependency_issue_ratio: Decimal
    carryover_issue_count: int | None = None
    carryover_ratio: Decimal | None = None
    high_priority_issue_count: int
    high_priority_ratio: Decimal
    wip_issue_count: int
    wip_ratio: Decimal
    reasons: list[str] = Field(default_factory=list)


class SprintOverloadExplanationDto(NovaTaskBaseModel):
    summary: str = Field(..., max_length=280)
    top_causes: list[str] = Field(default_factory=list, max_length=3)
    recommendations: list[str] = Field(default_factory=list, max_length=3)

    @field_validator("top_causes", "recommendations")
    @classmethod
    def trim_items(cls, value: list[str]) -> list[str]:
        return [item.strip()[:180] for item in value if item and item.strip()][:3]
