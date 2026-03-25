from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any, Generic, Literal, TypeVar

from pydantic import Field

from app.schemas.base import NovaTaskBaseModel

FeatureName = Literal[
    "draft_project",
    "draft_issue",
    "assignment",
    "sprint_summary",
    "intake_triage",
    "issue_summary",
    "semantic_search",
]
ProviderName = Literal["ollama", "groq"]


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


class AiApplyMetadataDto(NovaTaskBaseModel):
    suggestion_id: str
    provider: str
    model: str
    prompt_version: str
    accepted_by_user_id: str


class DraftProjectRequest(NovaTaskBaseModel):
    prompt: str


class DraftIssueRequest(NovaTaskBaseModel):
    prompt: str
    parent_issue_id: str | None = None
    epic_id: str | None = None
    sprint_id: str | None = None


class AssignmentSuggestionRequest(NovaTaskBaseModel):
    issue_id: str


class SprintSummaryRequest(NovaTaskBaseModel):
    audience: Literal["TEAM", "MANAGER"]


class IssueSummaryRequest(NovaTaskBaseModel):
    include_attachments: bool = False


class SearchQueryRequest(NovaTaskBaseModel):
    query: str
    limit: int | None = None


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


class AssignmentSuggestionResultDto(NovaTaskBaseModel):
    issue_id: str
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


class IntakeTriageDto(NovaTaskBaseModel):
    submission_id: str
    suggested_title: str
    suggested_description: str
    suggested_priority: str
    suggested_type: str
    suggested_label_names: list[str] = Field(default_factory=list)
    suggested_epic_id: str | None = None
    suggested_assignee_id: str | None = None
    reasoning: str


class IssueSummaryDto(NovaTaskBaseModel):
    issue_id: str
    headline: str
    summary: str
    key_points: list[str] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)
    next_actions: list[str] = Field(default_factory=list)


class SemanticSearchResultDto(NovaTaskBaseModel):
    entity_type: str
    entity_id: str
    title: str
    snippet: str
    score: Decimal
    source_url: str | None = None


class SemanticSearchDto(NovaTaskBaseModel):
    query: str
    results: list[SemanticSearchResultDto] = Field(default_factory=list)
    answer: str | None = None


class LabelDto(NovaTaskBaseModel):
    id: str | None = None
    name: str
    color: str | None = None


class EpicLiteDto(NovaTaskBaseModel):
    id: str
    title: str


class SprintLiteDto(NovaTaskBaseModel):
    id: str
    name: str
    goal: str | None = None


class AiProjectSnapshotDto(NovaTaskBaseModel):
    project_id: str
    name: str
    description: str | None = None
    labels: list[LabelDto] = Field(default_factory=list)
    epics: list[EpicLiteDto] = Field(default_factory=list)
    active_sprint: SprintLiteDto | None = None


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
    comment_id: str
    body: str
    author_id: str | None = None
    author_name: str | None = None
    created_at: datetime | None = None


class AiAttachmentMetaDto(NovaTaskBaseModel):
    attachment_id: str
    filename: str
    mime_type: str | None = None


class AiWorklogDto(NovaTaskBaseModel):
    worklog_id: str
    author_id: str | None = None
    minutes: int = 0
    note: str | None = None


class AiIssueLinkDto(NovaTaskBaseModel):
    type: str
    target_issue_id: str
    target_issue_title: str | None = None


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
    issue_id: str
    title: str
    status: str
    priority: str
    assignee_name: str | None = None


class AiAuditLiteDto(NovaTaskBaseModel):
    event_type: str
    message: str
    occurred_at: datetime | None = None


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
    question: str
    answer: str


class AiIntakeRuleDto(NovaTaskBaseModel):
    name: str
    description: str | None = None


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
    attachment_id: str
    project_id: str
    issue_id: str
    filename: str
    mime_type: str | None = None
    download_url: str
    expires_at: datetime | None = None


class IndexPageDto(NovaTaskBaseModel):
    items: list[dict[str, Any]] = Field(default_factory=list)
    next_cursor: str | None = None


class DomainEventDto(NovaTaskBaseModel):
    event_id: str
    event_type: str
    occurred_at: datetime
    project_id: str | None = None
    aggregate_type: str
    aggregate_id: str
    actor_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
