from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
import logging
import re
from time import perf_counter
from typing import Any, Callable, TypeVar
from uuid import uuid4

from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.clients.novatask.internal_client import NovaTaskInternalClient
from app.db.models import AIRun, AISuggestion
from app.llm.base import ChatGenerationOptions, PromptMessage
from app.llm.registry import ProviderRegistry
from app.prompts.registry import PromptRegistry
from app.retrieval.service import RetrievalService
from app.schemas.contracts import (
    AiExecuteRequest,
    AiExecuteResponse,
    AssignmentCandidateDto,
    AssignmentSuggestionRequest,
    AssignmentSuggestionResultDto,
    DraftIssueRequest,
    DraftProjectRequest,
    FeatureName,
    IssueDraftDto,
    IssueSummaryDto,
    IssueSummaryRequest,
    IntakeTriageRequest,
    ProjectCopilotChatRequest,
    ProjectCopilotAttachmentDto,
    ProjectCopilotConversationTurnDto,
    ProjectCopilotReferencedFileDto,
    ProjectCopilotResponseDto,
    ProjectDraftDto,
    SearchQueryRequest,
    SemanticSearchDto,
    SprintSummaryDto,
    SprintSummaryRequest,
    IntakeTriageDto,
)

SchemaT = TypeVar("SchemaT", bound=BaseModel)
logger = logging.getLogger(__name__)

MAX_COPILOT_MESSAGE_CHARS = 2_000
MAX_COPILOT_ATTACHMENT_EXTRACT_CHARS = 2_500
MAX_COPILOT_CONVERSATION_TURNS = 8
MAX_COPILOT_CONVERSATION_CHARS = 7_000


@dataclass(slots=True)
class FeaturePlan:
    feature: FeatureName
    prompt_feature: str
    prompt_version: str
    model_tier: str
    entity_type: str


class WorkflowService:
    def __init__(
        self,
        internal_client: NovaTaskInternalClient,
        provider_registry: ProviderRegistry,
        prompt_registry: PromptRegistry,
        retrieval_service: RetrievalService,
    ) -> None:
        self.internal_client = internal_client
        self.provider_registry = provider_registry
        self.prompt_registry = prompt_registry
        self.retrieval_service = retrieval_service

    def execute_project_draft(
        self,
        db: Session,
        request: AiExecuteRequest[DraftProjectRequest],
    ) -> AiExecuteResponse[ProjectDraftDto]:
        return self._execute_structured(
            db,
            request,
            response_model=ProjectDraftDto,
            plan=FeaturePlan(
                feature="project-draft",
                prompt_feature="draft_project",
                prompt_version="v1",
                model_tier="fast",
                entity_type="PROJECT_DRAFT",
            ),
            prompt_context={"project_context": None},
        )

    def execute_project_copilot(
        self,
        db: Session,
        request: AiExecuteRequest[ProjectCopilotChatRequest],
    ) -> AiExecuteResponse[ProjectCopilotResponseDto]:
        project_id = self._require_project_id(request)
        project_snapshot = self.internal_client.get_project_snapshot(project_id, request.request_id)
        compact_payload = self._compact_project_copilot_payload(request.payload)
        compact_request = request.model_copy(update={"payload": compact_payload})
        referenced_files = [
            ProjectCopilotReferencedFileDto(
                name=attachment.name,
                mime_type=attachment.mime_type,
                extraction_status=attachment.extraction_status,
            )
            for attachment in request.payload.attachments
        ]
        attachment_warnings = [
            f"{attachment.name} was attached as metadata only, so the copilot could not read its full contents."
            for attachment in request.payload.attachments
            if attachment.extraction_status != "TEXT_EXTRACTED"
        ]
        return self._execute_structured(
            db,
            compact_request,
            response_model=ProjectCopilotResponseDto,
            plan=FeaturePlan(
                feature="project-copilot",
                prompt_feature="project_copilot",
                prompt_version="v1",
                model_tier="reasoning",
                entity_type="PROJECT",
            ),
            prompt_context={"project_context": project_snapshot.as_dict()},
            entity_id=project_id,
            result_transform=lambda model: model.model_copy(
                update={
                    "mode": compact_payload.mode,
                    "referenced_files": referenced_files,
                    "warnings": [*model.warnings, *attachment_warnings],
                },
            ),
        )

    def execute_issue_draft(
        self,
        db: Session,
        request: AiExecuteRequest[DraftIssueRequest],
    ) -> AiExecuteResponse[IssueDraftDto]:
        project_id = self._require_project_id(request)
        project_snapshot = self.internal_client.get_project_snapshot(project_id, request.request_id)
        return self._execute_structured(
            db,
            request,
            response_model=IssueDraftDto,
            plan=FeaturePlan(
                feature="issue-draft",
                prompt_feature="draft_issue",
                prompt_version="v1",
                model_tier="fast",
                entity_type="ISSUE_DRAFT",
            ),
            prompt_context={"project_context": project_snapshot.as_dict()},
        )

    def execute_assignment_suggestion(
        self,
        db: Session,
        request: AiExecuteRequest[AssignmentSuggestionRequest],
    ) -> AiExecuteResponse[AssignmentSuggestionResultDto]:
        project_id = self._require_project_id(request)
        issue = self.internal_client.get_issue_context(
            project_id,
            request.payload.issue_id,
            request.request_id,
        )
        members = self.internal_client.get_project_members(project_id, request.request_id)
        ranked = self._rank_assignment_candidates(issue.title, issue.description, issue.labels, members.members)
        return self._execute_structured(
            db,
            request,
            response_model=AssignmentSuggestionResultDto,
            plan=FeaturePlan(
                feature="assignment-suggest",
                prompt_feature="assignment",
                prompt_version="v1",
                model_tier="reasoning",
                entity_type="ISSUE",
            ),
            prompt_context={
                "issue_context": issue.as_dict(),
                "candidate_suggestions": [candidate.as_dict() for candidate in ranked],
            },
            entity_id=request.payload.issue_id,
            result_transform=lambda model: model.model_copy(update={"issue_id": request.payload.issue_id}),
        )

    def execute_sprint_summary(
        self,
        db: Session,
        request: AiExecuteRequest[SprintSummaryRequest],
        sprint_id: str,
    ) -> AiExecuteResponse[SprintSummaryDto]:
        project_id = self._require_project_id(request)
        sprint_context = self.internal_client.get_sprint_context(
            project_id,
            sprint_id,
            request.request_id,
        )
        return self._execute_structured(
            db,
            request,
            response_model=SprintSummaryDto,
            plan=FeaturePlan(
                feature="sprint-summary",
                prompt_feature="sprint_summary",
                prompt_version="v1",
                model_tier="reasoning",
                entity_type="SPRINT",
            ),
            prompt_context={"sprint_context": sprint_context.as_dict()},
            entity_id=sprint_id,
            result_transform=lambda model: model.model_copy(
                update={"sprint_id": sprint_id, "audience": request.payload.audience},
            ),
        )

    def execute_intake_triage(
        self,
        db: Session,
        request: AiExecuteRequest[IntakeTriageRequest],
        submission_id: str,
    ) -> AiExecuteResponse[IntakeTriageDto]:
        submission = self.internal_client.get_intake_submission(submission_id, request.request_id)
        return self._execute_structured(
            db,
            request,
            response_model=IntakeTriageDto,
            plan=FeaturePlan(
                feature="intake-triage",
                prompt_feature="intake_triage",
                prompt_version="v1",
                model_tier="reasoning",
                entity_type="INTAKE_SUBMISSION",
            ),
            prompt_context={"submission_context": submission.as_dict()},
            entity_id=submission_id,
            result_transform=lambda model: model.model_copy(update={"submission_id": submission_id}),
        )

    def execute_issue_summary(
        self,
        db: Session,
        request: AiExecuteRequest[IssueSummaryRequest],
        issue_id: str,
    ) -> AiExecuteResponse[IssueSummaryDto]:
        project_id = self._require_project_id(request)
        issue = self.internal_client.get_issue_context(project_id, issue_id, request.request_id)
        retrieval_results = self.retrieval_service.search(
            db,
            request.request_id,
            project_id,
            f"{issue.title}\n{issue.description or ''}",
            5,
        )
        attachment_results = []
        if request.payload.include_attachments:
            attachment_results = [result.as_dict() for result in retrieval_results if result.entity_type == "ATTACHMENT"]
        return self._execute_structured(
            db,
            request,
            response_model=IssueSummaryDto,
            plan=FeaturePlan(
                feature="issue-summary",
                prompt_feature="issue_summary",
                prompt_version="v1",
                model_tier="reasoning",
                entity_type="ISSUE",
            ),
            prompt_context={
                "issue_context": issue.as_dict(),
                "retrieval_results": [result.as_dict() for result in retrieval_results],
                "attachment_results": attachment_results,
            },
            entity_id=issue_id,
            result_transform=lambda model: model.model_copy(update={"issue_id": issue_id}),
        )

    def execute_semantic_search(
        self,
        db: Session,
        request: AiExecuteRequest[SearchQueryRequest],
    ) -> AiExecuteResponse[SemanticSearchDto]:
        project_id = self._require_project_id(request)
        limit = request.payload.limit or self.retrieval_service.settings.search_top_k
        results = self.retrieval_service.search(
            db,
            request.request_id,
            project_id,
            request.payload.query,
            limit,
        )
        if results:
            return self._execute_structured(
                db,
                request,
                response_model=SemanticSearchDto,
                plan=FeaturePlan(
                    feature="semantic-search",
                    prompt_feature="search_answer",
                    prompt_version="v1",
                    model_tier="reasoning",
                    entity_type="PROJECT",
                ),
                prompt_context={
                    "query": request.payload.query,
                    "search_results": [item.as_dict() for item in results],
                },
                entity_id=project_id,
                result_transform=lambda model: model.model_copy(
                    update={"query": request.payload.query, "results": results},
                ),
            )
        empty_result = SemanticSearchDto(query=request.payload.query, results=[], answer=None)
        return self._persist_without_generation(
            db,
            request,
            empty_result,
            feature="semantic-search",
            entity_type="PROJECT",
            entity_id=request.project_id or request.request_id,
            warnings=["No indexed content matched the query."],
        )

    def _require_project_id(self, request: AiExecuteRequest[Any]) -> str:
        if not request.project_id:
            raise ValueError(f"projectId is required for feature '{request.feature}'.")
        return request.project_id

    def _execute_structured(
        self,
        db: Session,
        request: AiExecuteRequest[Any],
        *,
        response_model: type[SchemaT],
        plan: FeaturePlan,
        prompt_context: dict[str, Any],
        entity_id: str | None = None,
        result_transform: Callable[[SchemaT], SchemaT] | None = None,
    ) -> AiExecuteResponse[SchemaT]:
        resolved = self.provider_registry.resolve_chat_model(plan.feature, plan.model_tier)
        started_at = perf_counter()
        logger.info(
            "AI workflow started feature=%s request_id=%s project_id=%s actor_id=%s provider=%s model=%s",
            plan.feature,
            request.request_id,
            request.project_id,
            request.actor.user_id,
            resolved.provider_name,
            resolved.model_name,
        )
        run = AIRun(
            feature=plan.feature,
            project_id=request.project_id,
            actor_id=request.actor.user_id,
            status="STARTED",
            provider=resolved.provider_name,
            model=resolved.model_name,
            prompt_version=plan.prompt_version,
        )
        db.add(run)
        db.flush()
        try:
            system_prompt, user_prompt, prompt_version = self.prompt_registry.render(
                plan.prompt_feature,
                plan.prompt_version,
                self._build_prompt_render_context(request, prompt_context),
            )
            generated = resolved.model.generate_structured(
                [
                    PromptMessage(role="system", content=system_prompt),
                    PromptMessage(role="user", content=user_prompt),
                ],
                response_model,
                ChatGenerationOptions(
                    model=resolved.model_name,
                    request_id=request.request_id,
                    temperature=0.15 if plan.model_tier == "reasoning" else 0.3,
                ),
            )
            if result_transform:
                generated = result_transform(generated)
            suggestion_id = str(uuid4())
            db.add(
                AISuggestion(
                    id=suggestion_id,
                    run_id=run.id,
                    feature=plan.feature,
                    project_id=request.project_id,
                    entity_type=plan.entity_type,
                    entity_id=entity_id or request.project_id or request.request_id,
                    result_json=generated.model_dump(by_alias=True),
                ),
            )
            run.status = "READY"
            run.completed_at = datetime.now(UTC)
            run.prompt_version = prompt_version
            db.flush()
            duration_ms = round((perf_counter() - started_at) * 1000, 2)
            logger.info(
                "AI workflow completed feature=%s request_id=%s suggestion_id=%s provider=%s model=%s duration_ms=%s",
                plan.feature,
                request.request_id,
                suggestion_id,
                resolved.provider_name,
                resolved.model_name,
                duration_ms,
            )
            return AiExecuteResponse[SchemaT](
                suggestion_id=suggestion_id,
                feature=plan.feature,
                status="READY",
                provider=resolved.provider_name,
                model=resolved.model_name,
                prompt_version=prompt_version,
                warnings=[],
                result=generated,
            )
        except Exception as exc:
            run.status = "FAILED"
            run.completed_at = datetime.now(UTC)
            run.error_message = str(exc)
            db.flush()
            duration_ms = round((perf_counter() - started_at) * 1000, 2)
            logger.exception(
                "AI workflow failed feature=%s request_id=%s project_id=%s provider=%s model=%s duration_ms=%s",
                plan.feature,
                request.request_id,
                request.project_id,
                resolved.provider_name,
                resolved.model_name,
                duration_ms,
            )
            raise

    def _build_prompt_render_context(
        self,
        request: AiExecuteRequest[Any],
        prompt_context: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "request": self._prompt_value(request),
            "payload": self._prompt_value(request.payload),
            **{key: self._prompt_value(value) for key, value in prompt_context.items()},
        }

    def _prompt_value(self, value: Any) -> Any:
        if isinstance(value, BaseModel):
            return value.model_dump(exclude_none=True)
        if isinstance(value, list):
            return [self._prompt_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._prompt_value(item) for item in value)
        if isinstance(value, dict):
            return {self._to_snake_case(key): self._prompt_value(item) for key, item in value.items()}
        return value

    def _to_snake_case(self, value: str) -> str:
        normalized = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", value)
        normalized = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", normalized)
        return normalized.lower()

    def _persist_without_generation(
        self,
        db: Session,
        request: AiExecuteRequest[Any],
        result: SchemaT,
        *,
        feature: FeatureName,
        entity_type: str,
        entity_id: str,
        warnings: list[str],
    ) -> AiExecuteResponse[SchemaT]:
        logger.info(
            "AI workflow completed without generation feature=%s request_id=%s entity_id=%s warnings=%s",
            feature,
            request.request_id,
            entity_id,
            warnings,
        )
        run = AIRun(
            feature=feature,
            project_id=request.project_id,
            actor_id=request.actor.user_id,
            status="READY",
            provider=self.provider_registry.settings.chat_provider_default,
            model=self.provider_registry.settings.chat_model_fast,
            prompt_version="v1",
            completed_at=datetime.now(UTC),
        )
        db.add(run)
        db.flush()
        suggestion_id = str(uuid4())
        db.add(
            AISuggestion(
                id=suggestion_id,
                run_id=run.id,
                feature=feature,
                project_id=request.project_id,
                entity_type=entity_type,
                entity_id=entity_id,
                result_json=result.model_dump(by_alias=True),
            ),
        )
        db.flush()
        return AiExecuteResponse[SchemaT](
            suggestion_id=suggestion_id,
            feature=feature,
            status="READY",
            provider=self.provider_registry.settings.chat_provider_default,
            model=self.provider_registry.settings.chat_model_fast,
            prompt_version="v1",
            warnings=warnings,
            result=result,
        )

    def _compact_project_copilot_payload(
        self,
        payload: ProjectCopilotChatRequest,
    ) -> ProjectCopilotChatRequest:
        return payload.model_copy(
            update={
                "message": self._trim_text(payload.message, MAX_COPILOT_MESSAGE_CHARS),
                "conversation": self._compact_copilot_conversation(payload.conversation),
                "attachments": self._compact_copilot_attachments(payload.attachments),
            },
        )

    def _compact_copilot_conversation(
        self,
        conversation: list[ProjectCopilotConversationTurnDto],
    ) -> list[ProjectCopilotConversationTurnDto]:
        recent_turns = conversation[-MAX_COPILOT_CONVERSATION_TURNS:]
        selected: list[ProjectCopilotConversationTurnDto] = []
        total_chars = 0

        for turn in reversed(recent_turns):
            compact_content = self._trim_text(turn.content, 1_200)
            if not compact_content:
                continue

            if selected and total_chars + len(compact_content) > MAX_COPILOT_CONVERSATION_CHARS:
                break

            selected.append(
                ProjectCopilotConversationTurnDto(
                    role=turn.role,
                    content=compact_content,
                ),
            )
            total_chars += len(compact_content)

        return list(reversed(selected))

    def _compact_copilot_attachments(
        self,
        attachments: list[ProjectCopilotAttachmentDto],
    ) -> list[ProjectCopilotAttachmentDto]:
        compact: list[ProjectCopilotAttachmentDto] = []
        for attachment in attachments[:5]:
            compact.append(
                attachment.model_copy(
                    update={
                        "extracted_text": self._trim_text(
                            attachment.extracted_text,
                            MAX_COPILOT_ATTACHMENT_EXTRACT_CHARS,
                        ),
                    },
                ),
            )
        return compact

    def _trim_text(self, value: str | None, limit: int) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            return ""
        return normalized[:limit]

    def _rank_assignment_candidates(self, title: str, description: str | None, labels: list, members: list) -> list[AssignmentCandidateDto]:
        issue_text = f"{title} {description or ''} {' '.join(label.name for label in labels)}".lower()
        ranked: list[AssignmentCandidateDto] = []
        for member in members:
            skill_hits = sum(1 for skill in member.skills if skill.lower() in issue_text)
            workload_penalty = (member.open_issue_count * 0.35) + (member.active_sprint_issue_count * 0.65)
            role_bonus = 0.5 if (member.project_role or "").upper() in {"OWNER", "ADMIN", "DEVELOPER"} else 0
            score = max(0.1, round(skill_hits * 2.5 + role_bonus + 2.0 - workload_penalty, 3))
            reasoning_parts = []
            if skill_hits:
                reasoning_parts.append(f"matched {skill_hits} skill hints from the issue text")
            if workload_penalty < 2:
                reasoning_parts.append("current workload looks manageable")
            if role_bonus:
                reasoning_parts.append("project role suggests ownership of delivery work")
            ranked.append(
                AssignmentCandidateDto(
                    user_id=member.user_id,
                    display_name=member.display_name,
                    score=Decimal(str(score)),
                    reasoning=", ".join(reasoning_parts) or "balanced fallback candidate",
                ),
            )
        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:5]
