from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
import logging
import re
from time import perf_counter
from typing import Any, Callable, TypeVar
from uuid import uuid4

from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.clients.novatask.internal_client import NovaTaskInternalClient
from app.core.exceptions import ServiceError
from app.db.models import AIRun, AISuggestion
from app.llm.base import ChatGenerationOptions, PromptMessage
from app.llm.registry import ProviderRegistry
from app.prompts.registry import PromptRegistry
from app.retrieval.service import RetrievalService
from app.workflows import idempotency
from app.schemas.contracts import (
    AiExecuteRequest,
    AiExecuteResponse,
    AiOnboardingContextDto,
    AiPlannerContextDto,
    AiPlannerIssueLiteDto,
    AssignmentCandidateDto,
    AssignmentSuggestionRequest,
    AssignmentSuggestionResultDto,
    BacklogPlanDraftDto,
    BacklogPlanEpicDraftDto,
    BacklogPlanIssueListDto,
    BacklogPlanIssueDraftDto,
    BacklogPlanSprintDraftDto,
    BacklogPlanSubtaskListDto,
    BriefingBulletDto,
    ChatConversationTurnDto,
    ChatIntentDto,
    ChatRespondDto,
    ChatRespondRequest,
    CommentSummaryDto,
    DeveloperOverloadExplainRequest,
    DeveloperOverloadExplanationDto,
    EpicLiteDto,
    DraftIssueRequest,
    DraftProjectRequest,
    EstimateSignals,
    EstimateSimilarIssue,
    EstimatePointsRequest,
    EstimatePointsResultDto,
    FeatureName,
    EpicBriefDto,
    IntakeFormDraftDto,
    IntakeFormDraftFieldDto,
    IntakeFormDraftRequest,
    IntakeTriageDto,
    IntakeTriageRequest,
    IssueDraftDto,
    IssueEstimate,
    IssueSummaryDto,
    IssueSummaryRequest,
    OnboardingBriefingDto,
    OnboardingBriefingLlmDto,
    OnboardingBriefingRequest,
    PlanGenerateRequest,
    PlanReviseRequest,
    PlannerAttachmentDto,
    QuickWinDto,
    SprintBriefDto,
    SprintCadenceDto,
    TeammatePointerDto,
    ProjectCopilotChatRequest,
    ProjectCopilotAttachmentDto,
    ProjectCopilotConversationTurnDto,
    ProjectCopilotReferencedFileDto,
    ProjectCopilotResponseDto,
    ProjectDraftDto,
    SearchQueryRequest,
    SemanticSearchDto,
    SprintLiteDto,
    SprintReportNarrativeDto,
    SprintReportRequest,
    SprintOverloadExplainRequest,
    SprintOverloadExplanationDto,
    SprintSummaryDto,
    SprintSummaryRequest,
    StoryPointEstimateRequest,
    StoryPointEstimateResultDto,
    ScopeCandidate,
    SuggestSprintScopeRequest,
    SuggestSprintScopeResultDto,
)

SchemaT = TypeVar("SchemaT", bound=BaseModel)
logger = logging.getLogger(__name__)

MAX_COPILOT_MESSAGE_CHARS = 2_000
MAX_COPILOT_ATTACHMENT_EXTRACT_CHARS = 2_500
MAX_COPILOT_CONVERSATION_TURNS = 8
MAX_COPILOT_CONVERSATION_CHARS = 7_000
MAX_PLANNER_PROJECT_DESCRIPTION_CHARS = 600
MAX_PLANNER_EPIC_DESCRIPTION_CHARS = 240
MAX_PLANNER_ITEM_DESCRIPTION_CHARS = 320
MAX_PLANNER_BACKLOG_ITEMS = 18
MAX_PLANNER_EPICS = 6
MAX_INTAKE_FORM_PROMPT_CHARS = 1_200
MAX_INTAKE_FORM_PROJECT_DESCRIPTION_CHARS = 520
MAX_INTAKE_FORM_MEMBER_SKILLS = 6
MAX_INTAKE_FORM_MEMBERS = 10
MAX_INTAKE_SUBMISSION_FORM_DESCRIPTION_CHARS = 420
MAX_INTAKE_SUBMISSION_ANSWER_QUESTION_CHARS = 120
MAX_INTAKE_SUBMISSION_ANSWER_CHARS = 320
MAX_INTAKE_SUBMISSION_ANSWERS = 10
MAX_INTAKE_RULES = 6
INTAKE_FORM_PROVIDER_TIMEOUT_SECONDS = 55.0
INTAKE_TRIAGE_PROVIDER_TIMEOUT_SECONDS = 45.0
ASSIGNMENT_PROVIDER_TIMEOUT_SECONDS = 28.0
SPRINT_REPORT_PROVIDER_TIMEOUT_SECONDS = 50.0
ONBOARDING_BRIEFING_PROVIDER_TIMEOUT_SECONDS = 65.0
MAX_ASSIGNMENT_DESCRIPTION_CHARS = 700
MAX_ASSIGNMENT_LABELS = 8
MAX_ASSIGNMENT_CANDIDATES = 8
ASSIGNMENT_SKILL_WEIGHT = 0.76
ASSIGNMENT_AVAILABILITY_WEIGHT = 0.17
ASSIGNMENT_ROLE_WEIGHT = 0.07
ASSIGNMENT_KEYWORD_STOPWORDS = {
    "about",
    "after",
    "also",
    "and",
    "are",
    "bug",
    "can",
    "could",
    "for",
    "from",
    "has",
    "have",
    "into",
    "issue",
    "must",
    "need",
    "needs",
    "new",
    "not",
    "request",
    "should",
    "system",
    "task",
    "that",
    "the",
    "this",
    "user",
    "when",
    "with",
    "work",
}
ASSIGNMENT_DOMAIN_LEXICON = {
    "frontend_ui": {
        "label": "frontend/UI",
        "issue_terms": {
            "angular",
            "browser",
            "button",
            "css",
            "design",
            "display",
            "frontend",
            "html",
            "interface",
            "layout",
            "modal",
            "page",
            "responsive",
            "screen",
            "style",
            "toast",
            "ui",
            "ux",
        },
        "skill_terms": {
            "angular",
            "css",
            "frontend",
            "html",
            "javascript",
            "tailwind",
            "typescript",
            "ui",
            "ux",
        },
    },
    "backend_api": {
        "label": "backend/API",
        "issue_terms": {
            "404",
            "500",
            "api",
            "backend",
            "controller",
            "endpoint",
            "http",
            "java",
            "rest",
            "server",
            "service",
            "spring",
        },
        "skill_terms": {
            "api",
            "backend",
            "hibernate",
            "java",
            "jpa",
            "microservice",
            "rest",
            "spring",
            "spring boot",
        },
    },
    "auth_security": {
        "label": "authentication/security",
        "issue_terms": {
            "401",
            "403",
            "access",
            "auth",
            "authentication",
            "authorization",
            "credentials",
            "jwt",
            "login",
            "oauth",
            "permission",
            "role",
            "security",
            "session",
            "token",
            "unauthorized",
        },
        "skill_terms": {
            "auth",
            "authentication",
            "authorization",
            "jwt",
            "oauth",
            "security",
            "spring security",
        },
    },
    "database": {
        "label": "database/data",
        "issue_terms": {
            "data",
            "database",
            "db",
            "migration",
            "postgres",
            "postgresql",
            "query",
            "schema",
            "sql",
            "table",
        },
        "skill_terms": {
            "database",
            "db",
            "hibernate",
            "jpa",
            "postgres",
            "postgresql",
            "sql",
        },
    },
    "devops_infra": {
        "label": "DevOps/infrastructure",
        "issue_terms": {
            "ci",
            "deploy",
            "deployment",
            "docker",
            "env",
            "infrastructure",
            "kafka",
            "pipeline",
            "redis",
            "server",
            "uvicorn",
        },
        "skill_terms": {
            "ci",
            "devops",
            "docker",
            "infrastructure",
            "kafka",
            "redis",
        },
    },
    "qa_testing": {
        "label": "QA/testing",
        "issue_terms": {
            "bug",
            "coverage",
            "e2e",
            "failing",
            "qa",
            "regression",
            "test",
            "testing",
            "validation",
        },
        "skill_terms": {
            "e2e",
            "junit",
            "qa",
            "selenium",
            "test",
            "testing",
            "vitest",
        },
    },
    "ai_ml": {
        "label": "AI/LLM",
        "issue_terms": {
            "ai",
            "deepseek",
            "embedding",
            "llm",
            "model",
            "nvidia",
            "ollama",
            "prompt",
            "recommendation",
        },
        "skill_terms": {
            "ai",
            "deepseek",
            "embedding",
            "llm",
            "machine learning",
            "nvidia",
            "ollama",
            "prompt",
        },
    },
}


@dataclass(slots=True)
class FeaturePlan:
    feature: str
    prompt_feature: str
    prompt_version: str
    model_tier: str
    entity_type: str
    fallback_model_tiers: tuple[str, ...] = ()
    max_output_tokens: int | None = None
    provider_timeout_seconds: float | None = None


@dataclass(slots=True)
class ProposalOutcome:
    draft: BacklogPlanDraftDto
    resolved: Any
    warnings: list[str]


@dataclass(slots=True)
class ChatWorkflowOutcome:
    result: ChatRespondDto
    resolved: Any
    prompt_version: str


class _ChatAnswerDto(BaseModel):
    reply: str


class WorkflowService:
    def __init__(
        self,
        internal_client: NovaTaskInternalClient,
        provider_registry: ProviderRegistry,
        prompt_registry: PromptRegistry,
        retrieval_service: RetrievalService,
        session_factory: Callable[[], Session] | None = None,
    ) -> None:
        self.internal_client = internal_client
        self.provider_registry = provider_registry
        self.prompt_registry = prompt_registry
        self.retrieval_service = retrieval_service
        # Used to commit FAILED AIRun audit rows out-of-band so the request
        # session rollback can't erase the failure trail. Optional so test
        # constructions of WorkflowService stay lightweight.
        self._session_factory = session_factory

    _MAX_RUN_ERROR_MESSAGE_CHARS = 2_000

    def _persist_run_failure(
        self,
        *,
        feature: str,
        project_id: str | None,
        actor_id: str | None,
        provider: str,
        model: str,
        prompt_version: str,
        error: BaseException,
        request_id: str | None = None,
    ) -> None:
        if self._session_factory is None:
            return
        try:
            audit_run = AIRun(
                feature=feature,
                project_id=project_id,
                actor_id=actor_id,
                status="FAILED",
                provider=provider,
                model=model,
                prompt_version=prompt_version,
                completed_at=datetime.now(UTC),
                error_message=str(error)[: self._MAX_RUN_ERROR_MESSAGE_CHARS],
            )
            with self._session_factory() as audit_db:
                audit_db.add(audit_run)
                audit_db.commit()
                audit_id = audit_run.id
            logger.warning(
                "Persisted failure audit feature=%s request_id=%s audit_run_id=%s",
                feature,
                request_id,
                audit_id,
            )
        except Exception:
            logger.exception(
                "Failed to persist run failure audit feature=%s project_id=%s",
                feature,
                project_id,
            )

    def execute_chat_respond(
        self,
        db: Session,
        request: AiExecuteRequest[ChatRespondRequest],
    ) -> AiExecuteResponse[ChatRespondDto]:
        project_id = self._require_project_id(request)
        planner_context = self._compact_planner_context(
            self.internal_client.get_planner_context(project_id, request.request_id),
        )
        compact_payload = self._compact_chat_payload(request.payload)
        compact_request = request.model_copy(update={"payload": compact_payload})
        started_at = perf_counter()
        initial_resolved = self.provider_registry.resolve_chat_model("chat-respond", "fast")
        resolved = initial_resolved
        logger.info(
            "AI workflow started feature=%s request_id=%s project_id=%s actor_id=%s provider=%s model=%s",
            "chat-respond",
            request.request_id,
            request.project_id,
            request.actor.user_id,
            initial_resolved.provider_name,
            initial_resolved.model_name,
        )
        run = AIRun(
            feature="chat-respond",
            project_id=request.project_id,
            actor_id=request.actor.user_id,
            status="STARTED",
            provider=initial_resolved.provider_name,
            model=initial_resolved.model_name,
            prompt_version="v1",
        )
        db.add(run)
        # Commit STARTED so the DB connection is returned to the pool before
        # the LLM call. The success / failure paths below open new short
        # transactions on the same session.
        db.commit()
        run_id = run.id
        try:
            outcome = self._run_chat_workflow(
                request=compact_request,
                planner_context=planner_context,
            )
            generated = outcome.result
            resolved = outcome.resolved
            prompt_version = outcome.prompt_version

            suggestion_id = str(uuid4())
            db.add(
                AISuggestion(
                    id=suggestion_id,
                    run_id=run_id,
                    feature="chat-respond",
                    project_id=request.project_id,
                    entity_type="PROJECT",
                    entity_id=project_id,
                    result_json=generated.model_dump(by_alias=True, mode="json"),
                ),
            )
            run.provider = resolved.provider_name
            run.model = resolved.model_name
            run.status = "READY"
            run.completed_at = datetime.now(UTC)
            run.prompt_version = prompt_version
            db.commit()
            duration_ms = round((perf_counter() - started_at) * 1000, 2)
            logger.info(
                "AI workflow completed feature=%s request_id=%s suggestion_id=%s provider=%s model=%s duration_ms=%s",
                "chat-respond",
                request.request_id,
                suggestion_id,
                resolved.provider_name,
                resolved.model_name,
                duration_ms,
            )
            return AiExecuteResponse[ChatRespondDto](
                suggestion_id=suggestion_id,
                feature="chat-respond",
                status="READY",
                provider=resolved.provider_name,
                model=resolved.model_name,
                prompt_version=prompt_version,
                warnings=generated.warnings,
                result=generated,
            )
        except Exception as exc:
            self._commit_run_failure(db, run_id, exc, fallback_audit={
                "feature": "chat-respond",
                "project_id": request.project_id,
                "actor_id": request.actor.user_id,
                "provider": resolved.provider_name,
                "model": resolved.model_name,
                "prompt_version": run.prompt_version if run.prompt_version else "v1",
                "request_id": request.request_id,
            })
            duration_ms = round((perf_counter() - started_at) * 1000, 2)
            logger.exception(
                "AI workflow failed feature=%s request_id=%s project_id=%s provider=%s model=%s duration_ms=%s",
                "chat-respond",
                request.request_id,
                request.project_id,
                resolved.provider_name,
                resolved.model_name,
                duration_ms,
            )
            raise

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

    def execute_plan_generate(
        self,
        db: Session,
        request: AiExecuteRequest[PlanGenerateRequest],
    ) -> AiExecuteResponse[BacklogPlanDraftDto]:
        project_id = self._require_project_id(request)
        planner_context = self._compact_planner_context(
            self.internal_client.get_planner_context(project_id, request.request_id),
        )
        compact_payload = request.payload.model_copy(
            update={
                "prompt": self._trim_text(request.payload.prompt, MAX_COPILOT_MESSAGE_CHARS) or "",
                "attachments": self._compact_planner_attachments(request.payload.attachments),
            },
        )
        warnings = [
            f"{attachment.name} was attached as metadata only, so the planner could not read its full contents."
            for attachment in compact_payload.attachments
            if attachment.extraction_status != "TEXT_EXTRACTED"
        ]
        chat_request = AiExecuteRequest[ChatRespondRequest](
            request_id=request.request_id,
            feature="chat-respond",
            project_id=request.project_id,
            actor=request.actor,
            payload=ChatRespondRequest(
                message=self._message_from_plan_prompt(compact_payload.prompt, compact_payload.attachments),
                conversation=[],
                current_draft=None,
                mode="AGENT",
                intent="CREATE_FULL_PLAN",
            ),
            context_hints=request.context_hints,
        )
        outcome = self._run_chat_workflow(
            request=chat_request,
            planner_context=planner_context,
            force_intent="CREATE_FULL_PLAN",
            allow_clarification=False,
            prompt_version="v1",
        )
        proposal = outcome.result.proposal
        if proposal is None:
            raise ServiceError(
                status_code=502,
                error="provider_schema_mismatch",
                detail="Planner generation completed without a backlog proposal.",
                retryable=True,
                service=outcome.resolved.provider_name,
                extra={"schema": BacklogPlanDraftDto.__name__},
            )
        return self._persist_without_generation(
            db,
            request,
            proposal,
            feature="plan-generate",
            entity_type="PROJECT",
            entity_id=project_id,
            warnings=[*warnings, *outcome.result.warnings],
        )

    def execute_plan_revise(
        self,
        db: Session,
        request: AiExecuteRequest[PlanReviseRequest],
    ) -> AiExecuteResponse[BacklogPlanDraftDto]:
        project_id = self._require_project_id(request)
        planner_context = self._compact_planner_context(
            self.internal_client.get_planner_context(project_id, request.request_id),
        )
        compact_payload = request.payload.model_copy(
            update={
                "feedback": self._trim_text(request.payload.feedback, MAX_COPILOT_MESSAGE_CHARS) or "",
                "current_draft": self._compact_backlog_plan_draft(request.payload.current_draft)
                or request.payload.current_draft,
            },
        )
        chat_request = AiExecuteRequest[ChatRespondRequest](
            request_id=request.request_id,
            feature="chat-respond",
            project_id=request.project_id,
            actor=request.actor,
            payload=ChatRespondRequest(
                message=compact_payload.feedback,
                conversation=[],
                current_draft=compact_payload.current_draft,
                mode="AGENT",
                intent="REVISE_DRAFT",
            ),
            context_hints=request.context_hints,
        )
        outcome = self._run_chat_workflow(
            request=chat_request,
            planner_context=planner_context,
            force_intent="REVISE_DRAFT",
            allow_clarification=False,
            prompt_version="v1",
        )
        proposal = outcome.result.proposal
        if proposal is None:
            raise ServiceError(
                status_code=502,
                error="provider_schema_mismatch",
                detail="Planner revision completed without a backlog proposal.",
                retryable=True,
                service=outcome.resolved.provider_name,
                extra={"schema": BacklogPlanDraftDto.__name__},
            )
        return self._persist_without_generation(
            db,
            request,
            proposal,
            feature="plan-revise",
            entity_type="PROJECT",
            entity_id=project_id,
            warnings=outcome.result.warnings,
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

    def execute_estimate_story_points(
        self,
        db: Session,
        request: AiExecuteRequest[EstimatePointsRequest],
    ) -> AiExecuteResponse[EstimatePointsResultDto]:
        history = self._normalize_estimate_history(request.payload.estimate_history)
        issues_data = [
            {
                "id": i.id,
                "title": i.title,
                "description": i.description or "",
                "type": i.type,
                "similar_issues": [
                    item.model_dump(by_alias=True, mode="json")
                    for item in self._find_similar_estimate_history(db, request, i, history)
                ],
            }
            for i in request.payload.issues
        ]

        def transform(model: EstimatePointsResultDto) -> EstimatePointsResultDto:
            return self._shape_estimate_result(model, request.payload.issues, issues_data)

        return self._execute_structured(
            db,
            request,
            response_model=EstimatePointsResultDto,
            plan=FeaturePlan(
                feature="estimate-story-points",
                prompt_feature="estimate_points",
                prompt_version="v1",
                model_tier="reasoning",
                fallback_model_tiers=("fast",),
                entity_type="ISSUE",
                max_output_tokens=2_500,
            ),
            prompt_context={"issues": issues_data},
            result_transform=transform,
        )

    _ESTIMATE_SCALE = (1, 2, 3, 5, 8, 13, 20)

    @staticmethod
    def _normalize_estimate_history(raw_history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        for raw in raw_history:
            story_points = raw.get("storyPoints") if "storyPoints" in raw else raw.get("story_points")
            try:
                points = int(story_points) if story_points is not None else None
            except (TypeError, ValueError):
                points = None
            if points is None:
                continue
            normalized.append({
                "id": str(raw.get("id") or ""),
                "title": str(raw.get("title") or ""),
                "description": str(raw.get("description") or ""),
                "type": str(raw.get("type") or "TASK"),
                "status": raw.get("status"),
                "priority": raw.get("priority"),
                "story_points": points,
                "sprint_name": raw.get("sprintName") or raw.get("sprint_name"),
            })
        return [item for item in normalized if item["id"] and item["title"]]

    def _find_similar_estimate_history(
        self,
        db: Session,
        request: AiExecuteRequest[EstimatePointsRequest],
        issue: Any,
        history: list[dict[str, Any]],
    ) -> list[EstimateSimilarIssue]:
        if not history or not request.project_id:
            return []
        history_by_id = {item["id"]: item for item in history}
        query = " ".join(part for part in [issue.title, issue.description or "", issue.type] if part).strip()
        similar: list[EstimateSimilarIssue] = []
        try:
            retrieval_results = self.retrieval_service.search(
                db,
                request.request_id,
                request.project_id,
                query,
                limit=12,
            )
        except Exception as exc:  # noqa: BLE001 - estimation should still work when the index is sparse/offline.
            logger.warning(
                "Story point comparable search failed; falling back to lexical matching request_id=%s detail=%s",
                request.request_id,
                exc,
            )
            retrieval_results = []

        for result in retrieval_results:
            match = history_by_id.get(result.entity_id)
            if not match or match["id"] == issue.id:
                continue
            similar.append(EstimateSimilarIssue(
                id=match["id"],
                title=match["title"],
                story_points=match["story_points"],
                status=match.get("status"),
                sprint_name=match.get("sprint_name"),
                similarity=float(result.score),
                why_similar=(result.snippet or "Vector search matched issue content.")[:220],
            ))
            if len(similar) >= 3:
                return similar

        if similar:
            return similar
        return self._lexical_estimate_matches(issue, history)

    def _lexical_estimate_matches(self, issue: Any, history: list[dict[str, Any]]) -> list[EstimateSimilarIssue]:
        query_terms = self._token_set(f"{issue.title} {issue.description or ''} {issue.type}")
        scored: list[tuple[float, dict[str, Any]]] = []
        for item in history:
            if item["id"] == issue.id:
                continue
            item_terms = self._token_set(f"{item['title']} {item['description']} {item['type']}")
            if not item_terms:
                continue
            overlap = len(query_terms & item_terms)
            if overlap == 0:
                continue
            score = overlap / max(len(query_terms | item_terms), 1)
            scored.append((score, item))
        scored.sort(key=lambda row: row[0], reverse=True)
        return [
            EstimateSimilarIssue(
                id=item["id"],
                title=item["title"],
                story_points=item["story_points"],
                status=item.get("status"),
                sprint_name=item.get("sprint_name"),
                similarity=round(score, 3),
                why_similar="Keyword fallback matched issue title/type terms.",
            )
            for score, item in scored[:3]
        ]

    @staticmethod
    def _token_set(value: str) -> set[str]:
        return {token for token in re.findall(r"[a-z0-9]{3,}", value.lower()) if token not in {"the", "and", "for", "with"}}

    def _shape_estimate_result(
        self,
        model: EstimatePointsResultDto,
        requested_issues: list[Any],
        issues_data: list[dict[str, Any]],
    ) -> EstimatePointsResultDto:
        model_by_id = {estimate.id: estimate for estimate in model.estimates}
        evidence_by_id = {
            issue["id"]: [
                EstimateSimilarIssue.model_validate(item)
                for item in issue.get("similar_issues", [])
            ]
            for issue in issues_data
        }
        estimates: list[IssueEstimate] = []
        for issue in requested_issues:
            raw = model_by_id.get(issue.id)
            evidence = evidence_by_id.get(issue.id, [])
            comparable_count = len(evidence)
            story_points = self._normalize_story_points(raw.story_points if raw else None)
            confidence = self._estimate_confidence(raw.confidence if raw else None, comparable_count)
            reasoning = (raw.reasoning if raw else "").strip()
            if not reasoning:
                reasoning = (
                    f"Compared with {comparable_count} similar estimated issue(s)."
                    if comparable_count
                    else "Low confidence: no comparable estimated issue history was available."
                )
            estimates.append(IssueEstimate(
                id=issue.id,
                story_points=story_points,
                reasoning=reasoning,
                confidence=confidence,
                similar_issues=evidence,
                signals=EstimateSignals(
                    comparable_count=comparable_count,
                    history_coverage="ENOUGH" if comparable_count >= 3 else "SPARSE" if comparable_count else "NONE",
                    used_fallback_scale=comparable_count == 0,
                ),
            ))
        return EstimatePointsResultDto(estimates=estimates)

    def _normalize_story_points(self, value: int | None) -> int | None:
        if value is None:
            return None
        try:
            points = int(value)
        except (TypeError, ValueError):
            return None
        return min(self._ESTIMATE_SCALE, key=lambda allowed: abs(allowed - points))

    @staticmethod
    def _estimate_confidence(raw_confidence: str | None, comparable_count: int) -> str:
        normalized = (raw_confidence or "").upper()
        if comparable_count <= 0:
            return "LOW"
        if comparable_count < 3 and normalized == "HIGH":
            return "MEDIUM"
        return normalized if normalized in {"LOW", "MEDIUM", "HIGH"} else "MEDIUM"

    _PRIORITY_ORDER = {"HIGHEST": 0, "CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3, "LOWEST": 4}
    _PRIORITY_LABELS = {
        "HIGHEST": "Highest priority",
        "CRITICAL": "Critical priority",
        "HIGH": "High priority",
        "MEDIUM": "Medium priority",
        "LOW": "Low priority",
        "LOWEST": "Lowest priority",
    }
    _DEFAULT_POINTS = 3
    _SCOPE_FALLBACK_MODEL = "deterministic-scope-v1"

    @staticmethod
    def _normalize_scope_candidate(raw: dict[str, Any]) -> dict[str, Any]:
        story_points = raw.get("storyPoints")
        try:
            normalized_points = int(story_points) if story_points is not None else None
        except (TypeError, ValueError):
            normalized_points = None
        effective_points = raw.get("effectivePoints") or raw.get("effective_points") or normalized_points
        try:
            normalized_effective_points = int(effective_points) if effective_points is not None else None
        except (TypeError, ValueError):
            normalized_effective_points = None
        deterministic_signals = raw.get("deterministicSignals") or raw.get("deterministic_signals") or []
        blocked_by = raw.get("blockedBy") or raw.get("blocked_by") or []
        unblocks = raw.get("unblocks") or []
        return {
            "id": str(raw.get("id") or ""),
            "title": raw.get("title") or "",
            "type": raw.get("type") or "TASK",
            "priority": raw.get("priority") or "MEDIUM",
            "story_points": normalized_points,
            "effective_points": normalized_effective_points,
            "epic_name": raw.get("epicName"),
            "deterministic_signals": [str(signal) for signal in deterministic_signals],
            "blocked_by": [str(blocker) for blocker in blocked_by],
            "unblocks": [str(target) for target in unblocks],
        }

    def execute_suggest_sprint_scope(
        self,
        db: Session,
        request: AiExecuteRequest[SuggestSprintScopeRequest],
    ) -> AiExecuteResponse[SuggestSprintScopeResultDto]:
        payload = request.payload
        remaining = payload.capacity_target - payload.current_points
        if remaining <= 0:
            return self._scope_fallback_response(
                db,
                request,
                selected=[],
                projected_points=payload.current_points,
                warnings=[*payload.deterministic_warnings, "Sprint is already at capacity."],
                headline="Sprint is already at capacity",
            )

        normalized_candidates = [self._normalize_scope_candidate(c) for c in payload.candidates[:10]]
        if not normalized_candidates:
            return self._scope_fallback_response(
                db,
                request,
                selected=[],
                projected_points=payload.current_points,
                warnings=[*payload.deterministic_warnings, "No backlog candidates available."],
                headline="No backlog candidates available",
            )

        candidate_lookup = {c["id"]: c for c in normalized_candidates if c["id"]}

        def transform(model: SuggestSprintScopeResultDto) -> SuggestSprintScopeResultDto:
            return self._shape_scope_result(
                model,
                candidate_lookup=candidate_lookup,
                remaining=remaining,
                current_points=payload.current_points,
                deterministic_warnings=payload.deterministic_warnings,
            )

        try:
            return self._execute_structured(
                db,
                request,
                response_model=SuggestSprintScopeResultDto,
                plan=FeaturePlan(
                    feature="suggest-sprint-scope",
                    prompt_feature="suggest_sprint_scope",
                    prompt_version="v1",
                    model_tier="reasoning",
                    fallback_model_tiers=("fast",),
                    entity_type="SPRINT",
                    max_output_tokens=1_500,
                ),
                prompt_context={
                    "sprint_goal": payload.sprint_goal,
                    "capacity_target": payload.capacity_target,
                    "current_points": payload.current_points,
                    "velocity_history": payload.velocity_history,
                    "candidates": normalized_candidates,
                    "deterministic_warnings": payload.deterministic_warnings,
                },
                entity_id=payload.sprint_id,
                result_transform=transform,
            )
        except ServiceError as exc:
            if not exc.retryable and exc.status_code not in {502, 503, 504}:
                raise
            logger.warning(
                "Sprint scope AI provider failed; returning deterministic priority shortlist request_id=%s detail=%s",
                request.request_id,
                exc.detail,
            )
            return self._scope_deterministic_fallback(db, request, normalized_candidates, exc)

    def _shape_scope_result(
        self,
        model: SuggestSprintScopeResultDto,
        *,
        candidate_lookup: dict[str, dict[str, Any]],
        remaining: int,
        current_points: int,
        deterministic_warnings: list[str],
    ) -> SuggestSprintScopeResultDto:
        clean: list[ScopeCandidate] = []
        seen: set[str] = set()
        total_added = 0
        for suggestion in model.suggestions:
            issue_id = suggestion.issue_id
            if not issue_id or issue_id in seen or issue_id not in candidate_lookup:
                continue
            seen.add(issue_id)
            candidate = candidate_lookup[issue_id]
            raw_points = candidate.get("story_points")
            already_estimated = raw_points is not None
            effective_points = candidate.get("effective_points")
            if effective_points is None:
                effective_points = raw_points if already_estimated else self._DEFAULT_POINTS
            if total_added + effective_points > remaining:
                continue
            remaining_before = remaining - total_added
            total_added += effective_points
            remaining_after = remaining - total_added
            reasoning = (suggestion.reasoning or "").strip() or self._PRIORITY_LABELS.get(
                candidate.get("priority", "MEDIUM"),
                "Aligned with sprint goal",
            )
            deterministic_signals = list(candidate.get("deterministic_signals") or [])
            fit_signal = f"Fits {effective_points} of {remaining_before} pts remaining"
            if fit_signal not in deterministic_signals:
                deterministic_signals.insert(0, fit_signal)
            clean.append(ScopeCandidate(
                issue_id=issue_id,
                title=candidate.get("title") or suggestion.title,
                story_points=effective_points,
                rank=len(clean) + 1,
                reasoning=reasoning,
                already_estimated=already_estimated,
                deterministic_signals=deterministic_signals,
                fit={
                    "remainingBefore": remaining_before,
                    "pointsAdded": effective_points,
                    "remainingAfter": remaining_after,
                },
                blocked_by=list(candidate.get("blocked_by") or []),
                unblocks=list(candidate.get("unblocks") or []),
                selection_source="DETERMINISTIC_AND_LLM",
            ))

        warnings = [*deterministic_warnings, *list(model.warnings)]
        unestimated = sum(1 for c in clean if not c.already_estimated)
        if unestimated:
            warnings.append(
                f"{unestimated} issue(s) lack estimates; assumed {self._DEFAULT_POINTS} pts each."
            )
        if not clean:
            warnings.append("No suggestions fit within remaining capacity.")

        projected_points = current_points + total_added
        default_headline = (
            f"Suggested {len(clean)} issue(s) totalling ~{total_added} pts"
            if clean
            else "No scope suggestions"
        )
        headline = (model.headline or "").strip() or default_headline

        return SuggestSprintScopeResultDto(
            headline=headline,
            suggestions=clean,
            projected_points=projected_points,
            warnings=warnings,
        )

    def _scope_deterministic_fallback(
        self,
        db: Session,
        request: AiExecuteRequest[SuggestSprintScopeRequest],
        normalized_candidates: list[dict[str, Any]],
        error: ServiceError,
    ) -> AiExecuteResponse[SuggestSprintScopeResultDto]:
        payload = request.payload
        remaining = payload.capacity_target - payload.current_points
        ordered = sorted(
            normalized_candidates,
            key=lambda c: self._PRIORITY_ORDER.get(c.get("priority", "LOW"), 3),
        )
        selected: list[ScopeCandidate] = []
        total_added = 0
        for c in ordered:
            raw_points = c.get("story_points")
            already_estimated = raw_points is not None
            effective_points = c.get("effective_points")
            if effective_points is None:
                effective_points = raw_points if already_estimated else self._DEFAULT_POINTS
            if total_added + effective_points > remaining:
                continue
            remaining_before = remaining - total_added
            total_added += effective_points
            remaining_after = remaining - total_added
            deterministic_signals = list(c.get("deterministic_signals") or [])
            fit_signal = f"Fits {effective_points} of {remaining_before} pts remaining"
            if fit_signal not in deterministic_signals:
                deterministic_signals.insert(0, fit_signal)
            priority = c.get("priority", "MEDIUM")
            selected.append(ScopeCandidate(
                issue_id=c.get("id") or "",
                title=c.get("title") or None,
                story_points=effective_points,
                rank=len(selected) + 1,
                reasoning=self._PRIORITY_LABELS.get(priority, priority),
                already_estimated=already_estimated,
                deterministic_signals=deterministic_signals,
                fit={
                    "remainingBefore": remaining_before,
                    "pointsAdded": effective_points,
                    "remainingAfter": remaining_after,
                },
                blocked_by=list(c.get("blocked_by") or []),
                unblocks=list(c.get("unblocks") or []),
                selection_source="DETERMINISTIC_FALLBACK",
            ))

        warnings = [
            *payload.deterministic_warnings,
            "The online AI provider did not answer in time, so NovaTask returned a deterministic priority-ordered shortlist.",
            error.detail,
        ]
        unestimated = sum(1 for c in selected if not c.already_estimated)
        if unestimated:
            warnings.append(f"{unestimated} issue(s) lack estimates; assumed {self._DEFAULT_POINTS} pts each.")
        if not selected:
            warnings.append("No candidates fit within remaining capacity.")

        headline = (
            f"Suggested {len(selected)} issue(s) totalling ~{total_added} pts"
            if selected
            else "No scope suggestions"
        )
        return self._scope_fallback_response(
            db,
            request,
            selected=selected,
            projected_points=payload.current_points + total_added,
            warnings=warnings,
            headline=headline,
        )

    def _scope_fallback_response(
        self,
        db: Session,
        request: AiExecuteRequest[SuggestSprintScopeRequest],
        *,
        selected: list[ScopeCandidate],
        projected_points: int,
        warnings: list[str],
        headline: str,
    ) -> AiExecuteResponse[SuggestSprintScopeResultDto]:
        run = AIRun(
            feature="suggest-sprint-scope",
            project_id=request.project_id,
            actor_id=request.actor.user_id,
            status="READY",
            provider="nvidia",
            model=self._SCOPE_FALLBACK_MODEL,
            prompt_version="v1",
            completed_at=datetime.now(UTC),
        )
        db.add(run)
        db.flush()
        suggestion_id = str(uuid4())
        result = SuggestSprintScopeResultDto(
            headline=headline,
            suggestions=selected,
            projected_points=projected_points,
            warnings=warnings,
        )
        entity_id = request.payload.sprint_id or request.project_id or request.request_id
        db.add(
            AISuggestion(
                id=suggestion_id,
                run_id=run.id,
                feature="suggest-sprint-scope",
                project_id=request.project_id,
                entity_type="SPRINT",
                entity_id=entity_id,
                result_json=result.model_dump(by_alias=True, mode="json"),
            ),
        )
        db.flush()
        return AiExecuteResponse[SuggestSprintScopeResultDto](
            suggestion_id=suggestion_id,
            feature="suggest-sprint-scope",
            status="READY",
            provider="nvidia",
            model=self._SCOPE_FALLBACK_MODEL,
            prompt_version="v1",
            warnings=warnings,
            result=result,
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
        issue_profile = self._assignment_issue_profile(issue.title, issue.description, issue.labels)
        ranked = self._rank_assignment_candidates(issue_profile, members.members)
        try:
            return self._execute_structured(
                db,
                request,
                response_model=AssignmentSuggestionResultDto,
                plan=FeaturePlan(
                    feature="assignment-suggest",
                    prompt_feature="assignment",
                    prompt_version="v1",
                    model_tier="reasoning",
                    fallback_model_tiers=("fast",),
                    entity_type="ISSUE",
                    max_output_tokens=1_000,
                    provider_timeout_seconds=ASSIGNMENT_PROVIDER_TIMEOUT_SECONDS,
                ),
                prompt_context={
                    "issue_context": self._compact_assignment_issue_context(issue, issue_profile),
                    "candidate_suggestions": [candidate.as_dict() for candidate in ranked],
                },
                entity_id=request.payload.issue_id,
                result_transform=lambda model: model.model_copy(update={"issue_id": request.payload.issue_id}),
            )
        except ServiceError as exc:
            if not exc.retryable and exc.status_code not in {502, 503, 504}:
                raise
            logger.warning(
                "Assignment AI provider failed; returning deterministic shortlist feature=%s request_id=%s detail=%s",
                "assignment-suggest",
                request.request_id,
                exc.detail,
            )
            return self._assignment_fallback_response(db, request, issue, ranked, exc)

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

    def execute_sprint_report(
        self,
        db: Session,
        request: AiExecuteRequest[SprintReportRequest],
        sprint_id: str,
    ) -> AiExecuteResponse[SprintReportNarrativeDto]:
        project_id = self._require_project_id(request)
        sprint_context = self.internal_client.get_sprint_context(
            project_id,
            sprint_id,
            request.request_id,
        )
        return self._execute_structured(
            db,
            request,
            response_model=SprintReportNarrativeDto,
            plan=FeaturePlan(
                feature="sprint-report",
                prompt_feature="sprint_report",
                prompt_version="v1",
                model_tier="reasoning",
                fallback_model_tiers=("fast",),
                entity_type="SPRINT",
                max_output_tokens=1_100,
                provider_timeout_seconds=SPRINT_REPORT_PROVIDER_TIMEOUT_SECONDS,
            ),
            prompt_context={
                "sprint_context": sprint_context.as_dict(),
                "metrics": request.payload.metrics.as_dict(),
            },
            entity_id=sprint_id,
        )

    def execute_onboarding_briefing(
        self,
        db: Session,
        request: AiExecuteRequest[OnboardingBriefingRequest],
    ) -> AiExecuteResponse[OnboardingBriefingDto]:
        project_id = self._require_project_id(request)
        member_id = request.payload.member_id
        context = self.internal_client.get_onboarding_context(
            project_id,
            member_id,
            request.request_id,
        )

        candidate_lookup = {
            candidate.user_id: candidate
            for candidate in context.team_pointer_candidates
        }
        quick_win_lookup = {win.issue_id: win for win in context.quick_wins}
        epic_lookup = {epic.id: epic for epic in context.active_epics}

        active_sprint_ids = {context.active_sprint.id} if context.active_sprint else set()
        epic_ids = {epic.id for epic in context.active_epics}
        issue_ids = {issue.issue_id for issue in context.member_focus}
        focus_epics_in_active_sprint = {
            issue.epic_id
            for issue in context.member_focus
            if issue.epic_id and context.active_sprint and issue.sprint_id == context.active_sprint.id
        }
        audit_refs = {
            ref
            for audit in context.recent_audit
            for ref in (audit.audit_id, audit.entity_id)
            if ref
        }

        def _valid_source_refs(source: str, refs: list[str]) -> list[str]:
            if source == "INFERRED":
                return []
            allowed = {
                "ISSUE": issue_ids,
                "EPIC": epic_ids,
                "SPRINT": active_sprint_ids,
                "AUDIT": audit_refs,
                "COMMENT": set(),
            }.get(source, set())
            return [ref for ref in refs if ref in allowed]

        def _sanitize_bullet(bullet):
            refs = _valid_source_refs(bullet.source, bullet.source_refs)
            return bullet.model_copy(update={"source_refs": refs})

        def _thin_epic_reason(reason: str) -> bool:
            normalized = reason.strip().lower()
            if not normalized:
                return True
            thin_fragments = (
                "open issue",
                "open issues",
                "issue count",
                "status is",
                "currently active",
                "in progress",
            )
            return any(fragment in normalized for fragment in thin_fragments)

        def _fallback_epic_reason(epic_id: str) -> str:
            truth = epic_lookup[epic_id]
            if context.active_sprint and epic_id in focus_epics_in_active_sprint:
                return f"Linked to {context.active_sprint.name}; review its sprint work before taking on related issues."
            if truth.assignee_display_name:
                return f"{truth.assignee_display_name} owns this epic, making them the first context path for related work."
            if truth.description:
                return "The epic description carries the user impact; read it before changing related work."
            return "Ownership or risk is unclear, so confirm the handoff path before joining this work."

        def _sanitize_epics(epics: list[EpicBriefDto]) -> list[EpicBriefDto]:
            corrected: list[EpicBriefDto] = []
            seen: set[str] = set()
            for epic in epics:
                truth = epic_lookup.get(epic.id)
                if truth is None or epic.id in seen:
                    continue
                seen.add(epic.id)
                reason = epic.why_it_matters.strip()
                if _thin_epic_reason(reason):
                    reason = _fallback_epic_reason(epic.id)
                corrected.append(epic.model_copy(update={
                    "id": truth.id,
                    "title": truth.title,
                    "status": truth.status,
                    "why_it_matters": reason,
                }))
            return corrected[:5]

        # Deterministic pass-throughs — server-of-truth values overwrite whatever the LLM emits.
        past_highlights: list[BriefingBulletDto] = []
        for epic in context.active_epics:
            if epic.status == "DONE":
                past_highlights.append(
                    BriefingBulletDto(text=epic.title, source="EPIC", source_refs=[epic.id])
                )
        past_highlights = past_highlights[:4]

        upcoming_goals: list[BriefingBulletDto] = []
        for epic in context.active_epics:
            if epic.status == "TODO":
                upcoming_goals.append(
                    BriefingBulletDto(text=epic.title, source="EPIC", source_refs=[epic.id])
                )
        upcoming_goals = upcoming_goals[:4]

        sprint_cadence = (
            SprintCadenceDto(
                days_remaining=context.sprint_cadence.days_remaining,
                sprint_length_days=context.sprint_cadence.sprint_length_days,
                recent_velocities=list(context.sprint_cadence.recent_velocities),
                average_velocity=context.sprint_cadence.average_velocity,
            )
            if context.sprint_cadence is not None
            else None
        )

        def _sanitize_llm(model: OnboardingBriefingLlmDto) -> OnboardingBriefingLlmDto:
            corrected_pointers: list[TeammatePointerDto] = []
            for pointer in model.team_pointers:
                truth = candidate_lookup.get(pointer.user_id)
                if truth is None:
                    # The LLM invented a teammate that wasn't in the candidate list — drop it.
                    continue
                corrected_pointers.append(
                    pointer.model_copy(update={
                        "user_id": truth.user_id,
                        "display_name": truth.display_name or pointer.display_name,
                        "role": truth.role,
                        "source": truth.source,
                    })
                )
            corrected_quick_wins: list[QuickWinDto] = []
            for win in model.quick_wins:
                truth = quick_win_lookup.get(win.issue_id)
                if truth is None:
                    # LLM fabricated a quick-win issue id — drop it.
                    continue
                corrected_quick_wins.append(win.model_copy(update={
                    "issue_id": truth.issue_id,
                    "title": truth.title,
                    "type": truth.type,
                    "priority": truth.priority,
                    "story_points": truth.story_points,
                    "effort_label": truth.effort_label,
                    "epic_title": truth.epic_title,
                }))
            suggested_next_steps = [_sanitize_bullet(item) for item in model.suggested_next_steps]
            if context.project_maturity == "ACTIVE":
                suggested_next_steps = []
            return model.model_copy(update={
                "team_pointers": corrected_pointers,
                "quick_wins": corrected_quick_wins,
                "active_epics": _sanitize_epics(model.active_epics),
                "suggested_next_steps": suggested_next_steps,
            })

        llm_response = self._execute_structured(
            db,
            request,
            response_model=OnboardingBriefingLlmDto,
            plan=FeaturePlan(
                feature="onboarding-briefing",
                prompt_feature="onboarding_briefing",
                prompt_version="v1",
                model_tier="reasoning",
                fallback_model_tiers=("fast",),
                entity_type="PROJECT",
                max_output_tokens=2_000,
                provider_timeout_seconds=ONBOARDING_BRIEFING_PROVIDER_TIMEOUT_SECONDS,
            ),
            prompt_context={
                "context": context.as_dict(),
                "project_maturity": context.project_maturity,
            },
            entity_id=project_id,
            result_transform=_sanitize_llm,
        )

        llm_result = llm_response.result
        public_result = OnboardingBriefingDto(
            headline=llm_result.headline,
            project_summary=llm_result.project_summary,
            active_sprint=llm_result.active_sprint,
            active_epics=llm_result.active_epics,
            past_highlights=past_highlights,
            team_pointers=llm_result.team_pointers,
            suggested_next_steps=llm_result.suggested_next_steps,
            quick_wins=llm_result.quick_wins,
            upcoming_goals=upcoming_goals,
            sprint_cadence=sprint_cadence,
            project_maturity=context.project_maturity,
            generated_at=datetime.now(UTC).isoformat(),
        )
        return AiExecuteResponse[OnboardingBriefingDto](
            suggestion_id=llm_response.suggestion_id,
            feature=llm_response.feature,
            status=llm_response.status,
            provider=llm_response.provider,
            model=llm_response.model,
            prompt_version=llm_response.prompt_version,
            warnings=llm_response.warnings,
            result=public_result,
        )

    def execute_intake_triage(
        self,
        db: Session,
        request: AiExecuteRequest[IntakeTriageRequest],
        submission_id: str,
    ) -> AiExecuteResponse[IntakeTriageDto]:
        submission = self._compact_intake_submission_context(
            self.internal_client.get_intake_submission(submission_id, request.request_id),
        )
        return self._execute_structured(
            db,
            request,
            response_model=IntakeTriageDto,
            plan=FeaturePlan(
                feature="intake-triage",
                prompt_feature="intake_triage",
                prompt_version="v1",
                model_tier="reasoning",
                fallback_model_tiers=("fast",),
                entity_type="INTAKE_SUBMISSION",
                max_output_tokens=850,
                provider_timeout_seconds=INTAKE_TRIAGE_PROVIDER_TIMEOUT_SECONDS,
            ),
            prompt_context={"submission_context": submission.as_dict()},
            entity_id=submission_id,
            result_transform=lambda model: model.model_copy(update={"submission_id": submission_id}),
        )

    def execute_intake_form_draft(
        self,
        db: Session,
        request: AiExecuteRequest[IntakeFormDraftRequest],
    ) -> AiExecuteResponse[IntakeFormDraftDto]:
        project_id = self._require_project_id(request)
        snapshot = self.internal_client.get_project_snapshot(project_id, request.request_id)
        members = self.internal_client.get_project_members(project_id, request.request_id)
        compact_prompt = self._trim_text(request.payload.prompt, MAX_INTAKE_FORM_PROMPT_CHARS) or ""
        return self._execute_structured(
            db,
            request,
            response_model=IntakeFormDraftDto,
            plan=FeaturePlan(
                feature="intake-form-draft",
                prompt_feature="intake_form_draft",
                prompt_version="v1",
                model_tier="reasoning",
                fallback_model_tiers=("fast",),
                entity_type="PROJECT",
                max_output_tokens=1_100,
                provider_timeout_seconds=INTAKE_FORM_PROVIDER_TIMEOUT_SECONDS,
            ),
            prompt_context={
                "prompt": compact_prompt,
                "project_name": snapshot.name,
                "project_description": self._trim_text(
                    snapshot.description,
                    MAX_INTAKE_FORM_PROJECT_DESCRIPTION_CHARS,
                ) or "",
                "members": [self._compact_project_member(member).as_dict() for member in members.members[:MAX_INTAKE_FORM_MEMBERS]],
            },
            entity_id=project_id,
            result_transform=self._finalize_intake_form_draft,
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

    def execute_comment_summary(
        self,
        db: Session,
        request: AiExecuteRequest[IssueSummaryRequest],
        issue_id: str,
    ) -> AiExecuteResponse[CommentSummaryDto]:
        project_id = self._require_project_id(request)
        issue = self.internal_client.get_issue_context(project_id, issue_id, request.request_id)
        return self._execute_structured(
            db,
            request,
            response_model=CommentSummaryDto,
            plan=FeaturePlan(
                feature="comment-summary",
                prompt_feature="comment_summary",
                prompt_version="v1",
                model_tier="fast",
                entity_type="ISSUE",
            ),
            prompt_context={
                "issue_context": issue.as_dict(),
                "comment_texts": [comment.as_dict() for comment in issue.comments],
            },
            entity_id=issue_id,
            result_transform=lambda model: model.model_copy(update={"issue_id": issue_id}),
        )

    def execute_discussion_summary(
        self,
        db: Session,
        request: AiExecuteRequest[IssueSummaryRequest],
        issue_id: str,
    ) -> AiExecuteResponse[CommentSummaryDto]:
        return self.execute_comment_summary(db, request, issue_id)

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
        empty_result = SemanticSearchDto(query=request.payload.query, results=[], answer=None)
        if not results:
            return self._persist_without_generation(
                db,
                request,
                empty_result,
                feature="semantic-search",
                entity_type="PROJECT",
                entity_id=request.project_id or request.request_id,
                warnings=["No indexed content matched the query."],
            )
        result = SemanticSearchDto(query=request.payload.query, results=results, answer=None)
        return self._persist_without_generation(
            db,
            request,
            result,
            feature="semantic-search",
            entity_type="PROJECT",
            entity_id=project_id,
            warnings=["Search results were returned without generated answer text."],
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
        response_warnings: list[str] | None = None,
    ) -> AiExecuteResponse[SchemaT]:
        started_at = perf_counter()

        idempotency_key = idempotency.get_current_idempotency_key()
        cached_response = idempotency.lookup(
            db, feature=plan.feature, key=idempotency_key
        )
        if cached_response is not None:
            logger.info(
                "Idempotency cache hit feature=%s request_id=%s key=%s",
                plan.feature,
                request.request_id,
                idempotency_key,
            )
            return AiExecuteResponse[response_model].model_validate(cached_response)

        initial_resolved = self.provider_registry.resolve_chat_model(plan.feature, plan.model_tier)
        resolved = initial_resolved
        logger.info(
            "AI workflow started feature=%s request_id=%s project_id=%s actor_id=%s provider=%s model=%s",
            plan.feature,
            request.request_id,
            request.project_id,
            request.actor.user_id,
            initial_resolved.provider_name,
            initial_resolved.model_name,
        )
        run = AIRun(
            feature=plan.feature,
            project_id=request.project_id,
            actor_id=request.actor.user_id,
            status="STARTED",
            provider=initial_resolved.provider_name,
            model=initial_resolved.model_name,
            prompt_version=plan.prompt_version,
        )
        db.add(run)
        # Commit the STARTED row so the DB connection is released back to the
        # pool before the (potentially minute-long) LLM call. Holding a
        # connection through the provider call is what makes the pool
        # bottleneck under concurrent load.
        db.commit()
        run_id = run.id
        try:
            system_prompt, user_prompt, prompt_version = self.prompt_registry.render(
                plan.prompt_feature,
                plan.prompt_version,
                self._build_prompt_render_context(request, prompt_context),
            )
            generated, resolved = self._generate_structured_with_fallbacks(
                request=request,
                response_model=response_model,
                plan=plan,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
            if result_transform:
                generated = result_transform(generated)
            suggestion_id = str(uuid4())
            db.add(
                AISuggestion(
                    id=suggestion_id,
                    run_id=run_id,
                    feature=plan.feature,
                    project_id=request.project_id,
                    entity_type=plan.entity_type,
                    entity_id=entity_id or request.project_id or request.request_id,
                    result_json=generated.model_dump(by_alias=True, mode="json"),
                ),
            )
            run.provider = resolved.provider_name
            run.model = resolved.model_name
            run.status = "READY"
            run.completed_at = datetime.now(UTC)
            run.prompt_version = prompt_version
            db.commit()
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
            response = AiExecuteResponse[SchemaT](
                suggestion_id=suggestion_id,
                feature=plan.feature,
                status="READY",
                provider=resolved.provider_name,
                model=resolved.model_name,
                prompt_version=prompt_version,
                warnings=response_warnings or [],
                result=generated,
            )
            if idempotency_key:
                idempotency.store(
                    db,
                    feature=plan.feature,
                    key=idempotency_key,
                    response_json=response.model_dump(by_alias=True, mode="json"),
                )
            return response
        except Exception as exc:
            self._commit_run_failure(db, run_id, exc, fallback_audit={
                "feature": plan.feature,
                "project_id": request.project_id,
                "actor_id": request.actor.user_id,
                "provider": resolved.provider_name,
                "model": resolved.model_name,
                "prompt_version": plan.prompt_version,
                "request_id": request.request_id,
            })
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

    def _commit_run_failure(
        self,
        db: Session,
        run_id: str,
        error: BaseException,
        *,
        fallback_audit: dict[str, Any],
    ) -> None:
        """Mark a previously-STARTED run as FAILED in-session. If that commit
        fails (e.g., DB error left the session in an unusable state), fall
        back to inserting an audit row via a fresh session."""
        try:
            db.rollback()
            latest = db.get(AIRun, run_id)
            if latest is None:
                raise RuntimeError(f"AIRun {run_id} not found when recording failure")
            latest.status = "FAILED"
            latest.completed_at = datetime.now(UTC)
            latest.error_message = str(error)[: self._MAX_RUN_ERROR_MESSAGE_CHARS]
            db.commit()
            logger.warning(
                "Marked run FAILED in-session run_id=%s feature=%s",
                run_id,
                fallback_audit.get("feature"),
            )
        except Exception:
            logger.exception(
                "In-session failure commit failed; falling back to fresh-session audit run_id=%s",
                run_id,
            )
            self._persist_run_failure(error=error, **fallback_audit)

    def _generate_structured_with_fallbacks(
        self,
        *,
        request: AiExecuteRequest[Any],
        response_model: type[SchemaT],
        plan: FeaturePlan,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[SchemaT, Any]:
        tiers = (plan.model_tier, *plan.fallback_model_tiers)
        last_exc: Exception | None = None

        for index, tier in enumerate(tiers):
            resolved = self.provider_registry.resolve_chat_model(plan.feature, tier)
            repair_resolved = None
            if index + 1 < len(tiers):
                fallback_tier = tiers[index + 1]
                repair_resolved = self.provider_registry.resolve_chat_model(plan.feature, fallback_tier)
            try:
                generated = resolved.model.generate_structured(
                    [
                        PromptMessage(role="system", content=system_prompt),
                        PromptMessage(role="user", content=user_prompt),
                    ],
                    response_model,
                    ChatGenerationOptions(
                        model=resolved.model_name,
                        request_id=request.request_id,
                        temperature=0.0,
                        max_tokens=plan.max_output_tokens,
                        timeout_seconds=plan.provider_timeout_seconds,
                    ),
                    repair_model=repair_resolved.model if repair_resolved else None,
                    repair_options=(
                        ChatGenerationOptions(
                            model=repair_resolved.model_name,
                            request_id=request.request_id,
                            temperature=0.0,
                            max_tokens=plan.max_output_tokens,
                            timeout_seconds=plan.provider_timeout_seconds,
                        )
                        if repair_resolved
                        else None
                    ),
                )
                if index > 0:
                    logger.warning(
                        "AI workflow fallback succeeded feature=%s request_id=%s fallback_tier=%s provider=%s model=%s",
                        plan.feature,
                        request.request_id,
                        tier,
                        resolved.provider_name,
                        resolved.model_name,
                    )
                return generated, resolved
            except ServiceError as exc:
                last_exc = exc
                if index + 1 == len(tiers):
                    raise
                logger.warning(
                    "AI workflow attempt failed; trying fallback feature=%s request_id=%s tier=%s provider=%s model=%s detail=%s",
                    plan.feature,
                    request.request_id,
                    tier,
                    resolved.provider_name,
                    resolved.model_name,
                    exc.detail,
                )

        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"No chat model tiers configured for feature '{plan.feature}'.")

    def _classify_chat_intent(
        self,
        *,
        request: AiExecuteRequest[ChatRespondRequest],
        planner_context: AiPlannerContextDto,
        force_intent: str | None = None,
    ) -> ChatIntentDto:
        if force_intent:
            return ChatIntentDto(intent=force_intent)
        if request.payload.intent:
            return ChatIntentDto(intent=request.payload.intent)
        compact_context = {
            "planner_context": planner_context.as_dict(),
            "conversation": [turn.as_dict() for turn in request.payload.conversation[-4:]],
            "message": request.payload.message,
            "current_draft": request.payload.current_draft.as_dict() if request.payload.current_draft else None,
        }
        system_prompt, user_prompt, _ = self.prompt_registry.render(
            "chat_intent",
            "v1",
            self._build_prompt_render_context(request, compact_context),
        )
        try:
            intent, _ = self._generate_structured_with_fallbacks(
                request=request,
                response_model=ChatIntentDto,
                plan=FeaturePlan(
                    feature="chat-respond",
                    prompt_feature="chat_intent",
                    prompt_version="v1",
                    model_tier="fast",
                    entity_type="PROJECT",
                    fallback_model_tiers=("reasoning",),
                    max_output_tokens=128,
                    provider_timeout_seconds=self.provider_registry.settings.chat_respond_provider_timeout_seconds,
                ),
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
            return intent
        except ServiceError as exc:
            if self._should_surface_provider_failure(exc):
                raise
            logger.warning(
                "Chat intent classification failed; defaulting to ANSWER request_id=%s detail=%s",
                request.request_id,
                exc.detail,
            )
            return ChatIntentDto(intent="ANSWER")

    def _run_chat_workflow(
        self,
        *,
        request: AiExecuteRequest[ChatRespondRequest],
        planner_context: AiPlannerContextDto,
        force_intent: str | None = None,
        allow_clarification: bool = True,
        prompt_version: str = "v1",
    ) -> ChatWorkflowOutcome:
        intent = self._classify_chat_intent(
            request=request,
            planner_context=planner_context,
            force_intent=force_intent,
        )
        default_resolved = self.provider_registry.resolve_chat_model("chat-respond", "fast")

        if intent.intent == "OFF_TOPIC":
            return ChatWorkflowOutcome(
                result=ChatRespondDto(
                    intent="OFF_TOPIC",
                    reply="I can only help with planning and questions about this project. Let me know if you need help with sprints, epics, tasks, or anything related to the backlog.",
                    follow_up_questions=[],
                    proposal=None,
                    warnings=[],
                ),
                resolved=default_resolved,
                prompt_version=prompt_version,
            )

        if intent.intent == "ANSWER":
            reply, resolved = self._generate_answer(request=request, planner_context=planner_context)
            return ChatWorkflowOutcome(
                result=ChatRespondDto(
                    intent="ANSWER",
                    reply=reply,
                    follow_up_questions=[],
                    proposal=None,
                    warnings=[],
                ),
                resolved=resolved,
                prompt_version=prompt_version,
            )

        try:
            outcome = self._generate_proposal_for_intent(
                request=request,
                planner_context=planner_context,
                intent=intent,
            )
        except ServiceError as exc:
            if self._should_surface_provider_failure(exc):
                raise
            logger.warning(
                "Chat proposal generation failed; falling back to ANSWER request_id=%s intent=%s detail=%s",
                request.request_id,
                intent.intent,
                exc.detail,
            )
            reply, resolved = self._generate_answer(request=request, planner_context=planner_context)
            return ChatWorkflowOutcome(
                result=ChatRespondDto(
                    intent="ANSWER",
                    reply=reply,
                    follow_up_questions=[],
                    proposal=None,
                    warnings=["The AI had trouble generating a complete proposal and fell back to a conversational answer. You may want to retry."],
                ),
                resolved=resolved,
                prompt_version=prompt_version,
            )
        merged = self._merge_proposal_draft(
            current_draft=request.payload.current_draft,
            partial_draft=outcome.draft,
        )
        normalized = self._ensure_client_ids(merged)
        return ChatWorkflowOutcome(
            result=ChatRespondDto(
                intent=intent.intent,
                reply=self._build_proposal_reply(intent, normalized),
                follow_up_questions=[],
                proposal=normalized,
                warnings=outcome.warnings,
            ),
            resolved=outcome.resolved,
            prompt_version=prompt_version,
        )

    def _generate_proposal_for_intent(
        self,
        *,
        request: AiExecuteRequest[ChatRespondRequest],
        planner_context: AiPlannerContextDto,
        intent: ChatIntentDto,
    ) -> ProposalOutcome:
        if intent.intent == "CREATE_SPRINT":
            return self._generate_sprint_proposal(request, planner_context)
        if intent.intent == "CREATE_EPIC":
            return self._generate_epic_proposal(request, planner_context)
        if intent.intent == "CREATE_TASK":
            return self._generate_task_proposal(request, planner_context)
        if intent.intent == "CREATE_SUBTASK":
            return self._generate_subtask_proposal(request, planner_context)
        if intent.intent == "REVISE_DRAFT":
            return self._generate_revision_proposal(request, planner_context)
        return self._generate_full_plan_proposal(request, planner_context)

    def _generate_answer(
        self,
        *,
        request: AiExecuteRequest[ChatRespondRequest],
        planner_context: AiPlannerContextDto,
    ) -> tuple[str, Any]:
        compact_context = {
            "planner_context": planner_context.as_dict(),
            "conversation": [turn.as_dict() for turn in request.payload.conversation[-6:]],
            "current_draft": request.payload.current_draft.as_dict() if request.payload.current_draft else None,
            "message": request.payload.message,
        }
        system_prompt, user_prompt, _ = self.prompt_registry.render(
            "chat_answer",
            "v1",
            self._build_prompt_render_context(request, compact_context),
        )
        try:
            reply_obj, resolved = self._generate_structured_with_fallbacks(
                request=request,
                response_model=_ChatAnswerDto,
                plan=FeaturePlan(
                    feature="chat-respond",
                    prompt_feature="chat_answer",
                    prompt_version="v1",
                    model_tier="reasoning",
                    entity_type="PROJECT",
                    fallback_model_tiers=("fast",),
                    max_output_tokens=512,
                    provider_timeout_seconds=self.provider_registry.settings.chat_respond_provider_timeout_seconds,
                ),
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
            return reply_obj.reply, resolved
        except ServiceError as exc:
            if self._should_surface_provider_failure(exc):
                raise
            resolved = self.provider_registry.resolve_chat_model("chat-respond", "fast")
            return "I couldn't look that up right now. Try rephrasing or ask something more specific about the project.", resolved

    def _generate_sprint_proposal(
        self,
        request: AiExecuteRequest[ChatRespondRequest],
        planner_context: AiPlannerContextDto,
    ) -> ProposalOutcome:
        warnings: list[str] = []
        try:
            sprint, resolved, _ = self._generate_chat_stage(
                request=request,
                prompt_feature="chat_generate_sprint",
                response_model=BacklogPlanSprintDraftDto,
                context={
                    "message": request.payload.message,
                    "conversation": [turn.as_dict() for turn in request.payload.conversation],
                    "current_draft": request.payload.current_draft.as_dict() if request.payload.current_draft else None,
                    "planner_context": planner_context.as_dict(),
                    "active_sprint": planner_context.active_sprint.as_dict() if planner_context.active_sprint else None,
                },
                max_output_tokens=256,
            )
        except ServiceError as exc:
            if self._should_surface_provider_failure(exc):
                raise
            resolved = self.provider_registry.resolve_chat_model("chat-respond", "fast")
            sprint = self._fallback_sprint_draft(request.payload.message, planner_context, request.payload.current_draft)
            warnings.append("The AI had trouble generating the sprint and used a simplified fallback. Review it carefully.")
        return ProposalOutcome(
            draft=BacklogPlanDraftDto(
                summary=self._partial_summary(request, planner_context, "Sprint draft"),
                sprint=sprint,
                epics=[],
                backlog_items=[],
            ),
            resolved=resolved,
            warnings=warnings,
        )

    def _generate_epic_proposal(
        self,
        request: AiExecuteRequest[ChatRespondRequest],
        planner_context: AiPlannerContextDto,
    ) -> ProposalOutcome:
        warnings: list[str] = []
        used_fallback = False
        try:
            epic, resolved, _ = self._generate_chat_stage(
                request=request,
                prompt_feature="chat_generate_epic",
                response_model=BacklogPlanEpicDraftDto,
                context={
                    "message": request.payload.message,
                    "conversation": [turn.as_dict() for turn in request.payload.conversation],
                    "current_draft": request.payload.current_draft.as_dict() if request.payload.current_draft else None,
                    "planner_context": planner_context.as_dict(),
                },
                max_output_tokens=1500,
            )
        except ServiceError as exc:
            if self._should_surface_provider_failure(exc):
                raise
            resolved = self.provider_registry.resolve_chat_model("chat-respond", "fast")
            epic = self._fallback_epic_draft(request.payload.message, planner_context, request.payload.current_draft)
            used_fallback = True
            warnings.append("The AI had trouble generating the epic and used a simplified fallback. Review it carefully.")

        # Auto-expand: if the user asked for tasks but the epic came back empty,
        # run a follow-up expand call (same strategy as CREATE_FULL_PLAN).
        if not epic.issues and self._message_mentions_items(request.payload.message):
            logger.info(
                "Epic proposal returned 0 issues but user asked for tasks; running auto-expand request_id=%s",
                request.request_id,
            )
            try:
                expanded, resolved, _ = self._generate_chat_stage(
                    request=request,
                    prompt_feature="chat_expand_epic",
                    response_model=BacklogPlanEpicDraftDto,
                    context={
                        "message": request.payload.message,
                        "current_draft": request.payload.current_draft.as_dict() if request.payload.current_draft else None,
                        "planner_context": planner_context.as_dict(),
                        "epic_seed": epic.as_dict(),
                        "current_epic": None,
                    },
                    max_output_tokens=1500,
                )
                epic = expanded
            except ServiceError as exc:
                if self._should_surface_provider_failure(exc):
                    raise
                epic = epic.model_copy(update={"issues": self._fallback_task_list(request.payload.message, epic)})
                if not used_fallback:
                    warnings.append("The AI could not fully expand the epic's tasks and used simplified placeholders.")

        return ProposalOutcome(
            draft=BacklogPlanDraftDto(
                summary=self._partial_summary(request, planner_context, "Epic draft"),
                sprint=None,
                epics=[epic],
                backlog_items=[],
            ),
            resolved=resolved,
            warnings=warnings,
        )

    def _generate_task_proposal(
        self,
        request: AiExecuteRequest[ChatRespondRequest],
        planner_context: AiPlannerContextDto,
    ) -> ProposalOutcome:
        warnings: list[str] = []
        target_epic = self._find_target_epic(request.payload.message, request.payload.current_draft, planner_context)
        try:
            issues, resolved, _ = self._generate_chat_stage(
                request=request,
                prompt_feature="chat_generate_task",
                response_model=BacklogPlanIssueListDto,
                context={
                    "message": request.payload.message,
                    "conversation": [turn.as_dict() for turn in request.payload.conversation],
                    "current_draft": request.payload.current_draft.as_dict() if request.payload.current_draft else None,
                    "planner_context": planner_context.as_dict(),
                    "target_epic": target_epic.as_dict() if target_epic else None,
                },
                max_output_tokens=1500,
            )
        except ServiceError as exc:
            if self._should_surface_provider_failure(exc):
                raise
            resolved = self.provider_registry.resolve_chat_model("chat-respond", "fast")
            issues = BacklogPlanIssueListDto(issues=self._fallback_task_list(request.payload.message, target_epic))
            warnings.append("The AI had trouble generating tasks and used simplified placeholders. Review them carefully.")
        if target_epic:
            return ProposalOutcome(
                draft=BacklogPlanDraftDto(
                    summary=self._partial_summary(request, planner_context, "Task draft"),
                    sprint=None,
                    epics=[target_epic.model_copy(update={"issues": issues.issues})],
                    backlog_items=[],
                ),
                resolved=resolved,
                warnings=warnings,
            )
        return ProposalOutcome(
            draft=BacklogPlanDraftDto(
                summary=self._partial_summary(request, planner_context, "Task draft"),
                sprint=None,
                epics=[],
                backlog_items=issues.issues,
            ),
            resolved=resolved,
            warnings=warnings,
        )

    def _generate_subtask_proposal(
        self,
        request: AiExecuteRequest[ChatRespondRequest],
        planner_context: AiPlannerContextDto,
    ) -> ProposalOutcome:
        warnings: list[str] = []
        target_issue, target_epic = self._find_target_issue(request.payload.message, request.payload.current_draft, planner_context)
        if target_issue is None:
            raise ServiceError(
                status_code=422,
                error="missing_parent_issue",
                detail="A parent task is required before drafting subtasks.",
                retryable=False,
                service="chat-respond",
            )
        try:
            subtasks, resolved, _ = self._generate_chat_stage(
                request=request,
                prompt_feature="chat_generate_subtask",
                response_model=BacklogPlanSubtaskListDto,
                context={
                    "message": request.payload.message,
                    "conversation": [turn.as_dict() for turn in request.payload.conversation],
                    "current_draft": request.payload.current_draft.as_dict() if request.payload.current_draft else None,
                    "planner_context": planner_context.as_dict(),
                    "parent_issue": target_issue.as_dict(),
                    "parent_epic": target_epic.as_dict() if target_epic else None,
                },
                max_output_tokens=384,
            )
        except ServiceError as exc:
            if self._should_surface_provider_failure(exc):
                raise
            resolved = self.provider_registry.resolve_chat_model("chat-respond", "fast")
            subtasks = BacklogPlanSubtaskListDto(subtasks=self._fallback_subtask_list(target_issue))
            warnings.append("The AI had trouble generating subtasks and used simplified placeholders.")
        updated_issue = target_issue.model_copy(update={"subtasks": subtasks.subtasks})
        if target_epic:
            return ProposalOutcome(
                draft=BacklogPlanDraftDto(
                    summary=self._partial_summary(request, planner_context, "Subtask draft"),
                    sprint=None,
                    epics=[target_epic.model_copy(update={"issues": [updated_issue]})],
                    backlog_items=[],
                ),
                resolved=resolved,
                warnings=warnings,
            )
        return ProposalOutcome(
            draft=BacklogPlanDraftDto(
                summary=self._partial_summary(request, planner_context, "Subtask draft"),
                sprint=None,
                epics=[],
                backlog_items=[updated_issue],
            ),
            resolved=resolved,
            warnings=warnings,
        )

    def _generate_revision_proposal(
        self,
        request: AiExecuteRequest[ChatRespondRequest],
        planner_context: AiPlannerContextDto,
    ) -> ProposalOutcome:
        warnings: list[str] = []
        current_draft = request.payload.current_draft
        if current_draft is None:
            raise ServiceError(
                status_code=422,
                error="missing_current_draft",
                detail="A current draft is required to revise the plan.",
                retryable=False,
                service="chat-respond",
            )
        revision_scope = self._determine_revision_scope(request.payload.message, current_draft, planner_context)
        if revision_scope == "SPRINT" and current_draft.sprint is not None:
            try:
                sprint, resolved, _ = self._generate_chat_stage(
                    request=request,
                    prompt_feature="chat_revise_section",
                    response_model=BacklogPlanSprintDraftDto,
                    context={
                        "section_type": "SPRINT",
                        "message": request.payload.message,
                        "current_section": current_draft.sprint.as_dict(),
                        "current_draft": current_draft.as_dict(),
                        "planner_context": planner_context.as_dict(),
                    },
                    max_output_tokens=256,
                )
            except ServiceError as exc:
                if self._should_surface_provider_failure(exc):
                    raise
                resolved = self.provider_registry.resolve_chat_model("chat-respond", "fast")
                sprint = self._fallback_sprint_draft(request.payload.message, planner_context, current_draft)
                warnings.append("The AI had trouble revising the sprint and used a simplified fallback.")
            return ProposalOutcome(
                draft=BacklogPlanDraftDto(
                    summary=current_draft.summary,
                    sprint=sprint,
                    epics=[],
                    backlog_items=[],
                ),
                resolved=resolved,
                warnings=warnings,
            )
        if revision_scope == "EPIC":
            target_epic = self._find_target_epic(request.payload.message, current_draft, planner_context)
            if target_epic is not None:
                try:
                    epic, resolved, _ = self._generate_chat_stage(
                        request=request,
                        prompt_feature="chat_revise_section",
                        response_model=BacklogPlanEpicDraftDto,
                        context={
                            "section_type": "EPIC",
                            "message": request.payload.message,
                            "current_section": target_epic.as_dict(),
                            "current_draft": current_draft.as_dict(),
                            "planner_context": planner_context.as_dict(),
                        },
                        max_output_tokens=1500,
                    )
                except ServiceError as exc:
                    if self._should_surface_provider_failure(exc):
                        raise
                    resolved = self.provider_registry.resolve_chat_model("chat-respond", "fast")
                    epic = self._fallback_epic_draft(request.payload.message, planner_context, current_draft)
                    warnings.append("The AI had trouble revising the epic and used a simplified fallback.")
                return ProposalOutcome(
                    draft=BacklogPlanDraftDto(
                        summary=current_draft.summary,
                        sprint=None,
                        epics=[epic],
                        backlog_items=[],
                    ),
                    resolved=resolved,
                    warnings=warnings,
                )
        if revision_scope in {"TASK", "SUBTASK"}:
            target_issue, target_epic = self._find_target_issue(request.payload.message, current_draft, planner_context)
            if target_issue is not None:
                if revision_scope == "SUBTASK":
                    try:
                        subtasks, resolved, _ = self._generate_chat_stage(
                            request=request,
                            prompt_feature="chat_revise_section",
                            response_model=BacklogPlanSubtaskListDto,
                            context={
                                "section_type": "SUBTASK",
                                "message": request.payload.message,
                                "current_section": target_issue.as_dict(),
                                "current_draft": current_draft.as_dict(),
                                "planner_context": planner_context.as_dict(),
                            },
                            max_output_tokens=384,
                        )
                    except ServiceError as exc:
                        if self._should_surface_provider_failure(exc):
                            raise
                        resolved = self.provider_registry.resolve_chat_model("chat-respond", "fast")
                        subtasks = BacklogPlanSubtaskListDto(subtasks=self._fallback_subtask_list(target_issue))
                        warnings.append("The AI had trouble revising subtasks and used simplified placeholders.")
                    revised_issue = target_issue.model_copy(update={"subtasks": subtasks.subtasks})
                else:
                    try:
                        revised_issue, resolved, _ = self._generate_chat_stage(
                            request=request,
                            prompt_feature="chat_revise_section",
                            response_model=BacklogPlanIssueDraftDto,
                            context={
                                "section_type": "TASK",
                                "message": request.payload.message,
                                "current_section": target_issue.as_dict(),
                                "current_draft": current_draft.as_dict(),
                                "planner_context": planner_context.as_dict(),
                            },
                            max_output_tokens=384,
                        )
                    except ServiceError as exc:
                        if self._should_surface_provider_failure(exc):
                            raise
                        resolved = self.provider_registry.resolve_chat_model("chat-respond", "fast")
                        revised_issue = self._fallback_issue_revision(request.payload.message, target_issue)
                        warnings.append("The AI had trouble revising the task and used a simplified fallback.")
                if target_epic:
                    return ProposalOutcome(
                        draft=BacklogPlanDraftDto(
                            summary=current_draft.summary,
                            sprint=None,
                            epics=[target_epic.model_copy(update={"issues": [revised_issue]})],
                            backlog_items=[],
                        ),
                        resolved=resolved,
                        warnings=warnings,
                    )
                return ProposalOutcome(
                    draft=BacklogPlanDraftDto(
                        summary=current_draft.summary,
                        sprint=None,
                        epics=[],
                        backlog_items=[revised_issue],
                    ),
                    resolved=resolved,
                    warnings=warnings,
                )
        return self._generate_full_plan_proposal(request, planner_context)

    def _generate_full_plan_proposal(
        self,
        request: AiExecuteRequest[ChatRespondRequest],
        planner_context: AiPlannerContextDto,
    ) -> ProposalOutcome:
        warnings: list[str] = []
        try:
            outline, resolved, _ = self._generate_chat_stage(
                request=request,
                prompt_feature="chat_generate_outline",
                response_model=BacklogPlanDraftDto,
                context={
                    "message": request.payload.message,
                    "conversation": [turn.as_dict() for turn in request.payload.conversation],
                    "current_draft": request.payload.current_draft.as_dict() if request.payload.current_draft else None,
                    "planner_context": planner_context.as_dict(),
                },
                max_output_tokens=768,
            )
        except ServiceError as exc:
            if self._should_surface_provider_failure(exc):
                raise
            resolved = self.provider_registry.resolve_chat_model("chat-respond", "fast")
            warnings.append("The AI had trouble generating the plan outline and used a simplified fallback.")
            draft = self._fallback_full_plan(request.payload.message, planner_context, request.payload.current_draft)
            return ProposalOutcome(draft=draft, resolved=resolved, warnings=warnings)
        expanded_epics: list[BacklogPlanEpicDraftDto] = []
        last_resolved = resolved
        for epic_seed in outline.epics[:MAX_PLANNER_EPICS]:
            matching_epic = self._find_epic_by_identity(request.payload.current_draft, epic_seed)
            try:
                expanded, last_resolved, _ = self._generate_chat_stage(
                    request=request,
                    prompt_feature="chat_expand_epic",
                    response_model=BacklogPlanEpicDraftDto,
                    context={
                        "message": request.payload.message,
                        "current_draft": request.payload.current_draft.as_dict() if request.payload.current_draft else None,
                        "planner_context": planner_context.as_dict(),
                        "epic_seed": epic_seed.as_dict(),
                        "current_epic": matching_epic.as_dict() if matching_epic else None,
                    },
                    max_output_tokens=1500,
                )
            except ServiceError as exc:
                if self._should_surface_provider_failure(exc):
                    raise
                expanded = epic_seed.model_copy(update={"issues": self._fallback_task_list(epic_seed.title, epic_seed)})
                warnings.append(f"The AI could not fully expand epic \"{epic_seed.title}\" and used placeholder tasks.")
            expanded_epics.append(expanded)
        return ProposalOutcome(
            draft=outline.model_copy(update={"epics": expanded_epics}),
            resolved=last_resolved,
            warnings=warnings,
        )

    def _generate_chat_stage(
        self,
        *,
        request: AiExecuteRequest[ChatRespondRequest],
        prompt_feature: str,
        response_model: type[SchemaT],
        context: dict[str, Any],
        max_output_tokens: int,
    ) -> tuple[SchemaT, Any, str]:
        system_prompt, user_prompt, prompt_version = self.prompt_registry.render(
            prompt_feature,
            "v1",
            self._build_prompt_render_context(request, context),
        )
        generated, resolved = self._generate_structured_with_fallbacks(
            request=request,
            response_model=response_model,
            plan=FeaturePlan(
                feature="chat-respond",
                prompt_feature=prompt_feature,
                prompt_version="v1",
                model_tier="reasoning",
                entity_type="PROJECT",
                fallback_model_tiers=("fast",),
                max_output_tokens=max_output_tokens,
                provider_timeout_seconds=self.provider_registry.settings.chat_respond_provider_timeout_seconds,
            ),
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        return generated, resolved, prompt_version

    def _should_surface_provider_failure(self, exc: ServiceError) -> bool:
        return exc.error.startswith("provider_") and exc.error != "provider_schema_mismatch"

    def _fallback_sprint_draft(
        self,
        message: str,
        planner_context: AiPlannerContextDto,
        current_draft: BacklogPlanDraftDto | None,
    ) -> BacklogPlanSprintDraftDto:
        existing = current_draft.sprint if current_draft else None
        referenced = existing
        if referenced is None and planner_context.active_sprint and self._message_mentions_title(message, planner_context.active_sprint.name):
            referenced = BacklogPlanSprintDraftDto(
                operation="UPDATE",
                target_id=planner_context.active_sprint.id,
                name=planner_context.active_sprint.name,
                goal=planner_context.active_sprint.goal,
                start_date=planner_context.active_sprint.start_date,
                end_date=planner_context.active_sprint.end_date,
            )
        focus = self._normalize_project_focus(
            self._extract_focus_area(message, planner_context.name),
            planner_context.name,
        )
        goal = self._build_goal_text(focus, planner_context.name)
        start_date, end_date = self._derive_sprint_dates(message, referenced)
        return BacklogPlanSprintDraftDto(
            operation=referenced.operation if referenced else "CREATE",
            target_id=referenced.target_id if referenced else None,
            name=(referenced.name if referenced else None) or self._build_sprint_name(focus, start_date),
            goal=goal or (referenced.goal if referenced else None),
            start_date=start_date or (referenced.start_date if referenced else None),
            end_date=end_date or (referenced.end_date if referenced else None),
        )

    def _fallback_epic_draft(
        self,
        message: str,
        planner_context: AiPlannerContextDto,
        current_draft: BacklogPlanDraftDto | None,
    ) -> BacklogPlanEpicDraftDto:
        existing = self._find_target_epic(message, current_draft, planner_context)
        focus = self._normalize_project_focus(
            self._extract_focus_area(message, existing.title if existing else planner_context.name),
            planner_context.name,
        )
        title = existing.title if existing else self._build_epic_title(focus)
        description = self._build_epic_description(focus, planner_context.name)
        return BacklogPlanEpicDraftDto(
            client_id=existing.client_id if existing else self._new_client_id("epic"),
            operation=existing.operation if existing else "CREATE",
            target_id=existing.target_id if existing else None,
            title=title,
            description=description,
            issues=[],
        )

    def _fallback_task_list(
        self,
        message: str,
        target_epic: BacklogPlanEpicDraftDto | None,
    ) -> list[BacklogPlanIssueDraftDto]:
        topic = target_epic.title if target_epic else self._extract_focus_area(message, "delivery work")
        count = self._extract_requested_count(message, default=3, max_count=5)
        templates = [
            ("Define scope for {topic}", "Capture requirements, decisions, and acceptance criteria for {topic}.", 3),
            ("Implement {topic}", "Build the core workflow for {topic} and cover the main happy path.", 5),
            ("Validate {topic}", "Test, document, and prepare {topic} for rollout.", 2),
            ("Measure adoption of {topic}", "Track launch readiness, instrumentation, and support expectations for {topic}.", 2),
            ("Operationalize {topic}", "Document ownership, alerts, and support steps for {topic}.", 3),
        ]
        issues: list[BacklogPlanIssueDraftDto] = []
        for index, (title_template, description_template, story_points) in enumerate(templates[:count], start=1):
            rendered_topic = topic.lower() if index > 1 else topic
            issues.append(
                BacklogPlanIssueDraftDto(
                    client_id=self._new_client_id("issue"),
                    operation="CREATE",
                    target_id=None,
                    title=title_template.format(topic=self._title_case_phrase(rendered_topic)),
                    description=description_template.format(topic=rendered_topic),
                    type="TASK",
                    priority="HIGH" if index == 1 else "MEDIUM",
                    story_points=story_points,
                    acceptance_criteria=[
                        f"Scope and dependencies for {rendered_topic} are clearly documented.",
                        f"The team can review, estimate, and deliver {rendered_topic} without extra clarification.",
                    ],
                    subtasks=[],
                )
            )
        return issues

    def _fallback_subtask_list(
        self,
        target_issue: BacklogPlanIssueDraftDto,
    ) -> list[BacklogPlanIssueDraftDto]:
        topic = target_issue.title
        templates = [
            ("Confirm requirements", "Confirm scope, dependencies, and acceptance criteria for {topic}."),
            ("Implement core changes", "Complete the main implementation work for {topic}."),
            ("Test and document", "Validate behavior and capture the supporting notes for {topic}."),
        ]
        subtasks: list[BacklogPlanIssueDraftDto] = []
        for title, description in templates:
            subtasks.append(
                BacklogPlanIssueDraftDto(
                    client_id=self._new_client_id("issue"),
                    operation="CREATE",
                    target_id=None,
                    title=f"{title} for {topic}",
                    description=description.format(topic=topic.lower()),
                    type="SUBTASK",
                    priority=target_issue.priority,
                    story_points=1,
                    acceptance_criteria=[],
                    subtasks=[],
                )
            )
        return subtasks

    def _fallback_issue_revision(
        self,
        message: str,
        target_issue: BacklogPlanIssueDraftDto,
    ) -> BacklogPlanIssueDraftDto:
        improvement = self._extract_focus_area(message, target_issue.title)
        updated_criteria = list(target_issue.acceptance_criteria)
        revision_note = f"Updated to reflect: {improvement.lower()}."
        if revision_note not in updated_criteria:
            updated_criteria.append(revision_note)
        return target_issue.model_copy(
            update={
                "description": self._trim_text(
                    f"{target_issue.description or target_issue.title}. Revised based on the latest request to focus on {improvement.lower()}.",
                    320,
                ),
                "acceptance_criteria": updated_criteria[:4],
            }
        )

    def _fallback_full_plan(
        self,
        message: str,
        planner_context: AiPlannerContextDto,
        current_draft: BacklogPlanDraftDto | None,
    ) -> BacklogPlanDraftDto:
        summary_focus = self._normalize_project_focus(
            self._extract_focus_area(message, planner_context.name),
            planner_context.name,
        )
        summary = (current_draft.summary if current_draft else None) or (
            f"Delivery plan for {planner_context.name} focused on {summary_focus.lower()}."
        )
        sprint = current_draft.sprint if current_draft and current_draft.sprint else self._fallback_sprint_draft(
            message,
            planner_context,
            current_draft,
        )
        epic_candidates: list[BacklogPlanEpicDraftDto] = []
        if current_draft and current_draft.epics:
            epic_candidates.extend(current_draft.epics[:3])
        elif planner_context.epics:
            for epic in planner_context.epics[:3]:
                epic_candidates.append(
                    BacklogPlanEpicDraftDto(
                        client_id=self._new_client_id("epic"),
                        operation="UPDATE",
                        target_id=epic.id,
                        title=epic.title,
                        description=epic.description,
                        issues=[],
                    )
                )
        else:
            for focus in self._derive_full_plan_focuses(message, planner_context):
                epic_candidates.append(
                    BacklogPlanEpicDraftDto(
                        client_id=self._new_client_id("epic"),
                        operation="CREATE",
                        target_id=None,
                        title=self._build_epic_title(focus),
                        description=self._build_epic_description(focus, planner_context.name),
                        issues=[],
                    )
                )
        epics = [
            epic.model_copy(update={"issues": self._fallback_task_list(epic.title, epic)})
            for epic in epic_candidates[:MAX_PLANNER_EPICS]
        ]
        backlog_items = []
        if not epics:
            backlog_items = self._fallback_task_list(message, None)
        return BacklogPlanDraftDto(
            summary=summary,
            sprint=sprint,
            epics=epics,
            backlog_items=backlog_items,
        )

    def _extract_focus_area(self, message: str, fallback: str) -> str:
        normalized = self._trim_text(message, 220) or fallback
        patterns = [
            r"\b(?:for|about|around|focused on|covering)\s+(.+)$",
            r"\b(?:sprint|epic|task|tasks|subtask|subtasks|plan|backlog)\b\s+(.+)$",
        ]
        for pattern in patterns:
            match = re.search(pattern, normalized, re.IGNORECASE)
            if not match:
                continue
            candidate = self._clean_focus_area(match.group(1))
            if candidate:
                return candidate
        return self._clean_focus_area(normalized) or fallback

    def _normalize_project_focus(self, focus: str, project_name: str) -> str:
        normalized_focus = (focus or "").strip()
        if not normalized_focus:
            return project_name
        if normalized_focus.lower().startswith(project_name.lower()):
            remainder = normalized_focus[len(project_name):].strip(" .,:;-")
            remainder = re.sub(r"^(focused on|for|around)\s+", "", remainder, flags=re.IGNORECASE)
            if remainder:
                return remainder
        return normalized_focus

    def _clean_focus_area(self, value: str | None) -> str:
        if not value:
            return ""
        cleaned = value.strip(" .,:;-")
        cleaned = re.sub(r"\b(next week|this week|next sprint|this sprint|over the next \d+ weeks?)\b.*$", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\b(please|for review|now)\b$", "", cleaned, flags=re.IGNORECASE).strip(" .,:;-")
        return cleaned[:80]

    def _build_goal_text(self, focus: str, project_name: str) -> str:
        focus_text = focus.lower()
        if focus_text == project_name.lower():
            return f"Advance the next delivery milestone for {project_name}."
        return f"Move {focus_text} forward for {project_name}."

    def _derive_sprint_dates(
        self,
        message: str,
        referenced: BacklogPlanSprintDraftDto | None,
    ) -> tuple[str | None, str | None]:
        lowered = (message or "").lower()
        today = datetime.now(UTC).date()
        if "this week" in lowered:
            start = today - timedelta(days=today.weekday())
            end = start + timedelta(days=6)
            return start.isoformat(), end.isoformat()
        if "next week" in lowered:
            days_until_next_monday = 7 - today.weekday()
            start = today + timedelta(days=days_until_next_monday)
            end = start + timedelta(days=6)
            return start.isoformat(), end.isoformat()
        if "two week" in lowered or "2 week" in lowered or "fortnight" in lowered:
            start = today + timedelta(days=max(1, 7 - today.weekday()))
            end = start + timedelta(days=13)
            return start.isoformat(), end.isoformat()
        if referenced and referenced.start_date and referenced.end_date:
            return referenced.start_date, referenced.end_date
        return None, None

    def _build_sprint_name(self, focus: str, start_date: str | None) -> str:
        if focus:
            return f"{self._title_case_phrase(focus)} Sprint"
        if start_date:
            return f"Sprint {start_date}"
        return "Planned Sprint"

    def _build_epic_title(self, focus: str) -> str:
        return self._title_case_phrase(focus)

    def _build_epic_description(self, focus: str, project_name: str) -> str:
        return f"Coordinate delivery for {focus.lower()} within {project_name}."

    def _title_case_phrase(self, value: str) -> str:
        words = re.findall(r"[A-Za-z0-9']+", value)
        if not words:
            return value
        return " ".join(word.capitalize() for word in words[:8])

    def _extract_requested_count(self, message: str, *, default: int, max_count: int) -> int:
        lowered = (message or "").lower()
        match = re.search(r"\b([1-9])\s+(?:tasks?|subtasks?)\b", lowered)
        if match:
            return min(max_count, max(1, int(match.group(1))))
        word_map = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
        for word, count in word_map.items():
            if re.search(rf"\b{word}\s+(?:tasks?|subtasks?)\b", lowered):
                return min(max_count, count)
        return default

    def _derive_full_plan_focuses(
        self,
        message: str,
        planner_context: AiPlannerContextDto,
    ) -> list[str]:
        focus = self._extract_focus_area(message, planner_context.name)
        candidates = [focus]
        if planner_context.description:
            sentences = re.split(r"[.!?]", planner_context.description)
            for sentence in sentences:
                cleaned = self._clean_focus_area(sentence)
                if cleaned and cleaned not in candidates:
                    candidates.append(cleaned)
                if len(candidates) >= 3:
                    break
        while len(candidates) < 3:
            candidates.append(f"{planner_context.name} Delivery {len(candidates) + 1}")
        return candidates[:3]

    def _build_proposal_reply(self, intent: ChatIntentDto, draft: BacklogPlanDraftDto) -> str:
        if intent.intent == "CREATE_SPRINT":
            return "I drafted a sprint proposal for review."
        if intent.intent == "CREATE_EPIC":
            return "I drafted an epic proposal for review."
        if intent.intent == "CREATE_TASK":
            return "I drafted task suggestions for review."
        if intent.intent == "CREATE_SUBTASK":
            return "I drafted subtasks for review."
        if intent.intent == "REVISE_DRAFT":
            return "I revised the draft based on your latest guidance."
        if intent.intent == "CREATE_FULL_PLAN":
            return draft.summary or "I prepared a full backlog plan for review."
        return draft.summary or "I prepared a structured backlog proposal for review."

    def _message_from_plan_prompt(self, prompt: str, attachments: list[PlannerAttachmentDto]) -> str:
        sections = [prompt.strip()]
        extracted = [
            f"{attachment.name}: {self._trim_text(attachment.extracted_text, 600)}"
            for attachment in attachments
            if attachment.extraction_status == "TEXT_EXTRACTED" and attachment.extracted_text
        ]
        if extracted:
            sections.append("Attachment context:\n" + "\n".join(extracted))
        return "\n\n".join(section for section in sections if section)

    def _partial_summary(
        self,
        request: AiExecuteRequest[ChatRespondRequest],
        planner_context: AiPlannerContextDto,
        label: str,
    ) -> str:
        if request.payload.current_draft and request.payload.current_draft.summary:
            return request.payload.current_draft.summary
        message = self._trim_text(request.payload.message, 140) or planner_context.name
        return f"{label}: {message}"


    def _merge_proposal_draft(
        self,
        *,
        current_draft: BacklogPlanDraftDto | None,
        partial_draft: BacklogPlanDraftDto,
    ) -> BacklogPlanDraftDto:
        base = current_draft or BacklogPlanDraftDto(summary=partial_draft.summary, sprint=None, epics=[], backlog_items=[])
        return BacklogPlanDraftDto(
            summary=partial_draft.summary or base.summary,
            sprint=self._merge_sprint(base.sprint, partial_draft.sprint),
            epics=self._merge_epics(base.epics, partial_draft.epics),
            backlog_items=self._merge_issue_lists(base.backlog_items, partial_draft.backlog_items),
        )

    def _merge_sprint(
        self,
        current_sprint: BacklogPlanSprintDraftDto | None,
        incoming_sprint: BacklogPlanSprintDraftDto | None,
    ) -> BacklogPlanSprintDraftDto | None:
        if incoming_sprint is None:
            return current_sprint
        if current_sprint is None:
            return incoming_sprint
        return incoming_sprint.model_copy(
            update={
                "operation": incoming_sprint.operation or current_sprint.operation,
                "target_id": incoming_sprint.target_id or current_sprint.target_id,
            },
        )

    def _merge_epics(
        self,
        current_epics: list[BacklogPlanEpicDraftDto],
        incoming_epics: list[BacklogPlanEpicDraftDto],
    ) -> list[BacklogPlanEpicDraftDto]:
        merged = list(current_epics)
        for incoming in incoming_epics or []:
            match_index = self._find_epic_index(merged, incoming)
            if match_index is None:
                merged.append(self._ensure_epic_client_id(incoming))
                continue
            existing = merged[match_index]
            merged[match_index] = self._ensure_epic_client_id(
                incoming.model_copy(
                    update={
                        "client_id": incoming.client_id or existing.client_id,
                        "target_id": incoming.target_id or existing.target_id,
                        "issues": self._merge_issue_lists(existing.issues, incoming.issues),
                    }
                )
            )
        return merged

    def _merge_issue_lists(
        self,
        current_issues: list[BacklogPlanIssueDraftDto],
        incoming_issues: list[BacklogPlanIssueDraftDto],
    ) -> list[BacklogPlanIssueDraftDto]:
        merged = list(current_issues)
        for incoming in incoming_issues or []:
            match_index = self._find_issue_index(merged, incoming)
            if match_index is None:
                merged.append(self._ensure_issue_client_id(incoming))
                continue
            existing = merged[match_index]
            merged[match_index] = self._ensure_issue_client_id(
                incoming.model_copy(
                    update={
                        "client_id": incoming.client_id or existing.client_id,
                        "target_id": incoming.target_id or existing.target_id,
                        "subtasks": self._merge_issue_lists(existing.subtasks, incoming.subtasks),
                    }
                )
            )
        return merged

    def _ensure_client_ids(self, draft: BacklogPlanDraftDto) -> BacklogPlanDraftDto:
        return draft.model_copy(
            update={
                "epics": [self._ensure_epic_client_id(epic) for epic in draft.epics],
                "backlog_items": [self._ensure_issue_client_id(issue) for issue in draft.backlog_items],
            },
        )

    def _ensure_epic_client_id(self, epic: BacklogPlanEpicDraftDto) -> BacklogPlanEpicDraftDto:
        return epic.model_copy(
            update={
                "client_id": epic.client_id or self._new_client_id("epic"),
                "issues": [self._ensure_issue_client_id(issue) for issue in epic.issues],
            },
        )

    def _ensure_issue_client_id(self, issue: BacklogPlanIssueDraftDto) -> BacklogPlanIssueDraftDto:
        return issue.model_copy(
            update={
                "client_id": issue.client_id or self._new_client_id("issue"),
                "subtasks": [self._ensure_issue_client_id(subtask) for subtask in issue.subtasks],
            },
        )

    def _find_epic_index(
        self,
        epics: list[BacklogPlanEpicDraftDto],
        candidate: BacklogPlanEpicDraftDto,
    ) -> int | None:
        for index, epic in enumerate(epics):
            if candidate.target_id and epic.target_id == candidate.target_id:
                return index
            if candidate.client_id and epic.client_id == candidate.client_id:
                return index
        return None

    def _find_issue_index(
        self,
        issues: list[BacklogPlanIssueDraftDto],
        candidate: BacklogPlanIssueDraftDto,
    ) -> int | None:
        for index, issue in enumerate(issues):
            if candidate.target_id and issue.target_id == candidate.target_id:
                return index
            if candidate.client_id and issue.client_id == candidate.client_id:
                return index
        return None

    def _find_target_epic(
        self,
        message: str,
        current_draft: BacklogPlanDraftDto | None,
        planner_context: AiPlannerContextDto,
    ) -> BacklogPlanEpicDraftDto | None:
        for epic in current_draft.epics if current_draft else []:
            if self._message_mentions_title(message, epic.title):
                return epic
        for epic in planner_context.epics:
            if self._message_mentions_title(message, epic.title):
                return BacklogPlanEpicDraftDto(
                    client_id=self._new_client_id("epic"),
                    operation="UPDATE",
                    target_id=epic.id,
                    title=epic.title,
                    description=epic.description,
                    issues=[],
                )
        return None

    def _find_target_issue(
        self,
        message: str,
        current_draft: BacklogPlanDraftDto | None,
        planner_context: AiPlannerContextDto,
    ) -> tuple[BacklogPlanIssueDraftDto | None, BacklogPlanEpicDraftDto | None]:
        if current_draft:
            for epic in current_draft.epics:
                for issue in epic.issues:
                    if self._message_mentions_title(message, issue.title):
                        return issue, epic
            for issue in current_draft.backlog_items:
                if self._message_mentions_title(message, issue.title):
                    return issue, None
        for issue in planner_context.backlog_items:
            if not self._message_mentions_title(message, issue.title):
                continue
            issue_draft = BacklogPlanIssueDraftDto(
                client_id=self._new_client_id("issue"),
                operation="UPDATE",
                target_id=issue.issue_id,
                title=issue.title,
                description=issue.description,
                type=issue.type,
                priority=issue.priority,
                story_points=issue.story_points,
                acceptance_criteria=[],
                subtasks=[],
            )
            if issue.epic_id:
                epic_context = next((epic for epic in planner_context.epics if epic.id == issue.epic_id), None)
                if epic_context:
                    return issue_draft, BacklogPlanEpicDraftDto(
                        client_id=self._new_client_id("epic"),
                        operation="UPDATE",
                        target_id=epic_context.id,
                        title=epic_context.title,
                        description=epic_context.description,
                        issues=[],
                    )
            return issue_draft, None
        return None, None

    def _find_epic_by_identity(
        self,
        current_draft: BacklogPlanDraftDto | None,
        epic_seed: BacklogPlanEpicDraftDto,
    ) -> BacklogPlanEpicDraftDto | None:
        if current_draft is None:
            return None
        for epic in current_draft.epics:
            if epic_seed.target_id and epic.target_id == epic_seed.target_id:
                return epic
            if epic_seed.client_id and epic.client_id == epic_seed.client_id:
                return epic
        return None

    def _determine_revision_scope(
        self,
        message: str,
        current_draft: BacklogPlanDraftDto,
        planner_context: AiPlannerContextDto,
    ) -> str:
        lowered = (message or "").lower()
        if any(token in lowered for token in ("full plan", "whole plan", "entire draft", "whole draft", "full backlog", "overall")):
            return "CREATE_FULL_PLAN"
        if "sprint" in lowered and current_draft.sprint is not None:
            return "SPRINT"
        if self._find_target_epic(message, current_draft, planner_context) is not None:
            return "EPIC"
        target_issue, _ = self._find_target_issue(message, current_draft, planner_context)
        if target_issue is not None:
            if "subtask" in lowered or "sub-task" in lowered:
                return "SUBTASK"
            return "TASK"
        return "CLARIFY"

    def _message_mentions_title(self, message: str, title: str | None) -> bool:
        if not message or not title:
            return False
        lowered_message = message.lower()
        lowered_title = title.lower()
        if lowered_title in lowered_message:
            return True
        words = [word for word in re.findall(r"[a-z0-9]+", lowered_title) if len(word) >= 4]
        return len(words) >= 2 and sum(1 for word in words if word in lowered_message) >= 2

    def _meaningful_word_count(self, message: str) -> int:
        return len([word for word in re.findall(r"[a-z0-9]+", message.lower()) if len(word) >= 3])

    def _message_mentions_items(self, message: str) -> bool:
        lowered = (message or "").lower()
        return any(
            token in lowered
            for token in ("task", "tasks", "story", "stories", "issue", "issues", "item", "items", "feature", "features")
        )

    def _message_has_timing_hint(self, message: str) -> bool:
        lowered = message.lower()
        return any(
            token in lowered
            for token in ("next week", "this week", "sprint", "days", "weeks", "month", "quarter", "by ", "before ", "after ")
        )

    def _new_client_id(self, prefix: str) -> str:
        return f"{prefix}-{uuid4().hex[:12]}"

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
                result_json=result.model_dump(by_alias=True, mode="json"),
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

    def _compact_chat_payload(self, payload: ChatRespondRequest) -> ChatRespondRequest:
        compact_attachments = self._compact_planner_attachments(payload.attachments)
        compact_message = self._trim_text(payload.message, MAX_COPILOT_MESSAGE_CHARS) or ""
        return payload.model_copy(
            update={
                "message": self._message_from_plan_prompt(compact_message, compact_attachments),
                "conversation": self._compact_chat_conversation(payload.conversation),
                "attachments": compact_attachments,
                "current_draft": self._compact_backlog_plan_draft(payload.current_draft),
            },
        )

    def _compact_chat_conversation(
        self,
        conversation: list[ChatConversationTurnDto],
    ) -> list[ChatConversationTurnDto]:
        recent_turns = conversation[-MAX_COPILOT_CONVERSATION_TURNS:]
        selected: list[ChatConversationTurnDto] = []
        total_chars = 0

        for turn in reversed(recent_turns):
            compact_content = self._trim_text(turn.content, 1_200)
            if not compact_content:
                continue

            if selected and total_chars + len(compact_content) > MAX_COPILOT_CONVERSATION_CHARS:
                break

            selected.append(
                ChatConversationTurnDto(
                    role=turn.role,
                    content=compact_content,
                ),
            )
            total_chars += len(compact_content)

        return list(reversed(selected))

    def _compact_backlog_plan_draft(self, draft: BacklogPlanDraftDto | None) -> BacklogPlanDraftDto | None:
        if draft is None:
            return None

        def compact_issue(issue: BacklogPlanIssueDraftDto) -> BacklogPlanIssueDraftDto:
            return issue.model_copy(
                update={
                    "title": self._trim_text(issue.title, 160) or issue.title,
                    "description": self._trim_text(issue.description, MAX_PLANNER_ITEM_DESCRIPTION_CHARS),
                    "subtasks": [compact_issue(subtask) for subtask in issue.subtasks[:5]],
                },
            )

        compact_epics = [
            epic.model_copy(
                update={
                    "title": self._trim_text(epic.title, 160) or epic.title,
                    "description": self._trim_text(epic.description, MAX_PLANNER_EPIC_DESCRIPTION_CHARS),
                    "issues": [compact_issue(issue) for issue in epic.issues[:8]],
                },
            )
            for epic in draft.epics[:MAX_PLANNER_EPICS]
        ]
        compact_backlog_items = [
            compact_issue(item)
            for item in self._prioritize_planner_backlog_items(draft.backlog_items)[:MAX_PLANNER_BACKLOG_ITEMS]
        ]
        return draft.model_copy(
            update={
                "summary": self._trim_text(draft.summary, MAX_PLANNER_PROJECT_DESCRIPTION_CHARS) or draft.summary,
                "sprint": draft.sprint.model_copy(
                    update={
                        "name": self._trim_text(draft.sprint.name, 160) or draft.sprint.name,
                        "goal": self._trim_text(draft.sprint.goal, 240),
                    },
                )
                if draft.sprint
                else None,
                "epics": compact_epics,
                "backlog_items": compact_backlog_items,
            },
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

    def _compact_planner_attachments(
        self,
        attachments: list[PlannerAttachmentDto],
    ) -> list[PlannerAttachmentDto]:
        compact: list[PlannerAttachmentDto] = []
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

    def _compact_planner_context(
        self,
        planner_context: AiPlannerContextDto,
    ) -> AiPlannerContextDto:
        compact_epics = [
            epic.model_copy(
                update={
                    "title": self._trim_text(epic.title, 160) or epic.title,
                    "description": self._trim_text(
                        epic.description,
                        MAX_PLANNER_EPIC_DESCRIPTION_CHARS,
                    ),
                },
            )
            for epic in planner_context.epics[:MAX_PLANNER_EPICS]
        ]
        compact_backlog_items = [
            item.model_copy(
                update={
                    "title": self._trim_text(item.title, 180) or item.title,
                    "description": self._trim_text(
                        item.description,
                        MAX_PLANNER_ITEM_DESCRIPTION_CHARS,
                    ),
                },
            )
            for item in self._prioritize_planner_backlog_items(planner_context.backlog_items)[:MAX_PLANNER_BACKLOG_ITEMS]
        ]
        return planner_context.model_copy(
            update={
                "description": self._trim_text(
                    planner_context.description,
                    MAX_PLANNER_PROJECT_DESCRIPTION_CHARS,
                ),
                "epics": compact_epics,
                "backlog_items": compact_backlog_items,
            },
        )

    def _compact_project_member(self, member: Any) -> Any:
        skills = getattr(member, "skills", None)
        compact_skills = skills[:MAX_INTAKE_FORM_MEMBER_SKILLS] if isinstance(skills, list) else skills
        return member.model_copy(update={"skills": compact_skills})

    def _compact_assignment_issue_context(self, issue: Any, issue_profile: dict[str, Any]) -> dict[str, Any]:
        labels = getattr(issue, "labels", []) or []
        return {
            "issueId": issue.issue_id,
            "title": issue.title,
            "description": self._trim_text(issue.description, MAX_ASSIGNMENT_DESCRIPTION_CHARS),
            "status": issue.status,
            "priority": issue.priority,
            "type": issue.type,
            "assigneeId": issue.assignee_id,
            "labels": [
                label.as_dict() if hasattr(label, "as_dict") else label
                for label in labels[:MAX_ASSIGNMENT_LABELS]
            ],
            "detected_keywords": issue_profile["keywords"],
            "detected_required_domains": [
                self._assignment_domain_label(domain)
                for domain in issue_profile["required_domains"]
            ],
            "detected_domain_signals": {
                self._assignment_domain_label(domain): terms
                for domain, terms in issue_profile["domain_signals"].items()
            },
        }

    def _assignment_fallback_response(
        self,
        db: Session,
        request: AiExecuteRequest[Any],
        issue: Any,
        ranked: list[AssignmentCandidateDto],
        error: ServiceError,
    ) -> AiExecuteResponse[AssignmentSuggestionResultDto]:
        result = self._build_assignment_fallback_result(request.payload.issue_id, issue, ranked)
        run = AIRun(
            feature="assignment-suggest",
            project_id=request.project_id,
            actor_id=request.actor.user_id,
            status="READY",
            provider="nvidia",
            model="deterministic-assignment-fallback",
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
                feature="assignment-suggest",
                project_id=request.project_id,
                entity_type="ISSUE",
                entity_id=request.payload.issue_id,
                result_json=result.model_dump(by_alias=True, mode="json"),
            ),
        )
        db.flush()
        return AiExecuteResponse[AssignmentSuggestionResultDto](
            suggestion_id=suggestion_id,
            feature="assignment-suggest",
            status="READY",
            provider="nvidia",
            model="deterministic-assignment-fallback",
            prompt_version="v1",
            warnings=[
                "The online AI provider did not answer in time, so NovaTask returned the deterministic skill/workload shortlist.",
                error.detail,
            ],
            result=result,
        )

    def _build_assignment_fallback_result(
        self,
        issue_id: str,
        issue: Any,
        ranked: list[AssignmentCandidateDto],
    ) -> AssignmentSuggestionResultDto:
        top = ranked[0] if ranked else None
        required_skills = self._assignment_required_skills(issue, ranked)
        return AssignmentSuggestionResultDto(
            issue_id=issue_id,
            headline=(
                f"{top.display_name} is the strongest assignment match."
                if top
                else "No assignment candidate could be ranked."
            ),
            summary=(
                "NovaTask compared each member's skill overlap, current delivery load, and project role fit. "
                "The top recommendation is the strongest balance between relevant context, available capacity, and ownership readiness for this specific issue."
            ),
            recommended_user_id=top.user_id if top else None,
            required_skills=required_skills,
            suggestions=ranked,
        )

    def _assignment_required_skills(self, issue: Any, ranked: list[AssignmentCandidateDto]) -> list[str]:
        seen: set[str] = set()
        required: list[str] = []
        for candidate in ranked:
            for skill in candidate.matched_skills:
                key = skill.strip().lower()
                if not key or key in seen:
                    continue
                seen.add(key)
                required.append(skill)
                if len(required) >= 6:
                    return required
        profile = self._assignment_issue_profile(issue.title, issue.description, getattr(issue, "labels", []) or [])
        for domain in profile["required_domains"]:
            name = self._assignment_domain_label(domain)
            key = name.strip().lower()
            if key and key not in seen:
                seen.add(key)
                required.append(name)
            if len(required) >= 6:
                return required
        for label in getattr(issue, "labels", []) or []:
            name = self._assignment_label_name(label)
            key = (name or "").strip().lower()
            if key and key not in seen:
                seen.add(key)
                required.append(name)
            if len(required) >= 6:
                break
        return required

    def _finalize_intake_form_draft(self, draft: IntakeFormDraftDto) -> IntakeFormDraftDto:
        fields: list[IntakeFormDraftFieldDto] = []
        used_keys: set[str] = set()
        for index, field in enumerate(draft.fields[:6]):
            field_key = self._unique_intake_field_key(
                self._slugify_key(field.field_key or field.label or f"field-{index + 1}"),
                used_keys,
                index,
            )
            field_type = self._normalize_intake_field_type(field.type)
            options = self._clean_intake_options(field.options if field_type == "DROPDOWN" else [])
            fields.append(
                field.model_copy(
                    update={
                        "field_key": field_key,
                        "label": self._trim_text(field.label, 72) or f"Field {index + 1}",
                        "type": field_type,
                        "required": bool(field.required),
                        "placeholder": self._trim_text(field.placeholder, 90),
                        "help_text": self._trim_text(field.help_text, 120),
                        "options": options,
                    },
                ),
            )

        if not fields:
            fields = [
                IntakeFormDraftFieldDto(
                    field_key="summary",
                    label="Request summary",
                    type="TEXT",
                    required=True,
                    placeholder="Briefly describe what you need",
                    help_text="Use a short title that helps the project team understand the request.",
                    options=[],
                ),
                IntakeFormDraftFieldDto(
                    field_key="details",
                    label="Request details",
                    type="TEXTAREA",
                    required=True,
                    placeholder="Add context, expected result, and constraints",
                    help_text="Share enough detail so the team can create a useful issue.",
                    options=[],
                ),
            ]

        title_field_key = self._resolve_intake_title_key(draft.title_field_key, fields)
        return draft.model_copy(
            update={
                "name": self._trim_text(draft.name, 90) or "Project intake form",
                "description": self._trim_text(draft.description, 180),
                "title_field_key": title_field_key,
                "fields": fields,
                # Routing rules are intentionally disabled in the UI now.
                "assignment_rules": [],
                "rationale": self._trim_text(draft.rationale, 420),
            },
        )

    def _slugify_key(self, value: str | None) -> str:
        normalized = re.sub(r"[^a-z0-9]+", "-", (value or "").lower()).strip("-")
        return normalized or "field"

    def _unique_intake_field_key(self, base_key: str, used_keys: set[str], index: int) -> str:
        candidate = base_key or f"field-{index + 1}"
        suffix = 2
        while candidate in used_keys:
            candidate = f"{base_key}-{suffix}"
            suffix += 1
        used_keys.add(candidate)
        return candidate

    def _normalize_intake_field_type(self, value: str | None) -> str:
        normalized = (value or "").strip().upper()
        if normalized in {"TEXT", "TEXTAREA", "DROPDOWN", "DATE"}:
            return normalized
        if normalized in {"SELECT", "CHOICE", "RADIO"}:
            return "DROPDOWN"
        return "TEXT"

    def _clean_intake_options(self, values: list[str]) -> list[str]:
        seen: set[str] = set()
        options: list[str] = []
        for value in values:
            normalized = self._trim_text(value, 48)
            if not normalized:
                continue
            key = normalized.lower()
            if key in seen:
                continue
            seen.add(key)
            options.append(normalized)
            if len(options) >= 6:
                break
        return options

    def _resolve_intake_title_key(self, title_field_key: str | None, fields: list[IntakeFormDraftFieldDto]) -> str:
        available_keys = {field.field_key for field in fields}
        if title_field_key and title_field_key.strip():
            requested_key = self._slugify_key(title_field_key)
            if requested_key in available_keys:
                return requested_key
        preferred = next(
            (
                field.field_key
                for field in fields
                if field.required and field.type in {"TEXT", "TEXTAREA"}
            ),
            None,
        )
        return preferred or fields[0].field_key

    def _compact_intake_submission_context(
        self,
        submission: Any,
    ) -> Any:
        compact_answers = []
        for answer in submission.answers[:MAX_INTAKE_SUBMISSION_ANSWERS]:
            compact_answers.append(
                answer.model_copy(
                    update={
                        "question": self._trim_text(
                            answer.question,
                            MAX_INTAKE_SUBMISSION_ANSWER_QUESTION_CHARS,
                        )
                        or answer.question,
                        "answer": self._trim_text(
                            answer.answer,
                            MAX_INTAKE_SUBMISSION_ANSWER_CHARS,
                        )
                        or answer.answer,
                    },
                ),
            )

        compact_rules = []
        for rule in submission.assignment_rules[:MAX_INTAKE_RULES]:
            compact_rules.append(
                rule.model_copy(
                    update={
                        "name": self._trim_text(rule.name, 80) or rule.name,
                        "description": self._trim_text(rule.description, 120),
                    },
                ),
            )

        return submission.model_copy(
            update={
                "form_description": self._trim_text(
                    submission.form_description,
                    MAX_INTAKE_SUBMISSION_FORM_DESCRIPTION_CHARS,
                ),
                "submitter_name": self._trim_text(submission.submitter_name, 80),
                "submitter_email": self._trim_text(submission.submitter_email, 120),
                "answers": compact_answers,
                "assignment_rules": compact_rules,
            },
        )

    def _prioritize_planner_backlog_items(
        self,
        backlog_items: list[AiPlannerIssueLiteDto],
    ) -> list[AiPlannerIssueLiteDto]:
        def priority_rank(item: AiPlannerIssueLiteDto) -> int:
            priority = (item.priority or "").upper()
            return {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}.get(priority, 4)

        return sorted(
            backlog_items,
            key=lambda item: (
                0 if getattr(item, "sprint_id", None) else 1,
                0 if getattr(item, "parent_id", None) is None else 1,
                priority_rank(item),
                item.title.lower(),
            ),
        )

    def _trim_text(self, value: str | None, limit: int) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            return ""
        return normalized[:limit]

    def _rank_assignment_candidates(self, issue_profile: dict[str, Any], members: list) -> list[AssignmentCandidateDto]:
        issue_text = issue_profile["text"]
        required_domains = issue_profile["required_domains"]
        issue_keywords = issue_profile["keywords"]
        ranked: list[AssignmentCandidateDto] = []
        for member in members:
            active = member.active_sprint_issue_count or 0
            open_issues = member.open_issue_count or 0
            matched, matched_domains, direct_match_count = self._matched_member_skills(
                issue_text,
                required_domains,
                member.skills,
                issue_keywords,
            )
            domain_coverage = (
                len(matched_domains) / len(required_domains)
                if required_domains
                else (1.0 if matched else 0.0)
            )
            skill_score = self._assignment_skill_score(
                matched_skill_count=len(matched),
                domain_coverage=domain_coverage,
                direct_match_count=direct_match_count,
                has_required_domains=bool(required_domains),
            )
            availability, availability_score = self._assignment_availability(open_issues, active)
            role_score = self._assignment_role_score(member.project_role)
            score = round(
                (skill_score * ASSIGNMENT_SKILL_WEIGHT)
                + (availability_score * ASSIGNMENT_AVAILABILITY_WEIGHT)
                + (role_score * ASSIGNMENT_ROLE_WEIGHT),
                1,
            )
            reasoning = self._assignment_reasoning(
                matched_skills=matched,
                availability_label=availability,
                open_issue_count=open_issues,
                active_sprint_issue_count=active,
                project_role=member.project_role,
                issue_keywords=issue_keywords,
                required_domains=required_domains,
                matched_domains=matched_domains,
            )
            ranked.append(
                AssignmentCandidateDto(
                    user_id=member.user_id,
                    display_name=member.display_name,
                    score=Decimal(str(score)),
                    reasoning=reasoning,
                    matched_skills=matched,
                    project_role=member.project_role,
                    open_issue_count=open_issues,
                    active_sprint_issue_count=active,
                    availability_label=availability,
                ),
            )
        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:MAX_ASSIGNMENT_CANDIDATES]

    def _normalize_assignment_text(self, value: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()

    def _assignment_issue_profile(self, title: str, description: str | None, labels: list) -> dict[str, Any]:
        label_names = [name for label in labels if (name := self._assignment_label_name(label))]
        issue_text = self._normalize_assignment_text(
            f"{title} {description or ''} {' '.join(label_names)}",
        )
        issue_tokens = set(issue_text.split())
        domain_signals: dict[str, list[str]] = {}
        for domain, config in ASSIGNMENT_DOMAIN_LEXICON.items():
            hits = [
                term
                for term in sorted(config["issue_terms"], key=lambda value: (-len(value), value))
                if self._assignment_contains_term(issue_text, issue_tokens, term)
            ]
            if hits:
                domain_signals[domain] = hits[:5]

        required_domains = sorted(
            domain_signals,
            key=lambda domain: (-len(domain_signals[domain]), self._assignment_domain_label(domain)),
        )
        keywords = self._assignment_issue_keywords(title, description, label_names, required_domains)
        return {
            "text": issue_text,
            "label_names": label_names,
            "keywords": keywords,
            "required_domains": required_domains,
            "domain_signals": domain_signals,
        }

    def _assignment_label_name(self, label: Any) -> str:
        if isinstance(label, dict):
            value = label.get("name")
        else:
            value = getattr(label, "name", None)
        return value.strip() if isinstance(value, str) and value.strip() else ""

    def _assignment_issue_keywords(
        self,
        title: str,
        description: str | None,
        label_names: list[str],
        required_domains: list[str],
    ) -> list[str]:
        keywords: list[str] = []
        seen: set[str] = set()

        for label in label_names:
            normalized_label = label.strip()
            key = normalized_label.lower()
            if key and key not in seen:
                seen.add(key)
                keywords.append(normalized_label)
            if len(keywords) >= 6:
                return keywords

        for domain in required_domains:
            label = self._assignment_domain_label(domain)
            key = label.lower()
            if key and key not in seen:
                seen.add(key)
                keywords.append(label)
            if len(keywords) >= 6:
                return keywords

        source = self._normalize_assignment_text(f"{title} {description or ''}")
        for token in source.split():
            if len(token) < 4 or token in ASSIGNMENT_KEYWORD_STOPWORDS or token in seen:
                continue
            seen.add(token)
            keywords.append(token)
            if len(keywords) >= 6:
                break
        return keywords

    def _matched_member_skills(
        self,
        issue_text: str,
        required_domains: list[str],
        skills: list[str],
        issue_keywords: list[str],
    ) -> tuple[list[str], list[str], int]:
        matched: list[str] = []
        matched_domains: list[str] = []
        matched_domain_keys: set[str] = set()
        direct_match_count = 0
        issue_tokens = set(issue_text.split())
        keyword_tokens = {
            token
            for keyword in issue_keywords
            for token in self._normalize_assignment_text(keyword).split()
            if token and token not in ASSIGNMENT_KEYWORD_STOPWORDS
        }
        for skill in skills or []:
            if not isinstance(skill, str):
                continue
            normalized_skill = self._normalize_assignment_text(skill)
            if not normalized_skill:
                continue
            has_direct_match = False
            if normalized_skill in issue_text:
                if skill not in matched:
                    matched.append(skill)
                direct_match_count += 1
                has_direct_match = True
            tokens = [
                token
                for token in normalized_skill.split()
                if len(token) >= 3 and token not in ASSIGNMENT_KEYWORD_STOPWORDS
            ]
            if not has_direct_match and tokens and all(token in issue_text for token in tokens):
                if skill not in matched:
                    matched.append(skill)
                direct_match_count += 1
                has_direct_match = True
            elif not has_direct_match and tokens:
                overlap = [token for token in tokens if token in issue_tokens or token in keyword_tokens]
                if len(tokens) == 1 and overlap:
                    if skill not in matched:
                        matched.append(skill)
                elif len(tokens) > 1 and len(overlap) / len(tokens) >= 0.5:
                    if skill not in matched:
                        matched.append(skill)

            for domain in self._skill_domains_for(normalized_skill):
                if domain in required_domains and domain not in matched_domain_keys:
                    matched_domain_keys.add(domain)
                    matched_domains.append(domain)
                    if skill not in matched:
                        matched.append(skill)

        return matched[:6], matched_domains, direct_match_count

    def _assignment_contains_term(self, text: str, tokens: set[str], term: str) -> bool:
        normalized = self._normalize_assignment_text(term)
        if not normalized:
            return False
        if " " in normalized:
            return f" {normalized} " in f" {text} "
        return normalized in tokens

    def _skill_domains_for(self, normalized_skill: str) -> list[str]:
        skill_tokens = set(normalized_skill.split())
        domains: list[str] = []
        for domain, config in ASSIGNMENT_DOMAIN_LEXICON.items():
            if any(
                self._assignment_contains_term(normalized_skill, skill_tokens, term)
                for term in config["skill_terms"]
            ):
                domains.append(domain)
        return domains

    def _assignment_domain_label(self, domain: str) -> str:
        config = ASSIGNMENT_DOMAIN_LEXICON.get(domain)
        if config:
            return str(config["label"])
        return domain.replace("_", " ")

    def _assignment_skill_score(
        self,
        *,
        matched_skill_count: int,
        domain_coverage: float,
        direct_match_count: int,
        has_required_domains: bool,
    ) -> float:
        if not has_required_domains:
            if matched_skill_count >= 2:
                return 78.0
            if matched_skill_count == 1:
                return 64.0
            return 38.0

        if matched_skill_count == 0:
            return 28.0

        score = 48.0 + (42.0 * max(0.0, min(domain_coverage, 1.0)))
        score += min(10.0, direct_match_count * 5.0)
        score += min(8.0, max(0, matched_skill_count - 1) * 3.0)
        return min(100.0, score)

    def _assignment_availability(self, open_issue_count: int, active_sprint_issue_count: int) -> tuple[str, float]:
        pressure = (active_sprint_issue_count * 12.0) + (open_issue_count * 4.0)
        score = max(25.0, min(100.0, 100.0 - pressure))
        if score >= 82.0:
            return "LIGHT_LOAD", score
        if score >= 55.0:
            return "BALANCED", score
        return "BUSY", score

    def _assignment_role_score(self, project_role: str | None) -> float:
        normalized_role = (project_role or "").upper()
        if normalized_role == "CONTRIBUTOR":
            return 100.0
        if normalized_role == "OWNER":
            return 90.0
        if normalized_role == "MANAGER":
            return 78.0
        return 55.0

    def _assignment_reasoning(
        self,
        *,
        matched_skills: list[str],
        availability_label: str,
        open_issue_count: int,
        active_sprint_issue_count: int,
        project_role: str | None,
        issue_keywords: list[str],
        required_domains: list[str],
        matched_domains: list[str],
    ) -> str:
        role_label = (project_role or "project member").replace("_", " ").title()
        issue_focus = ", ".join(issue_keywords[:3]) if issue_keywords else "the issue scope"
        required_domain_labels = [self._assignment_domain_label(domain) for domain in required_domains[:3]]
        matched_domain_labels = [self._assignment_domain_label(domain) for domain in matched_domains[:3]]
        domain_need = ", ".join(required_domain_labels) if required_domain_labels else issue_focus
        if matched_skills:
            skill_sentence = (
                f"The issue signals {domain_need} work, and this member covers "
                f"{', '.join(matched_domain_labels) if matched_domain_labels else 'the detected scope'} through "
                f"{', '.join(matched_skills[:3])}."
            )
        else:
            skill_sentence = (
                f"The issue signals {domain_need} work, but this member has no listed skill that clearly covers those needs. "
                "That lowers the recommendation even if their capacity looks available."
            )

        if availability_label == "LIGHT_LOAD":
            availability_sentence = (
                f"They currently have a light delivery load with {open_issue_count} open issue(s) "
                f"and {active_sprint_issue_count} active sprint item(s), which makes them a strong candidate for quick pickup."
            )
        elif availability_label == "BALANCED":
            availability_sentence = (
                f"They have a balanced workload with {open_issue_count} open issue(s) "
                f"and {active_sprint_issue_count} active sprint item(s), so they can take the task if the scope stays focused."
            )
        else:
            availability_sentence = (
                f"They are already carrying a heavier load with {open_issue_count} open issue(s) "
                f"and {active_sprint_issue_count} active sprint item(s), so they should only be chosen if their expertise is decisive."
            )

        role_sentence = self._assignment_role_reason(role_label, project_role)
        return " ".join((skill_sentence, availability_sentence, role_sentence))

    def _assignment_role_reason(self, role_label: str, project_role: str | None) -> str:
        normalized_role = (project_role or "").upper()
        if normalized_role == "CONTRIBUTOR":
            return f"Their {role_label} role fits hands-on implementation and day-to-day delivery ownership."
        if normalized_role == "OWNER":
            return f"Their {role_label} role is useful when the task needs product or technical ownership decisions."
        if normalized_role == "MANAGER":
            return f"Their {role_label} role is best for coordination and prioritization, so implementation fit depends on their available capacity."
        return f"Their {role_label} role provides enough project context to evaluate ownership, but it is not the strongest delivery signal."

    def execute_story_point_estimate(
        self,
        db: Session,
        request: AiExecuteRequest[StoryPointEstimateRequest],
    ) -> AiExecuteResponse[StoryPointEstimateResultDto]:
        return self._execute_structured(
            db,
            request,
            response_model=StoryPointEstimateResultDto,
            plan=FeaturePlan(
                feature="story-point-estimate",
                prompt_feature="story_point_estimate",
                prompt_version="v1",
                model_tier="fast",
                entity_type="STORY",
                fallback_model_tiers=("reasoning",),
                max_output_tokens=220,
            ),
            prompt_context={"story": request.payload},
            entity_id=request.request_id,
        )

    def execute_developer_overload_explain(
        self,
        db: Session,
        request: AiExecuteRequest[DeveloperOverloadExplainRequest],
    ) -> AiExecuteResponse[DeveloperOverloadExplanationDto]:
        return self._execute_structured(
            db,
            request,
            response_model=DeveloperOverloadExplanationDto,
            plan=FeaturePlan(
                feature="developer-overload-explain",
                prompt_feature="developer_overload_explain",
                prompt_version="v1",
                model_tier="fast",
                entity_type="DEVELOPER_OVERLOAD",
                fallback_model_tiers=("reasoning",),
                max_output_tokens=260,
                provider_timeout_seconds=20.0,
            ),
            prompt_context={"metrics": request.payload},
            entity_id=request.payload.developer_name,
        )

    def execute_sprint_overload_explain(
        self,
        db: Session,
        request: AiExecuteRequest[SprintOverloadExplainRequest],
    ) -> AiExecuteResponse[SprintOverloadExplanationDto]:
        return self._execute_structured(
            db,
            request,
            response_model=SprintOverloadExplanationDto,
            plan=FeaturePlan(
                feature="sprint-overload-explain",
                prompt_feature="sprint_overload_explain",
                prompt_version="v1",
                model_tier="fast",
                entity_type="SPRINT_OVERLOAD",
                fallback_model_tiers=("reasoning",),
                max_output_tokens=260,
                provider_timeout_seconds=20.0,
            ),
            prompt_context={"metrics": request.payload},
            entity_id=request.payload.sprint_id,
        )
