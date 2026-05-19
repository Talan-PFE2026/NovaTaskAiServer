from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.api.dependencies import (
    capture_idempotency_key,
    ensure_request_id,
    get_db_session,
    get_search_actor,
    get_service_runtime,
    verify_internal_auth,
)
from app.events.consumer import safe_dispatch_domain_event
from app.runtime import ServiceRuntime
from app.schemas.contracts import (
    AiIndexSyncEventDto,
    AiActorDto,
    AiExecuteRequest,
    AiExecuteResponse,
    AssignmentSuggestionRequest,
    AssignmentSuggestionResultDto,
    BacklogPlanDraftDto,
    ChatRespondDto,
    ChatRespondRequest,
    CommentSummaryDto,
    DeveloperOverloadExplainRequest,
    DeveloperOverloadExplanationDto,
    EstimatePointsRequest,
    EstimatePointsResultDto,
    IntakeFormDraftDto,
    IntakeFormDraftRequest,
    IntakeTriageDto,
    IntakeTriageRequest,
    IssueSummaryRequest,
    OnboardingBriefingDto,
    OnboardingBriefingRequest,
    OperationAcceptedDto,
    SuggestSprintScopeRequest,
    SuggestSprintScopeResultDto,
    PlanGenerateRequest,
    PlanReviseRequest,
    SearchQueryRequest,
    SemanticSearchDto,
    SprintReportNarrativeDto,
    SprintReportRequest,
    SprintOverloadExplainRequest,
    SprintOverloadExplanationDto,
    StoryPointEstimateRequest,
    StoryPointEstimateResultDto,
)
from app.tasks.indexing import queue_reindex_project

router = APIRouter(
    prefix="/v1",
    dependencies=[Depends(verify_internal_auth), Depends(capture_idempotency_key)],
)


def _required_payload_id(value: str | None, field_name: str) -> str:
    if value:
        return value
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        detail=f"payload.{field_name} is required for this endpoint.",
    )


@router.post("/chat/respond", response_model=AiExecuteResponse[ChatRespondDto])
def chat_respond(
    request: AiExecuteRequest[ChatRespondRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[ChatRespondDto]:
    return runtime.workflow_service.execute_chat_respond(db, request)


@router.post("/plans/generate", response_model=AiExecuteResponse[BacklogPlanDraftDto], include_in_schema=False)
def plan_generate(
    request: AiExecuteRequest[PlanGenerateRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[BacklogPlanDraftDto]:
    return runtime.workflow_service.execute_plan_generate(db, request)


@router.post("/plans/revise", response_model=AiExecuteResponse[BacklogPlanDraftDto], include_in_schema=False)
def plan_revise(
    request: AiExecuteRequest[PlanReviseRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[BacklogPlanDraftDto]:
    return runtime.workflow_service.execute_plan_revise(db, request)


@router.post("/issues/comment-summary", response_model=AiExecuteResponse[CommentSummaryDto])
def comment_summary(
    request: AiExecuteRequest[IssueSummaryRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[CommentSummaryDto]:
    issue_id = _required_payload_id(request.payload.issue_id, "issueId")
    return runtime.workflow_service.execute_comment_summary(db, request, issue_id)


@router.post("/issues/summary", response_model=AiExecuteResponse[CommentSummaryDto], include_in_schema=False)
def issue_summary(
    request: AiExecuteRequest[IssueSummaryRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[CommentSummaryDto]:
    issue_id = _required_payload_id(request.payload.issue_id, "issueId")
    return runtime.workflow_service.execute_comment_summary(db, request, issue_id)


@router.post(
    "/issues/{issue_id}/comment-summary",
    response_model=AiExecuteResponse[CommentSummaryDto],
    include_in_schema=False,
)
def comment_summary_with_path(
    issue_id: str,
    request: AiExecuteRequest[IssueSummaryRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[CommentSummaryDto]:
    merged_request = request.model_copy(update={"payload": request.payload.model_copy(update={"issue_id": issue_id})})
    return runtime.workflow_service.execute_comment_summary(db, merged_request, issue_id)


@router.post(
    "/issues/{issue_id}/summary",
    response_model=AiExecuteResponse[CommentSummaryDto],
    include_in_schema=False,
)
def issue_summary_with_path(
    issue_id: str,
    request: AiExecuteRequest[IssueSummaryRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[CommentSummaryDto]:
    merged_request = request.model_copy(update={"payload": request.payload.model_copy(update={"issue_id": issue_id})})
    return runtime.workflow_service.execute_comment_summary(db, merged_request, issue_id)


@router.get("/search", response_model=AiExecuteResponse[SemanticSearchDto])
def semantic_search(
    project_id: Annotated[str, Query(alias="projectId")],
    q: str,
    actor: Annotated[AiActorDto, Depends(get_search_actor)],
    request_id: Annotated[str, Depends(ensure_request_id)],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
    limit: int | None = Query(default=None, ge=1, le=25),
) -> AiExecuteResponse[SemanticSearchDto]:
    request = AiExecuteRequest[SearchQueryRequest](
        request_id=request_id,
        feature="semantic-search",
        project_id=project_id,
        actor=actor,
        payload=SearchQueryRequest(query=q, limit=limit),
        context_hints=None,
    )
    return runtime.workflow_service.execute_semantic_search(db, request)


@router.post("/issues/estimate-points", response_model=AiExecuteResponse[EstimatePointsResultDto])
def estimate_story_points(
    request: AiExecuteRequest[EstimatePointsRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[EstimatePointsResultDto]:
    return runtime.workflow_service.execute_estimate_story_points(db, request)


@router.post("/sprints/suggest-scope", response_model=AiExecuteResponse[SuggestSprintScopeResultDto])
def suggest_sprint_scope(
    request: AiExecuteRequest[SuggestSprintScopeRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[SuggestSprintScopeResultDto]:
    return runtime.workflow_service.execute_suggest_sprint_scope(db, request)


@router.post("/assignment/suggest", response_model=AiExecuteResponse[AssignmentSuggestionResultDto])
def assignment_suggest(
    request: AiExecuteRequest[AssignmentSuggestionRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[AssignmentSuggestionResultDto]:
    return runtime.workflow_service.execute_assignment_suggestion(db, request)


@router.post("/sprints/report", response_model=AiExecuteResponse[SprintReportNarrativeDto])
def sprint_report(
    request: AiExecuteRequest[SprintReportRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[SprintReportNarrativeDto]:
    sprint_id = _required_payload_id(request.payload.sprint_id, "sprintId")
    return runtime.workflow_service.execute_sprint_report(db, request, sprint_id)


@router.post("/projects/onboarding-briefing", response_model=AiExecuteResponse[OnboardingBriefingDto])
def onboarding_briefing(
    request: AiExecuteRequest[OnboardingBriefingRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[OnboardingBriefingDto]:
    return runtime.workflow_service.execute_onboarding_briefing(db, request)


@router.post("/intake/triage", response_model=AiExecuteResponse[IntakeTriageDto])
def intake_triage(
    request: AiExecuteRequest[IntakeTriageRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[IntakeTriageDto]:
    submission_id = _required_payload_id(request.payload.submission_id, "submissionId")
    return runtime.workflow_service.execute_intake_triage(db, request, submission_id)


@router.post("/intake/forms/draft", response_model=AiExecuteResponse[IntakeFormDraftDto])
def intake_form_draft(
    request: AiExecuteRequest[IntakeFormDraftRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[IntakeFormDraftDto]:
    return runtime.workflow_service.execute_intake_form_draft(db, request)


@router.post("/events/index-sync", status_code=status.HTTP_202_ACCEPTED)
def ingest_domain_event(
    event: AiIndexSyncEventDto,
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> None:
    max_pending = runtime.settings.event_dispatch_max_pending
    if runtime.event_dispatch_pending_count() >= max_pending:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Event dispatch queue is full; retry shortly.",
        )
    runtime.event_dispatch_executor.submit(safe_dispatch_domain_event, event)


@router.post("/stories/estimate-points", response_model=AiExecuteResponse[StoryPointEstimateResultDto])
def story_estimate_points(
    request: AiExecuteRequest[StoryPointEstimateRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[StoryPointEstimateResultDto]:
    return runtime.workflow_service.execute_story_point_estimate(db, request)


@router.post("/workload/developer/explain", response_model=AiExecuteResponse[DeveloperOverloadExplanationDto])
def developer_overload_explain(
    request: AiExecuteRequest[DeveloperOverloadExplainRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[DeveloperOverloadExplanationDto]:
    return runtime.workflow_service.execute_developer_overload_explain(db, request)


@router.post("/workload/sprint/explain", response_model=AiExecuteResponse[SprintOverloadExplanationDto])
def sprint_overload_explain(
    request: AiExecuteRequest[SprintOverloadExplainRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[SprintOverloadExplanationDto]:
    return runtime.workflow_service.execute_sprint_overload_explain(db, request)


@router.post(
    "/index/projects/{project_id}/reindex",
    response_model=OperationAcceptedDto,
    status_code=status.HTTP_202_ACCEPTED,
)
def reindex_project_documents(
    project_id: str,
    db: Annotated[Session, Depends(get_db_session)],
    request_id: Annotated[str, Depends(ensure_request_id)],
) -> OperationAcceptedDto:
    queue_reindex_project(db, project_id=project_id, request_id=request_id)
    return OperationAcceptedDto(
        status="QUEUED",
        message=f"Queued semantic reindex for project {project_id}.",
    )
