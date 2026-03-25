from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.dependencies import (
    ensure_request_id,
    get_db_session,
    get_search_actor,
    get_service_runtime,
    verify_internal_auth,
)
from app.runtime import ServiceRuntime
from app.schemas.contracts import (
    AiActorDto,
    AiExecuteRequest,
    AiExecuteResponse,
    AssignmentSuggestionRequest,
    AssignmentSuggestionResultDto,
    DraftIssueRequest,
    DraftProjectRequest,
    IssueDraftDto,
    IssueSummaryDto,
    IssueSummaryRequest,
    IntakeTriageDto,
    ProjectDraftDto,
    SearchQueryRequest,
    SemanticSearchDto,
    SprintSummaryDto,
    SprintSummaryRequest,
)

router = APIRouter(prefix="/v1", dependencies=[Depends(verify_internal_auth)])


@router.post("/drafts/project", response_model=AiExecuteResponse[ProjectDraftDto])
def draft_project(
    request: AiExecuteRequest[DraftProjectRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[ProjectDraftDto]:
    return runtime.workflow_service.execute_project_draft(db, request)


@router.post("/drafts/issue", response_model=AiExecuteResponse[IssueDraftDto])
def draft_issue(
    request: AiExecuteRequest[DraftIssueRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[IssueDraftDto]:
    return runtime.workflow_service.execute_issue_draft(db, request)


@router.post("/assignment/suggest", response_model=AiExecuteResponse[AssignmentSuggestionResultDto])
def assignment_suggest(
    request: AiExecuteRequest[AssignmentSuggestionRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[AssignmentSuggestionResultDto]:
    return runtime.workflow_service.execute_assignment_suggestion(db, request)


@router.post("/sprints/{sprint_id}/summary", response_model=AiExecuteResponse[SprintSummaryDto])
def sprint_summary(
    sprint_id: str,
    request: AiExecuteRequest[SprintSummaryRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[SprintSummaryDto]:
    return runtime.workflow_service.execute_sprint_summary(db, request, sprint_id)


@router.post("/intake/{submission_id}/triage", response_model=AiExecuteResponse[IntakeTriageDto])
def intake_triage(
    submission_id: str,
    request: AiExecuteRequest[dict[str, Any]],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[IntakeTriageDto]:
    return runtime.workflow_service.execute_intake_triage(db, request, submission_id)


@router.post("/issues/{issue_id}/summary", response_model=AiExecuteResponse[IssueSummaryDto])
def issue_summary(
    issue_id: str,
    request: AiExecuteRequest[IssueSummaryRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[IssueSummaryDto]:
    return runtime.workflow_service.execute_issue_summary(db, request, issue_id)


@router.get("/search", response_model=AiExecuteResponse[SemanticSearchDto])
def semantic_search(
    project_id: Annotated[str, Query(alias="projectId")],
    q: str,
    limit: int | None = Query(default=None, ge=1, le=25),
    actor: Annotated[AiActorDto, Depends(get_search_actor)],
    request_id: Annotated[str, Depends(ensure_request_id)],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[SemanticSearchDto]:
    request = AiExecuteRequest[SearchQueryRequest](
        request_id=request_id,
        feature="semantic_search",
        project_id=project_id,
        actor=actor,
        payload=SearchQueryRequest(query=q, limit=limit),
        context_hints=None,
    )
    return runtime.workflow_service.execute_semantic_search(db, request)
