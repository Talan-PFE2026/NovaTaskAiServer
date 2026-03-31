from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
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
    IntakeTriageRequest,
    IntakeTriageDto,
    ProjectCopilotChatRequest,
    ProjectCopilotResponseDto,
    ProjectDraftDto,
    SearchQueryRequest,
    SemanticSearchDto,
    SprintSummaryDto,
    SprintSummaryRequest,
)

router = APIRouter(prefix="/v1", dependencies=[Depends(verify_internal_auth)])


def _required_payload_id(value: str | None, field_name: str) -> str:
    if value:
        return value
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        detail=f"payload.{field_name} is required for this endpoint.",
    )


@router.post("/drafts/project", response_model=AiExecuteResponse[ProjectDraftDto])
def draft_project(
    request: AiExecuteRequest[DraftProjectRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[ProjectDraftDto]:
    return runtime.workflow_service.execute_project_draft(db, request)


@router.post("/projects/copilot/chat", response_model=AiExecuteResponse[ProjectCopilotResponseDto])
def project_copilot_chat(
    request: AiExecuteRequest[ProjectCopilotChatRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[ProjectCopilotResponseDto]:
    return runtime.workflow_service.execute_project_copilot(db, request)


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


@router.post("/sprints/summary", response_model=AiExecuteResponse[SprintSummaryDto])
def sprint_summary(
    request: AiExecuteRequest[SprintSummaryRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[SprintSummaryDto]:
    sprint_id = _required_payload_id(request.payload.sprint_id, "sprintId")
    return runtime.workflow_service.execute_sprint_summary(db, request, sprint_id)


@router.post("/sprints/{sprint_id}/summary", response_model=AiExecuteResponse[SprintSummaryDto], include_in_schema=False)
def sprint_summary_with_path(
    sprint_id: str,
    request: AiExecuteRequest[SprintSummaryRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[SprintSummaryDto]:
    merged_request = request.model_copy(update={"payload": request.payload.model_copy(update={"sprint_id": sprint_id})})
    return runtime.workflow_service.execute_sprint_summary(db, merged_request, sprint_id)


@router.post("/intake/triage", response_model=AiExecuteResponse[IntakeTriageDto])
def intake_triage(
    request: AiExecuteRequest[IntakeTriageRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[IntakeTriageDto]:
    submission_id = _required_payload_id(request.payload.submission_id, "submissionId")
    return runtime.workflow_service.execute_intake_triage(db, request, submission_id)


@router.post("/intake/{submission_id}/triage", response_model=AiExecuteResponse[IntakeTriageDto], include_in_schema=False)
def intake_triage_with_path(
    submission_id: str,
    request: AiExecuteRequest[IntakeTriageRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[IntakeTriageDto]:
    merged_request = request.model_copy(
        update={"payload": request.payload.model_copy(update={"submission_id": submission_id})},
    )
    return runtime.workflow_service.execute_intake_triage(db, merged_request, submission_id)


@router.post("/issues/summary", response_model=AiExecuteResponse[IssueSummaryDto])
def issue_summary(
    request: AiExecuteRequest[IssueSummaryRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[IssueSummaryDto]:
    issue_id = _required_payload_id(request.payload.issue_id, "issueId")
    return runtime.workflow_service.execute_issue_summary(db, request, issue_id)


@router.post("/issues/{issue_id}/summary", response_model=AiExecuteResponse[IssueSummaryDto], include_in_schema=False)
def issue_summary_with_path(
    issue_id: str,
    request: AiExecuteRequest[IssueSummaryRequest],
    db: Annotated[Session, Depends(get_db_session)],
    runtime: Annotated[ServiceRuntime, Depends(get_service_runtime)],
) -> AiExecuteResponse[IssueSummaryDto]:
    merged_request = request.model_copy(update={"payload": request.payload.model_copy(update={"issue_id": issue_id})})
    return runtime.workflow_service.execute_issue_summary(db, merged_request, issue_id)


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
