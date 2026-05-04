from __future__ import annotations

from typing import Any

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.core.config import Settings
from app.core.exceptions import ServiceError, internal_service_request_error
from app.schemas.contracts import (
    AiAttachmentDownloadDto,
    AiIntakeSubmissionContextDto,
    AiIssueContextDto,
    AiOnboardingContextDto,
    AiPlannerContextDto,
    AiProjectMembersDto,
    AiProjectSnapshotDto,
    AiSprintContextDto,
    IndexDocumentDto,
    IndexPageDto,
)


def _retry_http_error(exc: BaseException) -> bool:
    return (
        isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code >= 500
    ) or (
        isinstance(exc, ServiceError) and exc.retryable
    )


class NovaTaskInternalClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client = httpx.Client(
            base_url=settings.novatask_internal_base_url.rstrip("/"),
            timeout=settings.internal_request_timeout_seconds,
        )

    @retry(
        retry=retry_if_exception(_retry_http_error),
        wait=wait_exponential(min=0.25, max=2),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def _get(
        self,
        path: str,
        request_id: str | None,
        *,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            response = self._client.get(
                path,
                params=params,
                headers={
                    "X-Internal-Service-Name": self.settings.novatask_internal_service_name,
                    "X-Internal-Service-Key": self.settings.novatask_internal_api_key,
                    **({"X-Request-Id": request_id} if request_id else {}),
                },
            )
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            raise internal_service_request_error(
                exc,
                service_name="NovaTask backend",
                base_url=str(self._client.base_url),
                timeout_seconds=self.settings.internal_request_timeout_seconds,
                operation=f"calling {path}",
            ) from exc

    def get_project_snapshot(self, project_id: str, request_id: str | None) -> AiProjectSnapshotDto:
        return AiProjectSnapshotDto.model_validate(
            self._get(f"/internal/ai/projects/{project_id}", request_id),
        )

    def get_project_members(self, project_id: str, request_id: str | None) -> AiProjectMembersDto:
        return AiProjectMembersDto.model_validate(
            self._get(
                f"/internal/ai/projects/{project_id}/members",
                request_id,
                params={"include": "skills,workload"},
            ),
        )

    def get_planner_context(self, project_id: str, request_id: str | None) -> AiPlannerContextDto:
        return AiPlannerContextDto.model_validate(
            self._get(f"/internal/ai/projects/{project_id}/planner-context", request_id),
        )

    def get_issue_context(
        self,
        project_id: str,
        issue_id: str,
        request_id: str | None,
    ) -> AiIssueContextDto:
        return AiIssueContextDto.model_validate(
            self._get(f"/internal/ai/projects/{project_id}/issues/{issue_id}", request_id),
        )

    def get_sprint_context(
        self,
        project_id: str,
        sprint_id: str,
        request_id: str | None,
    ) -> AiSprintContextDto:
        return AiSprintContextDto.model_validate(
            self._get(f"/internal/ai/projects/{project_id}/sprints/{sprint_id}", request_id),
        )

    def get_onboarding_context(
        self,
        project_id: str,
        member_id: str,
        request_id: str | None,
    ) -> AiOnboardingContextDto:
        return AiOnboardingContextDto.model_validate(
            self._get(
                f"/internal/ai/projects/{project_id}/onboarding-context",
                request_id,
                params={"memberId": member_id},
            ),
        )

    def get_intake_submission(
        self,
        submission_id: str,
        request_id: str | None,
    ) -> AiIntakeSubmissionContextDto:
        return AiIntakeSubmissionContextDto.model_validate(
            self._get(f"/internal/ai/intake-submissions/{submission_id}", request_id),
        )

    def get_attachment_download_url(
        self,
        attachment_id: str,
        request_id: str | None,
    ) -> AiAttachmentDownloadDto:
        return AiAttachmentDownloadDto.model_validate(
            self._get(f"/internal/ai/attachments/{attachment_id}/download-url", request_id),
        )

    def export_index_page(
        self,
        project_id: str,
        entity_type: str,
        request_id: str | None,
        *,
        page: int = 0,
        size: int = 100,
    ) -> IndexPageDto:
        return IndexPageDto.model_validate(
            self._get(
                f"/internal/ai/projects/{project_id}/index/{entity_type}",
                request_id,
                params={"page": page, "size": size},
            ),
        )

    def get_index_document(
        self,
        project_id: str,
        entity_type: str,
        entity_id: str,
        request_id: str | None,
    ) -> IndexDocumentDto:
        return IndexDocumentDto.model_validate(
            self._get(
                f"/internal/ai/projects/{project_id}/index-documents/{entity_type}/{entity_id}",
                request_id,
            ),
        )

    def export_index_documents(
        self,
        project_id: str,
        entity_type: str,
        request_id: str | None,
        *,
        page: int = 0,
        size: int = 100,
    ) -> IndexPageDto:
        return IndexPageDto.model_validate(
            self._get(
                f"/internal/ai/projects/{project_id}/index-documents",
                request_id,
                params={"entityType": entity_type, "page": page, "size": size},
            ),
        )
