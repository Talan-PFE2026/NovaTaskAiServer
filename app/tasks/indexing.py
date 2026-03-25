from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from app.retrieval.service import IndexDocumentInput
from app.runtime import get_runtime
from app.tasks.celery_app import celery_app


def _payload_value(payload: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = payload.get(key)
        if value:
            return str(value)
    return None


@celery_app.task(name="index_issue")
def index_issue(project_id: str, issue_id: str, request_id: str | None = None) -> None:
    runtime = get_runtime()
    with runtime.session_factory() as db:
        issue = runtime.internal_client.get_issue_context(project_id, issue_id, request_id)
        body = "\n\n".join(
            [
                issue.title,
                issue.description or "",
                "\n".join(comment.body for comment in issue.comments),
            ],
        ).strip()
        runtime.retrieval_service.index_document(
            db,
            request_id,
            IndexDocumentInput(
                project_id=project_id,
                entity_type="ISSUE",
                entity_id=issue_id,
                title=issue.title,
                body=body,
                source_updated_at=datetime.now(UTC),
            ),
        )
        db.commit()


@celery_app.task(name="index_comment")
def index_comment(project_id: str, payload: dict[str, Any], request_id: str | None = None) -> None:
    runtime = get_runtime()
    comment_id = _payload_value(payload, "commentId", "comment_id", "id")
    body = _payload_value(payload, "body", "content")
    issue_id = _payload_value(payload, "issueId", "issue_id")
    if not comment_id or not body:
        return
    with runtime.session_factory() as db:
        runtime.retrieval_service.index_document(
            db,
            request_id,
            IndexDocumentInput(
                project_id=project_id,
                entity_type="COMMENT",
                entity_id=comment_id,
                parent_entity_id=issue_id,
                title=f"Comment {comment_id}",
                body=body,
                source_updated_at=datetime.now(UTC),
            ),
        )
        db.commit()


@celery_app.task(name="index_attachment")
def index_attachment(project_id: str, payload: dict[str, Any], request_id: str | None = None) -> None:
    runtime = get_runtime()
    attachment_id = _payload_value(payload, "attachmentId", "attachment_id", "id")
    issue_id = _payload_value(payload, "issueId", "issue_id")
    if not attachment_id:
        return
    text, attachment_meta = runtime.retrieval_service.download_attachment_text(
        runtime.internal_client,
        request_id,
        attachment_id,
    )
    if not text.strip():
        return
    with runtime.session_factory() as db:
        runtime.retrieval_service.index_document(
            db,
            request_id,
            IndexDocumentInput(
                project_id=project_id,
                entity_type="ATTACHMENT",
                entity_id=attachment_id,
                parent_entity_id=issue_id,
                attachment_id=attachment_id,
                title=attachment_meta["filename"],
                body=text,
                source_updated_at=datetime.now(UTC),
                source_url=attachment_meta["downloadUrl"],
                extra_metadata={"mimeType": attachment_meta.get("mimeType")},
            ),
        )
        db.commit()


@celery_app.task(name="index_template")
def index_template(project_id: str, payload: dict[str, Any], request_id: str | None = None) -> None:
    runtime = get_runtime()
    template_id = _payload_value(payload, "templateId", "template_id", "id")
    name = _payload_value(payload, "name", "title")
    description = _payload_value(payload, "description")
    if not template_id or not name:
        return
    with runtime.session_factory() as db:
        runtime.retrieval_service.index_document(
            db,
            request_id,
            IndexDocumentInput(
                project_id=project_id,
                entity_type="TEMPLATE",
                entity_id=template_id,
                title=name,
                body=description or name,
                source_updated_at=datetime.now(UTC),
            ),
        )
        db.commit()


@celery_app.task(name="index_intake_submission")
def index_intake_submission(project_id: str, submission_id: str, request_id: str | None = None) -> None:
    runtime = get_runtime()
    with runtime.session_factory() as db:
        submission = runtime.internal_client.get_intake_submission(submission_id, request_id)
        body = "\n".join(f"{answer.question}: {answer.answer}" for answer in submission.answers)
        runtime.retrieval_service.index_document(
            db,
            request_id,
            IndexDocumentInput(
                project_id=project_id,
                entity_type="INTAKE_SUBMISSION",
                entity_id=submission_id,
                title=submission.form_name,
                body=body,
                source_updated_at=datetime.now(UTC),
            ),
        )
        db.commit()


@celery_app.task(name="delete_document")
def delete_document(project_id: str, entity_type: str, entity_id: str) -> None:
    runtime = get_runtime()
    with runtime.session_factory() as db:
        runtime.retrieval_service.delete_document(db, project_id, entity_type, entity_id)
        db.commit()


@celery_app.task(name="reindex_project")
def reindex_project(project_id: str, request_id: str | None = None) -> None:
    runtime = get_runtime()
    exporters = {
        "issues": "ISSUE",
        "comments": "COMMENT",
        "templates": "TEMPLATE",
        "intake-submissions": "INTAKE_SUBMISSION",
    }
    with runtime.session_factory() as db:
        for export_name, entity_type in exporters.items():
            cursor: str | None = None
            while True:
                page = runtime.internal_client.export_index_page(
                    project_id,
                    export_name,
                    request_id,
                    cursor=cursor,
                )
                for item in page.items:
                    entity_id = _payload_value(item, "entityId", "id")
                    title = _payload_value(item, "title", "name") or entity_type
                    content = _payload_value(item, "content", "description", "body") or title
                    if not entity_id:
                        continue
                    runtime.retrieval_service.index_document(
                        db,
                        request_id,
                        IndexDocumentInput(
                            project_id=project_id,
                            entity_type=entity_type,
                            entity_id=entity_id,
                            parent_entity_id=_payload_value(item, "parentEntityId", "parentId"),
                            attachment_id=_payload_value(item, "attachmentId"),
                            title=title,
                            body=content,
                            source_updated_at=datetime.now(UTC),
                            source_url=item.get("sourceUrl"),
                            extra_metadata=item.get("metadata"),
                        ),
                    )
                cursor = page.next_cursor
                if not cursor:
                    break
        db.commit()
