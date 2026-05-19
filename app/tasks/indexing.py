from __future__ import annotations

from datetime import UTC, datetime, timedelta
import logging
from time import sleep
from typing import Any

from sqlalchemy import and_, or_, select

logger = logging.getLogger(__name__)

from app.db.models import ReindexJob
from app.retrieval.service import IndexDocumentInput
from app.runtime import get_runtime
from app.schemas.contracts import IndexDocumentDto

SUPPORTED_INDEX_ENTITY_TYPES = {"ISSUE", "COMMENT", "ATTACHMENT"}
REINDEX_JOB_TYPE = "FULL_PROJECT"
REINDEX_POLL_INTERVAL_SECONDS = 5.0
# After this much wall time without a heartbeat, a RUNNING job is treated as
# abandoned (worker died, OOM, deploy mid-flight) and re-claimable.
REINDEX_CLAIM_LEASE_SECONDS = 600.0


def _payload_value(payload: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = payload.get(key)
        if value:
            return str(value)
    return None


def _parse_datetime(value: Any) -> datetime | None:
    if not value:
        return None
    if isinstance(value, datetime):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


def _join_parts(*parts: Any) -> str:
    normalized = [str(part).strip() for part in parts if part and str(part).strip()]
    return "\n\n".join(normalized)


def _entity_source_url(
    project_id: str,
    entity_type: str,
    entity_id: str,
    *,
    parent_entity_id: str | None = None,
) -> str:
    if entity_type == "ISSUE":
        return f"/projects/{project_id}/backlog?issueId={entity_id}"
    if entity_type == "COMMENT":
        issue_id = parent_entity_id or entity_id
        return f"/projects/{project_id}/backlog?issueId={issue_id}"
    if entity_type == "ATTACHMENT":
        if parent_entity_id:
            return f"/projects/{project_id}/backlog?issueId={parent_entity_id}"
        return f"/projects/{project_id}/planner"
    return f"/projects/{project_id}/search"


def index_issue(project_id: str, issue_id: str, request_id: str | None = None) -> None:
    runtime = get_runtime()
    with runtime.session_factory() as db:
        issue = runtime.internal_client.get_issue_context(project_id, issue_id, request_id)
        body = _join_parts(
            issue.title,
            issue.description or "",
            f"Status: {issue.status}",
            f"Priority: {issue.priority}",
            f"Type: {issue.type}",
            "Labels: " + ", ".join(label.name for label in issue.labels) if issue.labels else "",
            "\n".join(comment.body for comment in issue.comments),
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
                source_updated_at=_parse_datetime(getattr(issue, "updated_at", None)) or datetime.now(UTC),
                source_url=_entity_source_url(project_id, "ISSUE", issue_id),
            ),
        )
        db.commit()


def index_comment(project_id: str, payload: dict[str, Any], request_id: str | None = None) -> None:
    runtime = get_runtime()
    comment_id = _payload_value(payload, "commentId", "comment_id", "id")
    body = _payload_value(payload, "body", "content")
    issue_id = _payload_value(payload, "issueId", "issue_id")
    if not comment_id or not body or not issue_id:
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
                source_url=_entity_source_url(project_id, "COMMENT", comment_id, parent_entity_id=issue_id),
            ),
        )
        db.commit()


def delete_document(
    project_id: str,
    entity_type: str,
    entity_id: str,
    source_updated_at: str | None = None,
) -> None:
    if entity_type not in SUPPORTED_INDEX_ENTITY_TYPES:
        return
    runtime = get_runtime()
    with runtime.session_factory() as db:
        runtime.retrieval_service.delete_document(
            db,
            project_id,
            entity_type,
            entity_id,
            source_updated_at=_parse_datetime(source_updated_at),
        )
        db.commit()


def upsert_document(
    project_id: str,
    entity_type: str,
    entity_id: str,
    source_updated_at: str | None = None,
    request_id: str | None = None,
) -> None:
    if entity_type not in SUPPORTED_INDEX_ENTITY_TYPES:
        return
    runtime = get_runtime()
    document = runtime.internal_client.get_index_document(project_id, entity_type, entity_id, request_id)
    with runtime.session_factory() as db:
        _index_document_from_contract(
            runtime=runtime,
            db=db,
            request_id=request_id,
            document=document,
            fallback_source_updated_at=_parse_datetime(source_updated_at),
        )
        db.commit()


def queue_reindex_project(db, project_id: str, request_id: str | None = None) -> str:
    existing = db.execute(
        select(ReindexJob).where(
            ReindexJob.project_id == project_id,
            ReindexJob.job_type == REINDEX_JOB_TYPE,
            ReindexJob.status.in_(("QUEUED", "RUNNING")),
        ),
    ).scalar_one_or_none()
    if existing is not None:
        return existing.id

    job = ReindexJob(project_id=project_id, job_type=REINDEX_JOB_TYPE, status="QUEUED")
    db.add(job)
    db.flush()
    return job.id


def reindex_project(project_id: str, request_id: str | None = None) -> None:
    runtime = get_runtime()
    with runtime.session_factory() as db:
        queue_reindex_project(db, project_id=project_id, request_id=request_id)
        db.commit()


def run_reindex_worker_forever(poll_interval_seconds: float = REINDEX_POLL_INTERVAL_SECONDS) -> None:
    runtime = get_runtime()
    while True:
        processed = _process_next_reindex_job(runtime)
        if not processed:
            sleep(poll_interval_seconds)


def _process_next_reindex_job(runtime) -> bool:
    claimed = _claim_next_reindex_job(runtime)
    if claimed is None:
        return False
    job_id, project_id = claimed
    try:
        _run_reindex_job(runtime, project_id, job_id=job_id)
    except Exception as exc:
        _mark_reindex_job_failed(runtime, job_id, exc)
        raise
    _mark_reindex_job_completed(runtime, job_id)
    return True


def _claim_next_reindex_job(runtime) -> tuple[str, str] | None:
    # Short transaction: lock + flip QUEUED → RUNNING + commit. Deduplication
    # still holds because skip_locked sees the row until commit, and after
    # commit the WHERE filter (QUEUED, or RUNNING with stale lease) excludes
    # it for other workers. RUNNING-with-stale-lease covers worker crashes.
    stale_cutoff = datetime.now(UTC) - timedelta(seconds=REINDEX_CLAIM_LEASE_SECONDS)
    with runtime.session_factory() as db:
        job = db.execute(
            select(ReindexJob)
            .where(
                ReindexJob.job_type == REINDEX_JOB_TYPE,
                or_(
                    ReindexJob.status == "QUEUED",
                    and_(
                        ReindexJob.status == "RUNNING",
                        or_(
                            ReindexJob.claimed_at.is_(None),
                            ReindexJob.claimed_at < stale_cutoff,
                        ),
                    ),
                ),
            )
            .order_by(ReindexJob.started_at.asc())
            .limit(1)
            .with_for_update(skip_locked=True)
        ).scalar_one_or_none()
        if job is None:
            return None
        was_stale = job.status == "RUNNING"
        job.status = "RUNNING"
        now = datetime.now(UTC)
        job.claimed_at = now
        # Refresh started_at to the actual work-begin time so "how long has
        # this been running?" reflects the current attempt rather than the
        # original enqueue (or the previous, abandoned claim).
        job.started_at = now
        job_id, project_id = job.id, job.project_id
        db.commit()
        if was_stale:
            logger.warning(
                "Reclaimed stale reindex job job_id=%s project_id=%s",
                job_id,
                project_id,
            )
        return job_id, project_id


def _refresh_reindex_claim(runtime, job_id: str) -> None:
    with runtime.session_factory() as db:
        job = db.get(ReindexJob, job_id)
        if job is None:
            return
        job.claimed_at = datetime.now(UTC)
        db.commit()


def _mark_reindex_job_completed(runtime, job_id: str) -> None:
    with runtime.session_factory() as db:
        job = db.get(ReindexJob, job_id)
        if job is None:
            return
        job.status = "COMPLETED"
        job.completed_at = datetime.now(UTC)
        db.commit()


def _mark_reindex_job_failed(runtime, job_id: str, error: BaseException) -> None:
    with runtime.session_factory() as db:
        job = db.get(ReindexJob, job_id)
        if job is None:
            return
        job.status = "FAILED"
        job.completed_at = datetime.now(UTC)
        job.error_message = str(error)
        db.commit()


def _run_reindex_job(runtime, project_id: str, job_id: str | None = None) -> None:
    # Soft-delete in its own short transaction so the embedding-heavy work
    # below runs without a long-held delete lock or snapshot.
    with runtime.session_factory() as db:
        runtime.retrieval_service.delete_project_documents(db, project_id)
        db.commit()

    for entity_type in ("ISSUE", "COMMENT", "ATTACHMENT"):
        page_number = 0
        while True:
            page = runtime.internal_client.export_index_documents(
                project_id,
                entity_type,
                None,
                page=page_number,
            )
            if page.items:
                # One transaction per page bounds lock duration and lets
                # search see results progressively instead of waiting for the
                # whole job to finish.
                with runtime.session_factory() as db:
                    for item in page.items:
                        document = IndexDocumentDto.model_validate(item)
                        _index_document_from_contract(
                            runtime=runtime,
                            db=db,
                            request_id=None,
                            document=document,
                        )
                    db.commit()
                # Refresh the lease so the stale-claim sweeper doesn't pick
                # the job up out from under us during long projects.
                if job_id is not None:
                    _refresh_reindex_claim(runtime, job_id)
            if not page.has_next:
                break
            page_number += 1


def _index_document_from_contract(
    *,
    runtime,
    db,
    request_id: str | None,
    document: IndexDocumentDto,
    fallback_source_updated_at: datetime | None = None,
) -> None:
    if document.entity_type not in SUPPORTED_INDEX_ENTITY_TYPES:
        return

    metadata = dict(document.metadata or {})
    body = document.body or ""
    attachment_id: str | None = None
    if document.entity_type == "ATTACHMENT":
        attachment_id = str(metadata.get("attachmentId") or document.entity_id)
        if attachment_id:
            try:
                downloaded_text, attachment_meta = runtime.retrieval_service.download_attachment_text(
                    runtime.internal_client,
                    request_id,
                    attachment_id,
                )
                if downloaded_text:
                    body = downloaded_text
                metadata.update({
                    "attachmentDownload": attachment_meta,
                })
            except Exception as exc:
                metadata.update({"attachmentExtractionError": str(exc)})

    runtime.retrieval_service.index_document(
        db,
        request_id,
        IndexDocumentInput(
            project_id=document.project_id,
            entity_type=document.entity_type,
            entity_id=document.entity_id,
            parent_entity_id=document.parent_entity_id,
            title=document.title,
            body=body,
            attachment_id=attachment_id,
            source_updated_at=document.source_updated_at or fallback_source_updated_at or datetime.now(UTC),
            source_url=document.source_url or _entity_source_url(
                document.project_id,
                document.entity_type,
                document.entity_id,
                parent_entity_id=document.parent_entity_id,
            ),
            extra_metadata=metadata,
        ),
    )
