from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.models import Base, ReindexJob
from app.schemas.contracts import IndexDocumentDto
from app.tasks import indexing


def _make_factory():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine, tables=[ReindexJob.__table__])
    return sessionmaker(bind=engine, expire_on_commit=False)


def _make_doc(entity_id: str) -> dict:
    return IndexDocumentDto(
        entity_type="ISSUE",
        entity_id=entity_id,
        project_id="proj-1",
        title=f"Issue {entity_id}",
        body="body",
        source_updated_at=datetime.now(UTC),
        source_url=f"/projects/proj-1/backlog?issueId={entity_id}",
    ).model_dump()


class _RuntimeStub:
    def __init__(self, factory) -> None:
        self.session_factory = factory
        self.delete_calls = 0
        self.index_calls = 0
        self.fail_next_index = False
        self.always_fail = False

        def _index(db, request_id, doc_input):
            self.index_calls += 1
            if self.always_fail:
                raise RuntimeError("always broken")
            if self.fail_next_index:
                self.fail_next_index = False
                raise RuntimeError("indexing exploded")

        def _delete(db, project_id):
            self.delete_calls += 1

        def _export(project_id, entity_type, request_id, *, page=0):
            if entity_type == "ISSUE" and page == 0:
                return SimpleNamespace(items=[_make_doc("issue-1")], has_next=False)
            return SimpleNamespace(items=[], has_next=False)

        self.retrieval_service = SimpleNamespace(
            index_document=_index,
            delete_project_documents=_delete,
        )
        self.internal_client = SimpleNamespace(export_index_documents=_export)


def _queue_job(factory) -> str:
    with factory() as db:
        job = ReindexJob(
            project_id="proj-1",
            job_type=indexing.REINDEX_JOB_TYPE,
            status="QUEUED",
        )
        db.add(job)
        db.commit()
        return job.id


def test_partial_failure_requeues_job_with_attempt_incremented() -> None:
    factory = _make_factory()
    runtime = _RuntimeStub(factory)
    runtime.fail_next_index = True
    job_id = _queue_job(factory)

    processed = indexing._process_next_reindex_job(runtime)
    assert processed is True

    with factory() as db:
        row = db.get(ReindexJob, job_id)
        assert row is not None
        assert row.status == "QUEUED"
        assert row.attempt_count == 1
        assert row.soft_delete_done is True
        assert row.error_message == "indexing exploded"
        assert row.claimed_at is None
        assert row.completed_at is None


def test_retry_does_not_redelete_already_indexed_documents() -> None:
    factory = _make_factory()
    runtime = _RuntimeStub(factory)
    runtime.fail_next_index = True
    _queue_job(factory)

    # First attempt fails after the project-wide soft-delete ran and one
    # document was re-indexed. A retry that re-ran delete_project_documents
    # would clobber that already-revived document.
    indexing._process_next_reindex_job(runtime)
    assert runtime.delete_calls == 1

    # Second attempt: no failure injected — should skip the redundant delete
    # and complete the job.
    indexing._process_next_reindex_job(runtime)

    assert runtime.delete_calls == 1, (
        "soft-delete must not run again on retry; otherwise docs revived by "
        "the prior attempt would be deleted out from under search"
    )

    with factory() as db:
        row = db.execute(select(ReindexJob)).scalar_one()
        assert row.status == "COMPLETED"
        assert row.attempt_count == 1
        assert row.soft_delete_done is True
        assert row.completed_at is not None


def test_exhausted_retries_settles_on_failed() -> None:
    factory = _make_factory()
    runtime = _RuntimeStub(factory)
    runtime.always_fail = True
    job_id = _queue_job(factory)

    for _ in range(indexing.MAX_REINDEX_ATTEMPTS):
        processed = indexing._process_next_reindex_job(runtime)
        assert processed is True

    with factory() as db:
        row = db.get(ReindexJob, job_id)
        assert row is not None
        assert row.status == "FAILED"
        assert row.attempt_count == indexing.MAX_REINDEX_ATTEMPTS
        assert row.error_message == "always broken"
        assert row.completed_at is not None

    # The soft-delete should still have run exactly once across all attempts.
    assert runtime.delete_calls == 1

    # And a FAILED job should not be re-claimed.
    assert indexing._process_next_reindex_job(runtime) is False
