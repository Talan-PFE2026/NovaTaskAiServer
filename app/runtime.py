from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import logging

from sqlalchemy import text

from app.clients.novatask.internal_client import NovaTaskInternalClient
from app.core.config import get_settings
from app.core.logging_config import configure_console_logging
from app.db.models import Base
from app.db.session import create_engine_and_session_factory
from app.llm.registry import ProviderRegistry
from app.prompts.registry import PromptRegistry
from app.retrieval.service import RetrievalService
from app.workflows.service import WorkflowService

logger = logging.getLogger(__name__)

# Stable advisory-lock key for schema bootstrap/verification. Two instances
# racing on CREATE EXTENSION / ADD CONSTRAINT can collide; the lock auto-
# releases at transaction commit.
_SCHEMA_BOOTSTRAP_LOCK_KEY = 0x4E76  # "Nv"


class ServiceRuntime:
    def __init__(self) -> None:
        self.settings = get_settings()
        configure_console_logging(self.settings.log_level)
        self.engine, self.session_factory = create_engine_and_session_factory(self.settings)
        self.provider_registry = ProviderRegistry(self.settings)
        self.internal_client = NovaTaskInternalClient(self.settings)
        self.prompt_registry = PromptRegistry(self.settings.prompt_root_path)
        _, _, embedding_model = self.provider_registry.get_embedding_model()
        self.retrieval_service = RetrievalService(self.settings, embedding_model)
        self.workflow_service = WorkflowService(
            internal_client=self.internal_client,
            provider_registry=self.provider_registry,
            prompt_registry=self.prompt_registry,
            retrieval_service=self.retrieval_service,
            session_factory=self.session_factory,
        )
        # Dedicated pool so /events/index-sync dispatches do not contend with
        # the Starlette threadpool that serves request handlers.
        self.event_dispatch_executor = ThreadPoolExecutor(
            max_workers=4,
            thread_name_prefix="ai-event-dispatch",
        )

    def event_dispatch_pending_count(self) -> int:
        # ThreadPoolExecutor exposes no public depth metric. Reading the
        # internal queue is the documented backpressure approach for
        # CPython's stdlib executor.
        return self.event_dispatch_executor._work_queue.qsize()  # type: ignore[attr-defined]

    def initialize(self) -> None:
        logger.info(
            "Initializing service runtime environment=%s internal_base_url=%s ollama_base_url=%s nvidia_base_url=%s groq_base_url=%s cloudflare_workers_ai_base_url=%s chat_provider=%s fast_model=%s reasoning_model=%s embedding_model=%s auto_create_schema=%s",
            self.settings.environment,
            self.settings.novatask_internal_base_url,
            self.settings.ollama_base_url,
            self.settings.nvidia_base_url,
            self.settings.groq_base_url,
            self.settings.cloudflare_workers_ai_base_url,
            self.settings.chat_provider_default,
            self.settings.chat_model_fast,
            self.settings.chat_model_reasoning,
            self.settings.embedding_model,
            self.settings.auto_create_schema,
        )
        self.provider_registry.validate_startup()
        if self.settings.auto_create_schema:
            with self.engine.begin() as connection:
                connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            Base.metadata.create_all(self.engine)
            # create_all only creates missing TABLES — it won't add new
            # constraints to a table that already exists. Apply them
            # idempotently so dev databases bootstrapped on older revisions
            # don't trip ON CONFLICT at runtime.
            self._bootstrap_schema_constraints()
        self._verify_required_constraints()
        logger.info("Service runtime ready")

    def _bootstrap_schema_constraints(self) -> None:
        with self.engine.begin() as connection:
            connection.execute(
                text("SELECT pg_advisory_xact_lock(:key)"),
                {"key": _SCHEMA_BOOTSTRAP_LOCK_KEY},
            )
            # Dedupe rows that would violate uq_documents_project_entity.
            connection.execute(text(
                """
                WITH ranked AS (
                    SELECT id,
                           ROW_NUMBER() OVER (
                               PARTITION BY project_id, entity_type, entity_id
                               ORDER BY source_updated_at DESC NULLS LAST, id ASC
                           ) AS rn
                    FROM documents
                )
                DELETE FROM document_chunks
                WHERE document_id IN (SELECT id FROM ranked WHERE rn > 1)
                """
            ))
            connection.execute(text(
                """
                WITH ranked AS (
                    SELECT id,
                           ROW_NUMBER() OVER (
                               PARTITION BY project_id, entity_type, entity_id
                               ORDER BY source_updated_at DESC NULLS LAST, id ASC
                           ) AS rn
                    FROM documents
                )
                DELETE FROM documents
                WHERE id IN (SELECT id FROM ranked WHERE rn > 1)
                """
            ))
            connection.execute(text(
                """
                DO $$
                BEGIN
                    IF NOT EXISTS (
                        SELECT 1 FROM pg_constraint
                        WHERE conname = 'uq_documents_project_entity'
                    ) THEN
                        ALTER TABLE documents
                        ADD CONSTRAINT uq_documents_project_entity
                        UNIQUE (project_id, entity_type, entity_id);
                    END IF;
                END $$
                """
            ))
            connection.execute(text(
                "ALTER TABLE reindex_jobs ADD COLUMN IF NOT EXISTS claimed_at TIMESTAMP WITH TIME ZONE"
            ))

    def _verify_required_constraints(self) -> None:
        with self.engine.begin() as connection:
            connection.execute(
                text("SELECT pg_advisory_xact_lock(:key)"),
                {"key": _SCHEMA_BOOTSTRAP_LOCK_KEY},
            )
            constraint_present = connection.execute(text(
                "SELECT 1 FROM pg_constraint WHERE conname = 'uq_documents_project_entity'"
            )).scalar_one_or_none()
            if constraint_present is None:
                raise RuntimeError(
                    "Required constraint uq_documents_project_entity is missing on documents. "
                    "Run 'alembic upgrade head' before starting the service, or enable AUTO_CREATE_SCHEMA in dev."
                )
            claimed_at_present = connection.execute(text(
                "SELECT 1 FROM information_schema.columns "
                "WHERE table_name = 'reindex_jobs' AND column_name = 'claimed_at'"
            )).scalar_one_or_none()
            if claimed_at_present is None:
                raise RuntimeError(
                    "Required column reindex_jobs.claimed_at is missing. "
                    "Run 'alembic upgrade head' before starting the service, or enable AUTO_CREATE_SCHEMA in dev."
                )


@lru_cache(maxsize=1)
def get_runtime() -> ServiceRuntime:
    runtime = ServiceRuntime()
    runtime.initialize()
    return runtime
