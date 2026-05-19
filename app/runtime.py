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
        logger.info("Service runtime ready")


@lru_cache(maxsize=1)
def get_runtime() -> ServiceRuntime:
    runtime = ServiceRuntime()
    runtime.initialize()
    return runtime
