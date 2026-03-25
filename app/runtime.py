from __future__ import annotations

from functools import lru_cache

from sqlalchemy import text

from app.clients.novatask.internal_client import NovaTaskInternalClient
from app.core.config import get_settings
from app.db.models import Base
from app.db.session import create_engine_and_session_factory
from app.llm.registry import ProviderRegistry
from app.prompts.registry import PromptRegistry
from app.retrieval.service import RetrievalService
from app.workflows.service import WorkflowService


class ServiceRuntime:
    def __init__(self) -> None:
        self.settings = get_settings()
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
        )

    def initialize(self) -> None:
        self.provider_registry.validate_startup()
        if self.settings.auto_create_schema:
            with self.engine.begin() as connection:
                connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            Base.metadata.create_all(self.engine)


@lru_cache(maxsize=1)
def get_runtime() -> ServiceRuntime:
    runtime = ServiceRuntime()
    runtime.initialize()
    return runtime
