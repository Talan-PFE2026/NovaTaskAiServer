from __future__ import annotations

from celery import Celery

from app.core.config import get_settings

settings = get_settings()

celery_app = Celery(
    "novatask_ai_service",
    broker=settings.redis_url,
    backend=settings.redis_url,
)
celery_app.conf.update(
    task_default_queue="novatask-ai",
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
)
