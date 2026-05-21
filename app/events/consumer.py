from __future__ import annotations

import json
import logging

from confluent_kafka import Consumer
from confluent_kafka.admin import AdminClient, NewTopic

from app.core.config import get_settings
from app.schemas.contracts import AiIndexSyncEventDto
from app.tasks.indexing import (
    delete_document,
    upsert_document,
)

logger = logging.getLogger(__name__)


def _ensure_topic(bootstrap_servers: str, topic: str) -> None:
    admin = AdminClient({"bootstrap.servers": bootstrap_servers})
    existing = admin.list_topics(timeout=10).topics
    if topic not in existing:
        futures = admin.create_topics([NewTopic(topic, num_partitions=1, replication_factor=1)])
        futures[topic].result()
        logger.info("Created Kafka topic %s", topic)


class DomainEventConsumer:
    def __init__(self) -> None:
        settings = get_settings()
        self.settings = settings
        _ensure_topic(settings.kafka_bootstrap_servers, settings.kafka_topic_domain_events)
        self.consumer = Consumer(
            {
                "bootstrap.servers": settings.kafka_bootstrap_servers,
                "group.id": "novatask-ai-service",
                "auto.offset.reset": "earliest",
            },
        )

    def run_forever(self) -> None:
        self.consumer.subscribe([self.settings.kafka_topic_domain_events])
        logger.info("Subscribed to %s", self.settings.kafka_topic_domain_events)
        while True:
            message = self.consumer.poll(1.0)
            if message is None:
                continue
            if message.error():
                logger.error("Kafka error: %s", message.error())
                continue
            try:
                payload = json.loads(message.value().decode("utf-8"))
                event = AiIndexSyncEventDto.model_validate(payload)
            except Exception:
                logger.exception(
                    "Dropping malformed Kafka message topic=%s partition=%s offset=%s",
                    message.topic(),
                    message.partition(),
                    message.offset(),
                )
                continue
            self.dispatch(event)

    def dispatch(self, event: AiIndexSyncEventDto) -> None:
        safe_dispatch_domain_event(event)


def dispatch_domain_event(event: AiIndexSyncEventDto) -> None:
    request_id = event.event_id
    if event.op == "DELETE":
        delete_document(
            project_id=event.project_id,
            entity_type=event.entity_type,
            entity_id=event.entity_id,
            source_updated_at=event.source_updated_at.isoformat() if event.source_updated_at else None,
        )
        return
    if event.entity_type in {"ISSUE", "COMMENT", "ATTACHMENT"}:
        upsert_document(
            project_id=event.project_id,
            entity_type=event.entity_type,
            entity_id=event.entity_id,
            source_updated_at=event.source_updated_at.isoformat() if event.source_updated_at else None,
            request_id=request_id,
        )
        return


def safe_dispatch_domain_event(event: AiIndexSyncEventDto) -> None:
    """Background-safe wrapper: log and swallow so the executor doesn't drop failures silently."""
    try:
        dispatch_domain_event(event)
    except Exception:
        logger.exception(
            "Background dispatch failed event_id=%s op=%s entity_type=%s entity_id=%s",
            event.event_id,
            event.op,
            event.entity_type,
            event.entity_id,
        )
