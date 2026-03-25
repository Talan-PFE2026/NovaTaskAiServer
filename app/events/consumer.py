from __future__ import annotations

import json
import logging

from confluent_kafka import Consumer

from app.core.config import get_settings
from app.schemas.contracts import DomainEventDto
from app.tasks.indexing import (
    delete_document,
    index_attachment,
    index_comment,
    index_intake_submission,
    index_issue,
    reindex_project,
)

logger = logging.getLogger(__name__)


EVENT_ENTITY_TYPES = {
    "IssueDeleted": "ISSUE",
    "CommentDeleted": "COMMENT",
    "AttachmentDeleted": "ATTACHMENT",
}


class DomainEventConsumer:
    def __init__(self) -> None:
        settings = get_settings()
        self.settings = settings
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
            payload = json.loads(message.value().decode("utf-8"))
            event = DomainEventDto.model_validate(payload)
            self.dispatch(event)

    def dispatch(self, event: DomainEventDto) -> None:
        request_id = event.event_id
        project_id = event.project_id
        if not project_id:
            return
        if event.event_type in {"IssueCreated", "IssueUpdated"}:
            index_issue.delay(project_id=project_id, issue_id=event.aggregate_id, request_id=request_id)
            return
        if event.event_type in {"CommentCreated", "CommentUpdated"}:
            index_comment.delay(project_id=project_id, payload=event.payload, request_id=request_id)
            return
        if event.event_type == "AttachmentUploaded":
            index_attachment.delay(project_id=project_id, payload=event.payload, request_id=request_id)
            return
        if event.event_type == "IntakeSubmitted":
            index_intake_submission.delay(
                project_id=project_id,
                submission_id=event.aggregate_id,
                request_id=request_id,
            )
            return
        if event.event_type in EVENT_ENTITY_TYPES:
            delete_document.delay(
                project_id=project_id,
                entity_type=EVENT_ENTITY_TYPES[event.event_type],
                entity_id=event.aggregate_id,
            )
            return
        if event.event_type in {"SprintUpdated", "SprintCompleted"}:
            reindex_project.delay(project_id=project_id, request_id=request_id)
