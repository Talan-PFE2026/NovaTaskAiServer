from __future__ import annotations

import logging
import os
from threading import Thread

from app.core.config import get_settings
from app.core.logging_config import configure_console_logging
from app.core.metrics import start_metrics_server
from app.core.tracing import configure_tracing, instrument_confluent_kafka
from app.events.consumer import DomainEventConsumer
from app.tasks.indexing import run_reindex_worker_forever

logger = logging.getLogger(__name__)


def main() -> None:
    settings = get_settings()
    configure_console_logging(settings.log_level)
    # Observability for the standalone consumer process: traces (incl. Kafka and
    # the httpx calls it makes while indexing) and a Prometheus scrape endpoint.
    configure_tracing("novatask-ai-events")
    instrument_confluent_kafka()
    start_metrics_server(int(os.getenv("AI_EVENTS_METRICS_PORT", "8002")))

    worker_count = max(1, settings.reindex_worker_count)
    logger.info("Starting reindex workers count=%d", worker_count)
    for index in range(worker_count):
        Thread(
            target=run_reindex_worker_forever,
            name=f"ai-reindex-worker-{index}",
            daemon=True,
        ).start()
    DomainEventConsumer().run_forever()


if __name__ == "__main__":
    main()
