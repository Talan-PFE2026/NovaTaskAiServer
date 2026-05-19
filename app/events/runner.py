from __future__ import annotations

import logging
from threading import Thread

from app.core.config import get_settings
from app.events.consumer import DomainEventConsumer
from app.tasks.indexing import run_reindex_worker_forever

logger = logging.getLogger(__name__)


def main() -> None:
    worker_count = max(1, get_settings().reindex_worker_count)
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
