from __future__ import annotations

from threading import Thread

from app.events.consumer import DomainEventConsumer
from app.tasks.indexing import run_reindex_worker_forever


def main() -> None:
    Thread(target=run_reindex_worker_forever, name="ai-reindex-worker", daemon=True).start()
    DomainEventConsumer().run_forever()


if __name__ == "__main__":
    main()
