from __future__ import annotations

from app.events.consumer import DomainEventConsumer


def main() -> None:
    DomainEventConsumer().run_forever()


if __name__ == "__main__":
    main()
