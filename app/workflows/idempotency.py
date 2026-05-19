from __future__ import annotations

from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
import logging
from typing import Any

from sqlalchemy.orm import Session

from app.db.models import IdempotencyRecord

logger = logging.getLogger(__name__)

# 24h matches the doc's suggested TTL. The cache exists to absorb client
# retries on transient failures (timeouts, 502s) at the 40 RPM ceiling, not
# to serve as long-lived deduplication.
IDEMPOTENCY_TTL_SECONDS = 24 * 60 * 60

# Per-request context so the workflow layer can read the X-Idempotency-Key
# header without every execute_* method having to thread it through.
_idempotency_key_var: ContextVar[str | None] = ContextVar(
    "novatask_ai_idempotency_key", default=None
)


def set_current_idempotency_key(key: str | None) -> None:
    _idempotency_key_var.set(key)


def get_current_idempotency_key() -> str | None:
    return _idempotency_key_var.get()


def lookup(db: Session, *, feature: str, key: str | None) -> dict[str, Any] | None:
    if not key:
        return None
    try:
        record = db.get(IdempotencyRecord, key)
    except Exception:
        logger.exception(
            "Idempotency lookup failed key=%s feature=%s",
            key,
            feature,
        )
        return None
    if record is None:
        return None
    if record.feature != feature:
        # Reusing one key across features means client error or collision —
        # returning the stored payload would hand back a wrong-shaped DTO.
        logger.warning(
            "Idempotency key reused across features key=%s stored_feature=%s requested_feature=%s",
            key,
            record.feature,
            feature,
        )
        return None
    # SQLite (used in tests) stores naive datetimes even when the column is
    # TIMESTAMPTZ; Postgres returns tz-aware. Normalize so the comparison
    # works the same in both.
    expires_at = record.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    if expires_at <= datetime.now(UTC):
        return None
    return record.response_json


def store(
    db: Session,
    *,
    feature: str,
    key: str | None,
    response_json: dict[str, Any],
    status_code: int = 200,
    ttl_seconds: int = IDEMPOTENCY_TTL_SECONDS,
) -> None:
    if not key:
        return
    try:
        now = datetime.now(UTC)
        expires_at = now + timedelta(seconds=ttl_seconds)
        existing = db.get(IdempotencyRecord, key)
        if existing is not None:
            existing.feature = feature
            existing.response_json = response_json
            existing.status_code = status_code
            existing.created_at = now
            existing.expires_at = expires_at
        else:
            db.add(IdempotencyRecord(
                key=key,
                feature=feature,
                response_json=response_json,
                status_code=status_code,
                created_at=now,
                expires_at=expires_at,
            ))
        db.commit()
    except Exception:
        logger.exception(
            "Idempotency store failed key=%s feature=%s",
            key,
            feature,
        )
        db.rollback()
