from __future__ import annotations

from collections.abc import Generator
import logging
from uuid import uuid4

from fastapi import Header, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.runtime import ServiceRuntime, get_runtime
from app.schemas.contracts import AiActorDto

logger = logging.getLogger(__name__)


def get_service_runtime() -> ServiceRuntime:
    return get_runtime()


def get_db_session() -> Generator[Session, None, None]:
    runtime = get_runtime()
    session = runtime.session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        logger.exception("Database session failed; rolling back transaction")
        session.rollback()
        raise
    finally:
        session.close()


def verify_internal_auth(
    x_internal_service_name: str = Header(alias="X-Internal-Service-Name"),
    x_internal_service_key: str = Header(alias="X-Internal-Service-Key"),
) -> None:
    settings = get_runtime().settings
    if (
        x_internal_service_name != settings.trusted_caller_service_name
        or x_internal_service_key != settings.trusted_caller_api_key
    ):
        logger.warning(
            "Rejected internal request service_name=%s expected_service_name=%s",
            x_internal_service_name,
            settings.trusted_caller_service_name,
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid internal service credentials.",
        )


def get_search_actor(
    actor_user_id: str = Query(alias="actorUserId"),
    actor_email: str = Query(alias="actorEmail"),
    actor_display_name: str | None = Query(default=None, alias="actorDisplayName"),
    actor_global_role: str | None = Query(default=None, alias="actorGlobalRole"),
    actor_project_role: str | None = Query(default=None, alias="actorProjectRole"),
) -> AiActorDto:
    return AiActorDto(
        user_id=actor_user_id,
        email=actor_email,
        display_name=actor_display_name,
        global_role=actor_global_role,
        project_role=actor_project_role,
    )


def ensure_request_id(
    x_request_id: str | None = Header(default=None, alias="X-Request-Id"),
) -> str:
    return x_request_id or str(uuid4())
