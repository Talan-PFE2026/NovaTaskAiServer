from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import Settings


def create_engine_and_session_factory(settings: Settings) -> tuple:
    engine = create_engine(
        settings.database_url,
        pool_pre_ping=True,
        future=True,
    )
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    return engine, session_factory
