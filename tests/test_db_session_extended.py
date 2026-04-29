from __future__ import annotations

from app.db import session as db_session


class _SettingsStub:
    database_url = "sqlite+pysqlite:///:memory:"


def test_create_engine_and_session_factory_wires_sqlalchemy_objects(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_create_engine(url: str, pool_pre_ping: bool, future: bool):
        captured["url"] = url
        captured["pool_pre_ping"] = pool_pre_ping
        captured["future"] = future
        return "engine-object"

    def fake_sessionmaker(*, bind, autoflush, autocommit, expire_on_commit):
        captured["bind"] = bind
        captured["autoflush"] = autoflush
        captured["autocommit"] = autocommit
        captured["expire_on_commit"] = expire_on_commit
        return "session-factory"

    monkeypatch.setattr(db_session, "create_engine", fake_create_engine)
    monkeypatch.setattr(db_session, "sessionmaker", fake_sessionmaker)

    engine, factory = db_session.create_engine_and_session_factory(_SettingsStub())

    assert engine == "engine-object"
    assert factory == "session-factory"
    assert captured == {
        "url": "sqlite+pysqlite:///:memory:",
        "pool_pre_ping": True,
        "future": True,
        "bind": "engine-object",
        "autoflush": False,
        "autocommit": False,
        "expire_on_commit": False,
    }
