import pytest

from app.db import database
from app.api.routes import health


def test_production_database_failure_does_not_fall_back_to_sqlite(monkeypatch):
    attempted_urls = []
    monkeypatch.setattr(database.settings, "environment", "production")

    def fail_to_connect(url, **kwargs):
        attempted_urls.append(url)
        raise OSError("database unavailable")

    monkeypatch.setattr(database, "create_engine", fail_to_connect)

    with pytest.raises(RuntimeError, match="refusing SQLite fallback"):
        database._build_engine()

    assert attempted_urls == [database.settings.database_url]


def test_development_database_failure_logs_sqlite_fallback(monkeypatch, caplog):
    configured_url = database.settings.database_url
    real_create_engine = database.create_engine
    monkeypatch.setattr(database.settings, "environment", "development")

    def fail_configured_database(url, **kwargs):
        if url == configured_url:
            raise OSError("database unavailable")
        return real_create_engine(url, **kwargs)

    monkeypatch.setattr(database, "create_engine", fail_configured_database)

    fallback = database._build_engine()
    try:
        assert fallback.dialect.name == "sqlite"
        assert "local SQLite development fallback" in caplog.text
    finally:
        fallback.dispose()


def test_database_engine_accepts_sqlalchemy_2_text_query(monkeypatch):
    monkeypatch.setattr(database.settings, "database_url", "sqlite://")
    monkeypatch.setattr(database.settings, "environment", "development")

    engine = database._build_engine()
    try:
        assert engine.dialect.name == "sqlite"
    finally:
        engine.dispose()


def test_readiness_reports_actual_database_and_does_not_probe_market_providers(monkeypatch):
    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def execute(self, _query):
            return None

    monkeypatch.setattr(health, "SessionLocal", FakeSession)
    monkeypatch.setattr(health, "database_backend", "sqlite")
    monkeypatch.setattr(
        health,
        "check_redis",
        lambda: {"status": "connected", "detail": "redis ping successful"},
    )

    response = health.readiness_check()

    assert response["status"] == "ready"
    assert response["checks"]["database"]["detail"] == "sqlite connection successful"
    assert response["checks"]["market_data"] == {
        "status": "not_checked",
        "detail": "External market providers are checked by feature requests, not by readiness probes.",
    }
