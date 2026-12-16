import json
from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.database import Base
from app.db.models import TradingAlertPreference, TradingNotificationDelivery
from app.services import trading_alerts


@pytest.fixture
def db():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _opportunities():
    return {
        "status": "ready",
        "threshold": 0.60,
        "generated_at": "2026-12-11T03:00:00+00:00",
        "provider": "test",
        "notice": "test",
        "opportunities": [{
            "company_name": "Reliance Industries",
            "symbol": "RELIANCE",
            "exchange": "NSE",
            "current_price": 100.0,
            "expected_price_range": {"low": 102.0, "high": 106.0},
            "upward_probability": 0.64,
            "risk_classification": {"level": "MEDIUM"},
            "gemma_explanation": {"summary": "Validated technical evidence."},
            "prediction_timestamp": "2026-12-11T02:00:00+00:00",
            "model_version": "test-v1",
        }],
    }


def test_contact_validation_requires_e164_mobile_and_valid_email():
    trading_alerts.validate_contact("person@example.com", "+919738572033")

    with pytest.raises(ValueError, match="email"):
        trading_alerts.validate_contact("invalid", "+919738572033")
    with pytest.raises(ValueError, match="E\\.164"):
        trading_alerts.validate_contact("person@example.com", "9738572033")


def test_contact_values_are_encrypted_and_can_be_masked():
    encrypted_email = trading_alerts.encrypt_contact("person@example.com")
    encrypted_mobile = trading_alerts.encrypt_contact("+919738572033")

    assert encrypted_email.startswith("enc:v1:")
    assert encrypted_mobile.startswith("enc:v1:")
    assert trading_alerts.decrypt_contact(encrypted_email) == "person@example.com"
    assert trading_alerts.decrypt_contact(encrypted_mobile) == "+919738572033"
    assert trading_alerts.mask_email(trading_alerts.decrypt_contact(encrypted_email)) == "pe***@example.com"
    assert trading_alerts.mask_mobile(trading_alerts.decrypt_contact(encrypted_mobile)) == "+91***33"


def test_prediction_snapshot_uses_existing_engine_and_stores_fresh_data(db, monkeypatch):
    monkeypatch.setattr(trading_alerts, "build_ai_stock_opportunities", lambda **_: _opportunities())

    snapshot = trading_alerts.generate_prediction_snapshot(
        db,
        datetime(2026, 12, 11, 8, 30, tzinfo=trading_alerts.MARKET_TIMEZONE),
    )
    duplicate = trading_alerts.generate_prediction_snapshot(
        db,
        datetime(2026, 12, 11, 9, 0, tzinfo=trading_alerts.MARKET_TIMEZONE),
    )

    assert duplicate.id == snapshot.id
    assert snapshot.threshold == 0.60
    assert json.loads(snapshot.payload_json)["stocks"][0]["symbol"] == "RELIANCE"


def test_email_dispatch_requires_consent_and_is_deduplicated(db, monkeypatch):
    preference = TradingAlertPreference(
        user_id="user-1",
        email="person@example.com",
        email_enabled=True,
        consent_given=False,
        active=True,
    )
    db.add(preference)
    monkeypatch.setattr(trading_alerts, "build_ai_stock_opportunities", lambda **_: _opportunities())
    snapshot = trading_alerts.generate_prediction_snapshot(
        db,
        datetime(2026, 12, 11, 8, 30, tzinfo=trading_alerts.MARKET_TIMEZONE),
    )

    first = trading_alerts.dispatch_email(db, preference, snapshot)
    second = trading_alerts.dispatch_email(db, preference, snapshot)

    assert first["status"] == "disabled"
    assert second["status"] == "disabled"
    assert db.query(TradingNotificationDelivery).count() == 1


def test_weekend_scheduler_skips_without_prediction(db, monkeypatch):
    monkeypatch.setattr(
        trading_alerts,
        "build_ai_stock_opportunities",
        lambda **_: pytest.fail("prediction engine should not run on weekends"),
    )

    result = trading_alerts.run_daily_alerts(
        db,
        datetime(2026, 12, 12, 8, 30, tzinfo=trading_alerts.MARKET_TIMEZONE),
    )

    assert result["status"] == "skipped"
    assert "Weekend" in result["detail"]


def test_whatsapp_url_is_prefilled_and_contains_no_paid_provider():
    snapshot = type("Snapshot", (), {
        "trading_date": __import__("datetime").date(2026, 12, 11),
        "payload_json": json.dumps(trading_alerts._snapshot_payload(_opportunities())),
        "generated_at": datetime(2026, 12, 11, 8, 30, tzinfo=timezone.utc),
        "data_timestamp": datetime(2026, 12, 11, 8, 25, tzinfo=timezone.utc),
    })()

    url = trading_alerts.whatsapp_url(snapshot, "+919738572033")

    assert url.startswith("https://wa.me/919738572033?text=")
    assert "Reliance%20Industries" in url
