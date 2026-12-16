import json
from datetime import date, datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.database import Base
from app.db.models import TradingAlertPreference, TradingNotificationDelivery
from app.api.routes import trading_alerts as trading_alerts_route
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
            "historical_test_metrics": {"sample_count": 120, "brier_score": 0.18},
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
    stock = json.loads(snapshot.payload_json)["stocks"][0]
    assert stock["symbol"] == "RELIANCE"
    assert stock["holdout_sample_count"] == 120
    assert stock["holdout_brier_score"] == 0.18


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


def test_email_retry_waits_until_its_scheduled_time(db, monkeypatch):
    preference = TradingAlertPreference(
        user_id="retry-user",
        email="person@example.com",
        email_enabled=True,
        consent_given=True,
        active=True,
    )
    db.add(preference)
    monkeypatch.setattr(trading_alerts, "build_ai_stock_opportunities", lambda **_: _opportunities())
    snapshot = trading_alerts.generate_prediction_snapshot(
        db,
        datetime(2026, 12, 11, 8, 30, tzinfo=trading_alerts.MARKET_TIMEZONE),
    )
    retry_at = datetime(2026, 12, 11, 3, 0, tzinfo=timezone.utc)
    delivery = TradingNotificationDelivery(
        user_id=preference.user_id,
        trading_date=snapshot.trading_date,
        channel="email",
        status="failed",
        attempt_count=2,
        next_retry_at=retry_at,
    )
    db.add(delivery)
    db.commit()
    monkeypatch.setattr(
        trading_alerts,
        "send_email",
        lambda *_: pytest.fail("Email must not be retried before next_retry_at."),
    )

    result = trading_alerts.dispatch_email(
        db,
        preference,
        snapshot,
        now=retry_at - timedelta(minutes=1),
    )

    assert result["status"] == "retry_scheduled"
    assert delivery.attempt_count == 2


def test_saving_masked_preferences_preserves_original_contacts(db, monkeypatch):
    user_id = "alert-admin"
    email = "person@example.com"
    mobile = "+919738572033"
    monkeypatch.setattr(trading_alerts_route.settings, "trading_alerts_admin_user_id", user_id)
    preference = TradingAlertPreference(
        user_id=user_id,
        email=trading_alerts.encrypt_contact(email),
        mobile_number=trading_alerts.encrypt_contact(mobile),
        email_enabled=True,
        whatsapp_enabled=True,
        consent_given=True,
        active=True,
    )
    db.add(preference)
    db.commit()
    request = trading_alerts_route.PreferenceRequest(
        email=trading_alerts.mask_email(email),
        mobile_number=trading_alerts.mask_mobile(mobile),
        email_enabled=True,
        whatsapp_enabled=True,
        consent_given=True,
        active=True,
    )

    trading_alerts_route.save_preferences(request, db, None)

    db.refresh(preference)
    assert trading_alerts.decrypt_contact(preference.email) == email
    assert trading_alerts.decrypt_contact(preference.mobile_number) == mobile


def test_dashboard_totals_are_not_limited_to_recent_history(db):
    sent_deliveries = [
        TradingNotificationDelivery(
            user_id=f"sent-{index}",
            trading_date=date(2026, 1, 1) + timedelta(days=index),
            channel="email",
            status="sent",
        )
        for index in range(105)
    ]
    sent_deliveries.extend([
        TradingNotificationDelivery(
            user_id="failed-email",
            trading_date=date(2026, 8, 1),
            channel="email",
            status="failed",
        ),
        TradingNotificationDelivery(
            user_id="prepared-whatsapp",
            trading_date=date(2026, 8, 2),
            channel="whatsapp",
            status="prepared",
        ),
        TradingNotificationDelivery(
            user_id="failed-whatsapp",
            trading_date=date(2026, 8, 3),
            channel="whatsapp",
            status="failed",
        ),
    ])
    db.add_all(sent_deliveries)
    db.commit()

    dashboard = trading_alerts_route.dashboard(db, None)

    assert dashboard["totals"]["email_sent"] == 105
    assert dashboard["totals"]["email_failed"] == 1
    assert dashboard["totals"]["whatsapp_prepared"] == 1
    assert len(dashboard["history"]) == 100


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
    plain_message = trading_alerts.render_plain_message(snapshot)
    html_message = trading_alerts.render_email_html(snapshot)

    assert url.startswith("https://wa.me/919738572033?text=")
    assert "Reliance%20Industries" in url
    assert "Upward probability (not model accuracy): 64.0%" in plain_message
    assert "120 observations; Brier score 0.180" in plain_message
    assert "Prediction Confidence" not in plain_message
    assert "Upward probability" in html_message
    assert "120 observations · Brier 0.180" in html_message
