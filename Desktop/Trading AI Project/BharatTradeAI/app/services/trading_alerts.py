import base64
import json
import logging
import math
import re
import smtplib
import ssl
import hashlib
from datetime import date, datetime, timedelta, timezone
from email.message import EmailMessage
from html import escape
from pathlib import Path
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo

from cryptography.fernet import Fernet, InvalidToken
from sqlalchemy.orm import Session

from app.db.models import (
    TradingAlertPreference,
    TradingNotificationDelivery,
    TradingPredictionSnapshot,
    TradingSchedulerRun,
)
from app.services.ai_picks.selection import build_ai_stock_opportunities
from config.settings import settings

logger = logging.getLogger(__name__)
MARKET_TIMEZONE = ZoneInfo("Asia/Kolkata")
DISCLAIMER = (
    "Disclaimer: This information is generated using AI-based market analysis for "
    "educational and informational purposes only. It is not a guaranteed prediction "
    "or a recommendation to buy or sell securities. Stock market investments involve "
    "risk. Please conduct your own research and trade at your own risk."
)
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MOBILE_RE = re.compile(r"^\+[1-9]\d{7,14}$")
ENCRYPTED_PREFIX = "enc:v1:"


def _fernet() -> Fernet:
    key = hashlib.sha256(settings.secret_key.encode("utf-8")).digest()
    return Fernet(base64.urlsafe_b64encode(key))


def encrypt_contact(value: str | None) -> str | None:
    if not value or value.startswith(ENCRYPTED_PREFIX):
        return value
    return ENCRYPTED_PREFIX + _fernet().encrypt(value.encode("utf-8")).decode("ascii")


def decrypt_contact(value: str | None) -> str | None:
    if not value or not value.startswith(ENCRYPTED_PREFIX):
        return value
    try:
        return _fernet().decrypt(value.removeprefix(ENCRYPTED_PREFIX).encode("ascii")).decode("utf-8")
    except (InvalidToken, UnicodeDecodeError, ValueError) as exc:
        raise RuntimeError("Stored notification contact could not be decrypted.") from exc


def validate_contact(email: str | None, mobile: str | None) -> None:
    if email and not EMAIL_RE.fullmatch(email):
        raise ValueError("Enter a valid email address.")
    if mobile and not MOBILE_RE.fullmatch(mobile):
        raise ValueError("Enter a WhatsApp/SMS number in E.164 format, for example +919738572033.")


def mask_email(value: str | None) -> str | None:
    if not value or "@" not in value:
        return None
    local, domain = value.rsplit("@", 1)
    return f"{local[:2]}***@{domain}"


def mask_mobile(value: str | None) -> str | None:
    if not value:
        return None
    return f"{value[:3]}***{value[-2:]}"


def _holiday_dates() -> set[date]:
    values = {
        item.strip()
        for item in settings.trading_alerts_holidays.split(",")
        if item.strip()
    }
    parsed: set[date] = set()
    for value in values:
        try:
            parsed.add(date.fromisoformat(value))
        except ValueError:
            logger.warning("Ignoring invalid configured exchange holiday: %s", value)
    return parsed


def is_trading_day(day: date) -> bool:
    return day.weekday() < 5 and day not in _holiday_dates()


def next_scheduled_at(now: datetime | None = None) -> datetime:
    current = now or datetime.now(MARKET_TIMEZONE)
    if current.tzinfo is None:
        current = current.replace(tzinfo=MARKET_TIMEZONE)
    current = current.astimezone(MARKET_TIMEZONE)
    target = current.replace(
        hour=settings.trading_alerts_schedule_hour,
        minute=settings.trading_alerts_schedule_minute,
        second=0,
        microsecond=0,
    )
    if target <= current:
        target += timedelta(days=1)
    while not is_trading_day(target.date()):
        target += timedelta(days=1)
    return target


def _date_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _snapshot_payload(opportunities: dict[str, Any]) -> dict[str, Any]:
    stocks = []
    for item in opportunities.get("opportunities", []):
        test_metrics = item.get("historical_test_metrics") or {}
        stocks.append({
            "company_name": item["company_name"],
            "symbol": item["symbol"],
            "exchange": item["exchange"],
            "current_price": item["current_price"],
            "expected_price_range": item.get("expected_price_range"),
            "upward_probability": item["upward_probability"],
            "holdout_sample_count": test_metrics.get("sample_count"),
            "holdout_brier_score": test_metrics.get("brier_score"),
            "risk_level": item["risk_classification"]["level"],
            "gemma_explanation": item.get("gemma_explanation"),
            "prediction_timestamp": item["prediction_timestamp"],
            "model_version": item["model_version"],
        })
    return {
        "status": opportunities["status"],
        "threshold": opportunities["threshold"],
        "generated_at": opportunities["generated_at"],
        "provider": opportunities["provider"],
        "stocks": stocks,
        "notice": opportunities["notice"],
    }


def generate_prediction_snapshot(db: Session, now: datetime | None = None) -> TradingPredictionSnapshot:
    generated_at = now or datetime.now(MARKET_TIMEZONE)
    if generated_at.tzinfo is None:
        generated_at = generated_at.replace(tzinfo=MARKET_TIMEZONE)
    generated_at = generated_at.astimezone(MARKET_TIMEZONE)
    trading_date = generated_at.date()
    existing = db.query(TradingPredictionSnapshot).filter_by(trading_date=trading_date).one_or_none()
    if existing:
        return existing
    if not is_trading_day(trading_date):
        raise ValueError("Prediction snapshots can only be generated on configured trading days.")

    opportunities = build_ai_stock_opportunities(
        now=generated_at.astimezone(timezone.utc),
        include_explanations=True,
        threshold_percent=60,
    )
    timestamps = [
        timestamp
        for item in opportunities.get("opportunities", [])
        if (timestamp := _date_timestamp(item.get("prediction_timestamp"))) is not None
    ]
    data_timestamp = max(timestamps, default=generated_at.astimezone(timezone.utc))
    model_versions = {
        item.get("model_version")
        for item in opportunities.get("opportunities", [])
        if item.get("model_version")
    }
    snapshot = TradingPredictionSnapshot(
        trading_date=trading_date,
        generated_at=generated_at.astimezone(timezone.utc),
        data_timestamp=data_timestamp,
        model_version=",".join(sorted(model_versions)) or "no-qualified-model",
        threshold=0.60,
        status=opportunities["status"],
        payload_json=json.dumps(_snapshot_payload(opportunities), separators=(",", ":")),
    )
    db.add(snapshot)
    db.commit()
    db.refresh(snapshot)
    return snapshot


def _snapshot_data(snapshot: TradingPredictionSnapshot) -> dict[str, Any]:
    return json.loads(snapshot.payload_json)


def _format_price(value: Any) -> str:
    return f"{float(value):,.2f}" if isinstance(value, (int, float)) and math.isfinite(value) else "Unavailable"


def _format_range(value: Any) -> str:
    if not isinstance(value, dict):
        return "Unavailable"
    low = value.get("low")
    high = value.get("high")
    if not isinstance(low, (int, float)) or not isinstance(high, (int, float)):
        return "Unavailable"
    return f"{_format_price(low)} - {_format_price(high)}"


def _format_brier_score(value: Any) -> str:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return "Unavailable"
    return f"{value:.3f}"


def render_plain_message(snapshot: TradingPredictionSnapshot) -> str:
    payload = _snapshot_data(snapshot)
    lines = [
        "BharatTradeAI - Daily Stock Alert",
        f"Trading Date: {snapshot.trading_date.isoformat()}",
        "",
        "Today's Qualifying Stock Signals:",
    ]
    for stock in payload["stocks"]:
        lines.extend([
            "",
            f"{stock['company_name']} ({stock['symbol']})",
            f"Exchange: {stock['exchange']}",
            f"Reference Price: {_format_price(stock['current_price'])}",
            f"Predicted Range: {_format_range(stock['expected_price_range'])}",
            f"Upward probability (not model accuracy): "
            f"{stock['upward_probability'] * 100:.1f}%",
            f"Chronological holdout: {stock.get('holdout_sample_count') or 'Unavailable'} observations; "
            f"Brier score {_format_brier_score(stock.get('holdout_brier_score'))} (lower is better)",
            f"Risk: {stock['risk_level']}",
        ])
        explanation = stock.get("gemma_explanation") or {}
        if explanation.get("summary"):
            lines.append(f"Analysis: {explanation['summary']}")
    if not payload["stocks"]:
        lines.extend(["", "No qualifying stocks were identified above the 60% validated probability threshold."])
    lines.extend(["", DISCLAIMER])
    return "\n".join(lines)


def render_email_html(snapshot: TradingPredictionSnapshot) -> str:
    payload = _snapshot_data(snapshot)
    rows = []
    for stock in payload["stocks"]:
        explanation = (stock.get("gemma_explanation") or {}).get("summary") or "Structured prediction data only."
        rows.append(
            "<tr>"
            f"<td><strong>{escape(stock['company_name'])}</strong><br>{escape(stock['symbol'])}</td>"
            f"<td>{escape(stock['exchange'])}</td>"
            f"<td>{escape(_format_price(stock['current_price']))}</td>"
            f"<td>{escape(_format_range(stock['expected_price_range']))}</td>"
            f"<td>{stock['upward_probability'] * 100:.1f}%</td>"
            f"<td>{escape(str(stock.get('holdout_sample_count') or 'Unavailable'))} observations · "
            f"Brier {_format_brier_score(stock.get('holdout_brier_score'))}</td>"
            f"<td>{escape(stock['risk_level'])}</td>"
            f"<td>{escape(explanation)}</td>"
            "</tr>"
        )
    table_rows = "".join(rows) or '<tr><td colspan="8">No qualifying stocks identified.</td></tr>'
    table = (
        "<table><thead><tr><th>Stock</th><th>Exchange</th><th>Reference</th>"
        "<th>Predicted range</th><th>Upward probability</th><th>Holdout evidence</th>"
        "<th>Risk</th><th>Analysis</th></tr></thead>"
        f"<tbody>{table_rows}</tbody></table>"
    )
    return (
        "<html><body style=\"font-family:Arial,sans-serif;color:#20362b\">"
        "<h2>BharatTradeAI - Today's Qualifying Stock Signals</h2>"
        f"<p><strong>Trading date:</strong> {snapshot.trading_date.isoformat()}<br>"
        f"<strong>Generated:</strong> {snapshot.generated_at.isoformat()}<br>"
        f"<strong>Latest source data:</strong> {snapshot.data_timestamp.isoformat()}</p>"
        f"{table}<p style=\"font-size:12px;color:#59685f\">{escape(DISCLAIMER)}</p>"
        "</body></html>"
    )


def send_email(snapshot: TradingPredictionSnapshot, recipient: str) -> None:
    if not all(
        (settings.smtp_host, settings.smtp_username, settings.smtp_password, settings.smtp_from_email)
    ):
        raise RuntimeError("Gmail SMTP is not configured. Set SMTP_HOST, SMTP_USERNAME, SMTP_PASSWORD, and SMTP_FROM_EMAIL.")
    message = EmailMessage()
    message["Subject"] = f"BharatTradeAI - Today's Predicted Growing Stocks - {snapshot.trading_date.isoformat()}"
    message["From"] = settings.smtp_from_email
    message["To"] = recipient
    message.set_content(render_plain_message(snapshot))
    message.add_alternative(render_email_html(snapshot), subtype="html")

    context = ssl.create_default_context()
    if settings.smtp_use_ssl:
        with smtplib.SMTP_SSL(settings.smtp_host, settings.smtp_port, context=context) as smtp:
            smtp.login(settings.smtp_username, settings.smtp_password)
            smtp.send_message(message)
    else:
        with smtplib.SMTP(settings.smtp_host, settings.smtp_port) as smtp:
            if settings.smtp_use_tls:
                smtp.starttls(context=context)
            smtp.login(settings.smtp_username, settings.smtp_password)
            smtp.send_message(message)


def whatsapp_url(snapshot: TradingPredictionSnapshot, mobile_number: str) -> str:
    clean_number = mobile_number.removeprefix("+")
    return f"https://wa.me/{clean_number}?text={quote(render_plain_message(snapshot))}"


def _delivery(db: Session, preference: TradingAlertPreference, snapshot: TradingPredictionSnapshot, channel: str):
    delivery = db.query(TradingNotificationDelivery).filter_by(
        user_id=preference.user_id,
        trading_date=snapshot.trading_date,
        channel=channel,
    ).one_or_none()
    if delivery is None:
        delivery = TradingNotificationDelivery(
            user_id=preference.user_id,
            trading_date=snapshot.trading_date,
            channel=channel,
            status="pending",
            prediction_snapshot_id=snapshot.id,
        )
        db.add(delivery)
    return delivery


def dispatch_email(
    db: Session,
    preference: TradingAlertPreference,
    snapshot: TradingPredictionSnapshot,
    now: datetime | None = None,
) -> dict[str, Any]:
    delivery = _delivery(db, preference, snapshot, "email")
    if delivery.status == "sent":
        return {"status": "already_sent", "delivery_id": delivery.id}
    email = decrypt_contact(preference.email)
    if not preference.consent_given or not preference.active or not preference.email_enabled or not email:
        delivery.status = "disabled"
        delivery.failure_reason = "Email notification is disabled or consent is missing."
        db.commit()
        return {"status": delivery.status, "delivery_id": delivery.id}

    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    else:
        current = current.astimezone(timezone.utc)
    retry_at = delivery.next_retry_at
    if retry_at is not None:
        retry_at = retry_at.replace(tzinfo=timezone.utc) if retry_at.tzinfo is None else retry_at.astimezone(timezone.utc)
    if delivery.status == "failed" and retry_at and current < retry_at:
        return {
            "status": "retry_scheduled",
            "delivery_id": delivery.id,
            "next_retry_at": retry_at.isoformat(),
        }

    delivery.attempt_count += 1
    delivery.email_address = encrypt_contact(email)
    delivery.status = "sending"
    db.commit()
    try:
        send_email(snapshot, email)
        delivery.status = "sent"
        delivery.sent_at = current
        delivery.failure_reason = None
        delivery.next_retry_at = None
    except (smtplib.SMTPException, OSError, RuntimeError) as exc:
        delivery.status = "failed"
        delivery.failure_reason = str(exc)
        delivery.next_retry_at = current + timedelta(minutes=15)
        logger.warning("Email alert failed for user %s: %s", preference.user_id, exc)
    db.commit()
    db.refresh(delivery)
    return {"status": delivery.status, "delivery_id": delivery.id, "attempt_count": delivery.attempt_count}


def run_daily_alerts(db: Session, now: datetime | None = None) -> dict[str, Any]:
    current = now or datetime.now(MARKET_TIMEZONE)
    if current.tzinfo is None:
        current = current.replace(tzinfo=MARKET_TIMEZONE)
    current = current.astimezone(MARKET_TIMEZONE)
    trading_date = current.date()
    run = TradingSchedulerRun(
        trading_date=trading_date,
        started_at=current.astimezone(timezone.utc),
        status="running",
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    try:
        if not is_trading_day(trading_date):
            run.status = "skipped"
            run.detail = "Weekend or configured exchange holiday."
        else:
            snapshot = generate_prediction_snapshot(db, current)
            preferences = db.query(TradingAlertPreference).filter(
                TradingAlertPreference.active.is_(True),
                TradingAlertPreference.consent_given.is_(True),
            ).all()
            email_results = [
                dispatch_email(db, preference, snapshot)
                for preference in preferences
                if preference.email_enabled
            ]
            run.status = "completed"
            run.detail = json.dumps({
                "snapshot_id": snapshot.id,
                "qualified_stock_count": len(_snapshot_data(snapshot)["stocks"]),
                "email_dispatches": len(email_results),
            })
    except Exception as exc:
        run.status = "failed"
        run.detail = str(exc)
        logger.exception("Trading alert scheduler failed.")
    run.completed_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(run)
    return {
        "status": run.status,
        "run_id": run.id,
        "detail": run.detail,
        "completed_at": run.completed_at.isoformat() if run.completed_at else None,
    }


def preference_payload(preference: TradingAlertPreference) -> dict[str, Any]:
    return {
        "user_id": preference.user_id,
        "email": mask_email(decrypt_contact(preference.email)),
        "mobile_number": mask_mobile(decrypt_contact(preference.mobile_number)),
        "email_enabled": preference.email_enabled,
        "whatsapp_enabled": preference.whatsapp_enabled,
        "sms_enabled": False,
        "notification_time": (
            f"{settings.trading_alerts_schedule_hour:02d}:"
            f"{settings.trading_alerts_schedule_minute:02d}"
        ),
        "trading_days_only": True,
        "consent_given": preference.consent_given,
        "active": preference.active,
        "sms_message": "Automated SMS delivery is currently unavailable under the free messaging policy.",
    }
