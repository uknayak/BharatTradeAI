from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import (
    TradingAlertPreference,
    TradingNotificationDelivery,
    TradingPredictionSnapshot,
    TradingSchedulerRun,
)
from app.services.trading_alerts import (
    generate_prediction_snapshot,
    decrypt_contact,
    encrypt_contact,
    mask_email,
    mask_mobile,
    next_scheduled_at,
    preference_payload,
    render_plain_message,
    run_daily_alerts,
    send_email,
    validate_contact,
    whatsapp_url,
)
from config.settings import settings

router = APIRouter(prefix="/api/v1/trading-alerts", tags=["Trading Alerts System"])


class PreferenceRequest(BaseModel):
    email: str | None = Field(default=None, max_length=320)
    mobile_number: str | None = Field(default=None, max_length=20)
    email_enabled: bool = False
    whatsapp_enabled: bool = False
    sms_enabled: bool = False
    notification_time: str = Field(default="08:45", pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d$")
    trading_days_only: bool = True
    consent_given: bool = False
    active: bool = True

    @field_validator("email", "mobile_number")
    @classmethod
    def normalize_contacts(cls, value: str | None) -> str | None:
        return value.strip() if value else None


def require_admin_api_key(x_admin_api_key: str | None = Header(default=None)) -> None:
    if not settings.trading_alerts_api_key:
        raise HTTPException(
            status_code=503,
            detail="TRADING_ALERTS_API_KEY is required before alert management can be used.",
        )
    if x_admin_api_key != settings.trading_alerts_api_key:
        raise HTTPException(status_code=401, detail="A valid Trading Alerts admin API key is required.")


@router.get("/preferences")
def get_preferences(
    db: Session = Depends(get_db),
    _: None = Depends(require_admin_api_key),
) -> dict[str, Any]:
    preferences = db.query(TradingAlertPreference).order_by(TradingAlertPreference.user_id).all()
    return {
        "admin_user_id": settings.trading_alerts_admin_user_id,
        "preferences": [preference_payload(item) for item in preferences],
    }


@router.put("/preferences")
def save_preferences(
    request: PreferenceRequest,
    db: Session = Depends(get_db),
    _: None = Depends(require_admin_api_key),
) -> dict[str, Any]:
    preference = db.query(TradingAlertPreference).filter_by(
        user_id=settings.trading_alerts_admin_user_id
    ).one_or_none()
    existing_email = decrypt_contact(preference.email) if preference else None
    existing_mobile = decrypt_contact(preference.mobile_number) if preference else None
    email_unchanged = (
        preference is not None
        and "email" in request.model_fields_set
        and request.email == mask_email(existing_email)
    )
    mobile_unchanged = (
        preference is not None
        and "mobile_number" in request.model_fields_set
        and request.mobile_number == mask_mobile(existing_mobile)
    )
    try:
        validate_contact(
            None if email_unchanged else request.email,
            None if mobile_unchanged else request.mobile_number,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if request.sms_enabled:
        raise HTTPException(
            status_code=422,
            detail="Automated SMS delivery is currently unavailable under the free messaging policy.",
        )
    effective_email = existing_email if email_unchanged else request.email
    effective_mobile = existing_mobile if mobile_unchanged else request.mobile_number
    if request.email_enabled and not effective_email:
        raise HTTPException(status_code=422, detail="An email address is required when email is enabled.")
    if request.whatsapp_enabled and not effective_mobile:
        raise HTTPException(status_code=422, detail="A mobile number is required when WhatsApp is enabled.")
    if (request.email_enabled or request.whatsapp_enabled) and not request.consent_given:
        raise HTTPException(status_code=422, detail="Explicit notification consent is required.")

    if preference is None:
        preference = TradingAlertPreference(user_id=settings.trading_alerts_admin_user_id)
        db.add(preference)
    for field in request.model_fields_set - {"email", "mobile_number"}:
        setattr(preference, field, getattr(request, field))
    if "email" in request.model_fields_set and not email_unchanged:
        preference.email = encrypt_contact(request.email)
    if "mobile_number" in request.model_fields_set and not mobile_unchanged:
        preference.mobile_number = encrypt_contact(request.mobile_number)
    preference.sms_enabled = False
    db.commit()
    db.refresh(preference)
    return preference_payload(preference)


@router.get("/dashboard")
def dashboard(
    db: Session = Depends(get_db),
    _: None = Depends(require_admin_api_key),
) -> dict[str, Any]:
    preferences = db.query(TradingAlertPreference).all()
    deliveries = db.query(TradingNotificationDelivery).order_by(
        TradingNotificationDelivery.created_at.desc()
    ).limit(100).all()
    email_sent = db.query(TradingNotificationDelivery.id).filter_by(
        channel="email",
        status="sent",
    ).count()
    email_failed = db.query(TradingNotificationDelivery.id).filter_by(
        channel="email",
        status="failed",
    ).count()
    whatsapp_prepared = db.query(TradingNotificationDelivery.id).filter_by(
        channel="whatsapp",
        status="prepared",
    ).count()
    latest_run = db.query(TradingSchedulerRun).order_by(TradingSchedulerRun.started_at.desc()).first()
    snapshot = db.query(TradingPredictionSnapshot).order_by(
        TradingPredictionSnapshot.trading_date.desc()
    ).first()
    return {
        "totals": {
            "registered_users": len(preferences),
            "active_users": sum(1 for item in preferences if item.active and item.consent_given),
            "email_sent": email_sent,
            "email_failed": email_failed,
            "whatsapp_prepared": whatsapp_prepared,
            "sms_disabled": len(preferences),
        },
        "latest_snapshot": {
            "trading_date": snapshot.trading_date.isoformat(),
            "generated_at": snapshot.generated_at.isoformat(),
            "data_timestamp": snapshot.data_timestamp.isoformat(),
            "status": snapshot.status,
            "stocks": __import__("json").loads(snapshot.payload_json)["stocks"],
        } if snapshot else None,
        "scheduler": {
            "last_execution": latest_run.started_at.isoformat() if latest_run else None,
            "last_status": latest_run.status if latest_run else None,
            "next_execution": next_scheduled_at().isoformat(),
        },
        "history": [
            {
                "id": item.id,
                "user_id": item.user_id,
                "trading_date": item.trading_date.isoformat(),
                "email_address": mask_email(decrypt_contact(item.email_address)),
                "whatsapp_number": mask_mobile(decrypt_contact(item.whatsapp_number)),
                "channel": item.channel,
                "status": item.status,
                "prediction_reference_id": item.prediction_snapshot_id,
                "created_at": item.created_at.isoformat() if item.created_at else None,
                "sent_at": item.sent_at.isoformat() if item.sent_at else None,
                "failure_reason": item.failure_reason,
            }
            for item in deliveries
        ],
    }


@router.post("/generate")
def generate(
    db: Session = Depends(get_db),
    _: None = Depends(require_admin_api_key),
) -> dict[str, Any]:
    snapshot = generate_prediction_snapshot(db)
    return {
        "id": snapshot.id,
        "trading_date": snapshot.trading_date.isoformat(),
        "generated_at": snapshot.generated_at.isoformat(),
        "data_timestamp": snapshot.data_timestamp.isoformat(),
        "status": snapshot.status,
        "stocks": __import__("json").loads(snapshot.payload_json)["stocks"],
    }


@router.post("/run")
def run(
    db: Session = Depends(get_db),
    _: None = Depends(require_admin_api_key),
) -> dict[str, Any]:
    return run_daily_alerts(db)


@router.post("/email/test")
def test_email(
    db: Session = Depends(get_db),
    _: None = Depends(require_admin_api_key),
) -> dict[str, Any]:
    if not all(
        (
            settings.smtp_host,
            settings.smtp_username,
            settings.smtp_password,
            settings.smtp_from_email,
        )
    ):
        raise HTTPException(
            status_code=503,
            detail="Gmail SMTP is not configured. Add SMTP_PASSWORD to the local .env file.",
        )
    preference = db.query(TradingAlertPreference).filter_by(
        user_id=settings.trading_alerts_admin_user_id
    ).one_or_none()
    email = decrypt_contact(preference.email) if preference else None
    if not email:
        raise HTTPException(status_code=422, detail="Configure an email address first.")
    snapshot = generate_prediction_snapshot(db)
    send_email(snapshot, email)
    return {"status": "sent", "recipient": mask_email(email)}


@router.get("/whatsapp")
def whatsapp(
    db: Session = Depends(get_db),
    _: None = Depends(require_admin_api_key),
) -> dict[str, Any]:
    preference = db.query(TradingAlertPreference).filter_by(
        user_id=settings.trading_alerts_admin_user_id
    ).one_or_none()
    mobile_number = decrypt_contact(preference.mobile_number) if preference else None
    if not mobile_number or not preference.whatsapp_enabled:
        raise HTTPException(status_code=422, detail="Enable WhatsApp and configure a mobile number first.")
    snapshot = generate_prediction_snapshot(db)
    delivery = db.query(TradingNotificationDelivery).filter_by(
        user_id=preference.user_id,
        trading_date=snapshot.trading_date,
        channel="whatsapp",
    ).one_or_none()
    if delivery is None:
        delivery = TradingNotificationDelivery(
            user_id=preference.user_id,
            trading_date=snapshot.trading_date,
            channel="whatsapp",
            status="prepared",
            whatsapp_number=encrypt_contact(mobile_number),
            prediction_snapshot_id=snapshot.id,
        )
        db.add(delivery)
        db.commit()
    return {
        "status": "prepared",
        "message": render_plain_message(snapshot),
        "url": whatsapp_url(snapshot, mobile_number),
        "notice": "Automatic WhatsApp delivery is unavailable in the free implementation. Confirm sending in WhatsApp.",
    }
