from sqlalchemy import Boolean, Column, Date, DateTime, Float, Integer, String, Text, UniqueConstraint
from sqlalchemy.sql import func

from app.db.database import Base


class MarketInstrument(Base):
    __tablename__ = "market_instruments"

    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String(50), unique=True, nullable=False, index=True)
    exchange = Column(String(20), default="NSE")
    instrument_type = Column(String(50), default="stock")
    sector = Column(String(50), nullable=True)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class Signal(Base):
    __tablename__ = "signals"

    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String(50), nullable=False, index=True)
    signal_type = Column(String(20), nullable=False)
    probability = Column(Float, nullable=True)
    confidence = Column(String(20), default="medium")
    expected_move = Column(Float, nullable=True)
    source = Column(String(50), default="system")
    summary = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class TradingAlertPreference(Base):
    __tablename__ = "trading_alert_preferences"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String(100), unique=True, nullable=False, index=True)
    email = Column(Text, nullable=True)
    mobile_number = Column(Text, nullable=True)
    email_enabled = Column(Boolean, default=False, nullable=False)
    whatsapp_enabled = Column(Boolean, default=False, nullable=False)
    sms_enabled = Column(Boolean, default=False, nullable=False)
    notification_time = Column(String(5), default="08:45", nullable=False)
    trading_days_only = Column(Boolean, default=True, nullable=False)
    consent_given = Column(Boolean, default=False, nullable=False)
    active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class TradingPredictionSnapshot(Base):
    __tablename__ = "trading_prediction_snapshots"

    id = Column(Integer, primary_key=True, index=True)
    trading_date = Column(Date, unique=True, nullable=False, index=True)
    generated_at = Column(DateTime(timezone=True), nullable=False)
    data_timestamp = Column(DateTime(timezone=True), nullable=False)
    model_version = Column(String(100), nullable=False)
    threshold = Column(Float, nullable=False)
    status = Column(String(30), nullable=False)
    payload_json = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class TradingNotificationDelivery(Base):
    __tablename__ = "trading_notification_deliveries"
    __table_args__ = (
        UniqueConstraint(
            "user_id",
            "trading_date",
            "channel",
            name="uq_trading_notification_user_date_channel",
        ),
    )

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String(100), nullable=False, index=True)
    trading_date = Column(Date, nullable=False, index=True)
    channel = Column(String(20), nullable=False)
    status = Column(String(30), nullable=False)
    email_address = Column(Text, nullable=True)
    whatsapp_number = Column(Text, nullable=True)
    prediction_snapshot_id = Column(Integer, nullable=True)
    attempt_count = Column(Integer, default=0, nullable=False)
    next_retry_at = Column(DateTime(timezone=True), nullable=True)
    failure_reason = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    sent_at = Column(DateTime(timezone=True), nullable=True)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class TradingSchedulerRun(Base):
    __tablename__ = "trading_scheduler_runs"

    id = Column(Integer, primary_key=True, index=True)
    trading_date = Column(Date, nullable=False, index=True)
    started_at = Column(DateTime(timezone=True), nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    status = Column(String(30), nullable=False)
    detail = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
